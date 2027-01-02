"""Benchmark the pipeline on every archive that has a layout file.

The layout files say where each sheet lies (its survey section) and, for
some sheets, where its frame is. Against them, per archive and in total:

- frames: how many scans got an ``ok``, ``ambiguous``, no frame or could
  not be analysed (``error``: white pages);
- corner error: how far the detected corners lie from the frames in the
  layout file (the worst corner of each sheet, scan px). Some of these
  reference frames were measured by eye, others come from an earlier
  version of the detector, so this measures agreement, not truth;
- placed: scans of the layout the grid placed;
- neighbour pairs: pairs of full sheets whose sections meet that are
  joined by a seam the sections agree with (recall);
- wrong seams: seams the sections contradict (precision);
- gaps: neighbour sheets (both placed) laid further apart, or over each
  other, than ``export.contact`` where their sections meet; a seam
  can agree on the sections and still leave a gap;
- residual: how far the content still disagrees across seams (px);
- margin: how clearly the layout beats the next best one.

Run::

    python -m cadastral_mosaic.benchmark [layouts] [--output DIR] [--edges]

With ``--edges`` each archive's details also get the edge report
(``edge_report``): every edge against every other, before joining.

Each archive's details (every frame and seam) go to ``DIR/<layout>.json``
and all scores to ``DIR/summary.json``, so two runs can be compared seam
by seam; a table is printed.
"""

import argparse
import dataclasses
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cadastral_mosaic import workdir
from cadastral_mosaic.edge_report import EdgeReporter, why_unplaced
from cadastral_mosaic.frame.detection import FrameStatus, FrameSummary
from cadastral_mosaic.labels import label, plain
from cadastral_mosaic.layout.files import Layout
from cadastral_mosaic.layout.grid import Verdict
from cadastral_mosaic.matching import EdgeMatcher, SeamKind
from cadastral_mosaic.pipeline import ArchivePipeline, ArchiveRun
from cadastral_mosaic.workdir import number


@dataclass
class ArchiveScore:
    """How the pipeline did on one archive."""

    village: str
    layout: str  # the layout file's name
    seconds: float
    frames: dict[FrameStatus, int]  # scans by frame status
    scans: int  # scans named in the layout
    placed: int  # ... placed by the grid
    pairs: int  # neighbour pairs of full sheets in the layout
    joined: int  # ... joined by an agreeing seam
    joined_seams: int = 0  # seams the layout agrees with
    missing_pairs: list[list[int]] = field(default_factory=list)
    wrong_seams: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)  # neighbours apart
    unplaced: dict[int, str] = field(default_factory=dict)  # scan: why
    corner_errors: dict[int, float | None] = field(default_factory=dict)
    residual_mean: float | None = None
    residual_worst: float | None = None
    margin: float | None = None
    relative_margin: float | None = None
    ambiguous: bool = False
    weak_seams: list[str] = field(default_factory=list)

    @property
    def checked_seams(self) -> int:
        """Return the seams the layout can check (agreeing or not)."""
        return self.joined_seams + len(self.wrong_seams)


def corner_errors(
    reference: dict[int, np.ndarray], summaries: dict[int, FrameSummary]
) -> dict[int, float | None]:
    """Return each reference sheet's worst corner distance (scan px).

    None where no frame was detected on that scan.
    """
    errors: dict[int, float | None] = {}
    for scan, frame in reference.items():
        summary = summaries.get(scan)
        if summary is None or summary.frame is None:
            errors[scan] = None
            continue
        distances = np.linalg.norm(np.asarray(summary.frame) - frame, axis=1)
        errors[scan] = float(distances.max())
    return errors


Box = tuple[tuple[int, int], tuple[int, int]]  # position, size (px)


def gaps(run: ArchiveRun) -> list[str]:
    """Return the neighbour sheets laid apart (or over each other).

    For each pair of the layout whose sections meet and which are both
    placed, the distance between their rectangles where they meet
    (across if their columns differ, else down): more than
    ``export.contact`` of the sheet width either way is a gap.
    """
    grid, layout = run.grid, run.layout
    assert grid is not None and layout is not None
    cells = layout.cells()
    boxes = {
        key[0]: (position, grid.laid[key].size)
        for key, position in grid.placed.items()
    }
    limit = grid.config.export.contact * grid.config.fragment.sheet_width
    found = []
    for pair in sorted(sorted(pair) for pair in layout.neighbour_pairs()):
        if all(sheet in boxes for sheet in pair):
            axis = int(abs(cells[pair[0]][0] - cells[pair[1]][0]) <= 0.5)
            first, second = sorted(pair, key=lambda sheet: cells[sheet][axis])
            gap = gap_between(boxes[first], boxes[second], axis)
            if abs(gap) > limit:
                where = ("across", "down")[axis]
                found.append(f"{first}-{second} {where}: {gap:+d} px")
    return found


def gap_between(first: Box, second: Box, axis: int) -> int:
    """Return how far a box begins after another ends along an axis."""
    (first_at, first_size), (second_at, _) = first, second
    return second_at[axis] - (first_at[axis] + first_size[axis])


def score(run: ArchiveRun, layout_name: str, seconds: float) -> ArchiveScore:
    """Score one archive's run against its layout file."""
    grid, layout = run.grid, run.layout
    assert grid is not None and layout is not None
    summaries = {
        number(path): summary
        for path, summary in zip(run.paths, run.summaries, strict=True)
    }
    frames = Counter(summary.status for summary in run.summaries)
    in_layout = set(layout.cells())
    placed = {key[0] for key in grid.placed}
    agreeing = {
        frozenset((seam.first[0], seam.second[0]))
        for seam, verdict in zip(grid.seams, run.verdicts, strict=True)
        if verdict.verdict is Verdict.AGREES
    }
    expected = layout.neighbour_pairs()
    weak = EdgeMatcher(grid.config).is_weak
    residuals = [
        seam.residual for seam in grid.seams if seam.kind == SeamKind.GRID
    ]
    report = grid.report
    return ArchiveScore(
        village=layout.village,
        layout=layout_name,
        seconds=round(seconds, 1),
        frames=dict(frames),
        scans=len(in_layout),
        placed=len(in_layout & placed),
        pairs=len(expected),
        joined=len(expected & agreeing),
        missing_pairs=sorted(sorted(pair) for pair in expected - agreeing),
        wrong_seams=[
            f"{label(seam.kind)} {seam.first[0]}-{seam.second[0]} "
            f"{label(seam.where)}: {verdict}"
            for seam, verdict in zip(grid.seams, run.verdicts, strict=True)
            if verdict.verdict is Verdict.DISAGREES
        ],
        gaps=gaps(run),
        unplaced={
            scan: why_unplaced(summaries.get(scan))
            for scan in sorted(in_layout - placed)
        },
        corner_errors=corner_errors(layout.reference_frames(), summaries),
        residual_mean=float(np.mean(residuals)) if residuals else None,
        residual_worst=float(max(residuals)) if residuals else None,
        margin=report.margin,
        relative_margin=report.relative_margin,
        ambiguous=report.ambiguous,
        weak_seams=[
            f"{seam.first[0]}-{seam.second[0]}"
            for seam in grid.seams
            if seam.kind == SeamKind.GRID and weak(seam)
        ],
        joined_seams=sum(
            check.verdict is Verdict.AGREES for check in run.verdicts
        ),
    )


def details(run: ArchiveRun, archive: ArchiveScore) -> dict[str, Any]:
    """Return everything worth comparing between runs, as plain data."""
    grid = run.grid
    assert grid is not None
    return plain(
        {
            "score": dataclasses.asdict(archive),
            "frames": [
                {
                    "name": summary.name,
                    "status": summary.status,
                    "reason": summary.reason,
                    "error": summary.error,
                    "confidence": summary.confidence,
                    "cover": summary.cover,
                    "frame": summary.frame,
                    "map": summary.is_map,
                    "tick_period": summary.tick_period,
                    "ticks_across": summary.ticks_across,
                    "ticks": {
                        side: dataclasses.asdict(tick)
                        for side, tick in summary.ticks.items()
                    },
                }
                for summary in run.summaries
            ],
            "seams": [
                dataclasses.asdict(seam) | {"verdict": str(verdict)}
                for seam, verdict in zip(grid.seams, run.verdicts, strict=True)
            ],
            "placed": {
                f"{key[0]},{key[1]}": position
                for key, position in grid.placed.items()
            },
            "scales": None
            if run.scales is None
            else dataclasses.asdict(run.scales),
        }
    )


def totals(scores: list[ArchiveScore]) -> dict[str, Any]:
    """Return the scores summed over all archives."""
    frames: Counter[FrameStatus] = Counter()
    for archive in scores:
        frames.update(archive.frames)
    errors = [
        error
        for archive in scores
        for error in archive.corner_errors.values()
        if error is not None
    ]
    undetected = sum(
        error is None
        for archive in scores
        for error in archive.corner_errors.values()
    )
    return {
        "frames": {label(status): count for status, count in frames.items()},
        "placed": f"{sum(archive.placed for archive in scores)}/"
        f"{sum(archive.scans for archive in scores)}",
        "neighbour pairs": f"{sum(archive.joined for archive in scores)}/"
        f"{sum(archive.pairs for archive in scores)}",
        "seams agreeing": f"{sum(archive.joined_seams for archive in scores)}/"
        f"{sum(archive.checked_seams for archive in scores)}",
        "corner error px (median/worst)": (
            f"{np.median(errors):.1f}/{max(errors):.1f}" if errors else "-"
        ),
        "reference frames (measured/undetected)": f"{len(errors)}/"
        f"{undetected}",
        "gaps between neighbours": sum(
            len(archive.gaps) for archive in scores
        ),
        "ambiguous layouts": sum(archive.ambiguous for archive in scores),
        "seconds": round(sum(archive.seconds for archive in scores)),
    }


def table(scores: list[ArchiveScore]) -> str:
    """Return the scores as a plain text table, one archive per row."""

    def frames(archive: ArchiveScore) -> str:
        statuses = (
            FrameStatus.OK,
            FrameStatus.AMBIGUOUS,
            FrameStatus.NO_FRAME,
        )
        return "/".join(
            str(archive.frames.get(status, 0)) for status in statuses
        )

    def corners(archive: ArchiveScore) -> str:
        found = [
            error
            for error in archive.corner_errors.values()
            if error is not None
        ]
        if not archive.corner_errors:
            return "-"
        missing = len(archive.corner_errors) - len(found)
        text = f"{np.median(found):.0f}/{max(found):.0f}" if found else "-"
        return text + (f" ({missing} undetected)" if missing else "")

    def margin(archive: ArchiveScore) -> str:
        if archive.relative_margin is None:
            return "-"
        flag = " ambiguous" if archive.ambiguous else ""
        return f"{archive.relative_margin:.0%}{flag}"

    rows = [
        (
            "village",
            "frames ok/amb/none",
            "placed",
            "pairs",
            "wrong",
            "gaps",
            "corners px med/max",
            "residual px",
            "margin",
        )
    ]
    for archive in scores:
        residual = (
            "-"
            if archive.residual_mean is None
            else f"{archive.residual_mean:.1f}/{archive.residual_worst:.1f}"
        )
        rows.append(
            (
                archive.village,
                frames(archive),
                f"{archive.placed}/{archive.scans}",
                f"{archive.joined}/{archive.pairs}",
                str(len(archive.wrong_seams)),
                str(len(archive.gaps)),
                corners(archive),
                residual,
                margin(archive),
            )
        )
    widths = [max(len(row[column]) for row in rows) for column in range(9)]
    return "\n".join(
        "  ".join(
            cell.ljust(width) for cell, width in zip(row, widths, strict=True)
        )
        for row in rows
    )


def main(argv: list[str] | None = None) -> None:
    """Benchmark every layout (or those named); write and print scores."""
    arguments = parsed(argv)
    arguments.output.mkdir(parents=True, exist_ok=True)
    pipeline = ArchivePipeline()
    reporter = EdgeReporter(pipeline.config) if arguments.edges else None
    scores = []
    for path in Layout.files():
        if arguments.layouts and path.stem not in arguments.layouts:
            continue
        archive = benchmark_layout(path, pipeline, reporter, arguments.output)
        if archive is not None:
            scores.append(archive)
    summed = totals(scores)
    summary = {
        "archives": [plain(dataclasses.asdict(archive)) for archive in scores],
        "totals": summed,
    }
    (arguments.output / "summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False)
    )
    print()
    print(table(scores))
    print()
    for name, value in summed.items():
        print(f"{name}: {value}")
    print(f"\nresults in {arguments.output}")


def parsed(argv: list[str] | None) -> argparse.Namespace:
    """Return the command line's arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("layouts", nargs="*", help="layout names; none: all")
    parser.add_argument(
        "--output",
        type=Path,
        default=workdir.OUTPUTS / "benchmark" / time.strftime("%Y%m%d-%H%M%S"),
        help="folder for the results (default: workdir/outputs/benchmark)",
    )
    parser.add_argument(
        "--edges",
        action="store_true",
        help="also compare every edge with every other (see diagnose)",
    )
    return parser.parse_args(argv)


def benchmark_layout(
    path: Path,
    pipeline: ArchivePipeline,
    reporter: EdgeReporter | None,
    output: Path,
) -> ArchiveScore | None:
    """Run and score one layout's archive; write its record to ``output``.

    None when its archive is missing or holds no map frame; with a
    ``reporter``, the edge report is added.
    """
    layout = Layout.load(path)
    archive_file = workdir.WORKDIR / f"{layout.directory}.zip"
    if (
        not archive_file.is_file()
        and not (workdir.SCANS / layout.directory).is_dir()
    ):
        print(f"{layout.village}: no archive in {workdir.WORKDIR}, skipped")
        return None
    start = time.time()
    run = pipeline.detect(layout.directory)
    if not run.maps:
        print(f"{layout.village}: no map frame found, skipped")
        return None
    run = pipeline.lay_out(pipeline.straighten(run))
    archive = score(run, path.stem, time.time() - start)
    record = details(run, archive)
    if reporter is not None:
        edges = reporter.report(run)
        record["edges"] = plain(dataclasses.asdict(edges))
        nowhere = ", ".join(str(scan) for scan in edges.nowhere) or "none"
        print(f"{layout.village}: fits nowhere: {nowhere}")
    result = output / f"{path.stem}.json"
    result.write_text(json.dumps(record, indent=1, ensure_ascii=False))
    print(f"{layout.village}: done in {archive.seconds:.0f} s", flush=True)
    return archive


if __name__ == "__main__":
    main()
