"""Benchmark the pipeline on every archive that has a layout file.

The layout files say where each sheet lies (its survey section) and, for
some sheets, where its frame is. Against them, per archive and in total:

- frames: how many scans got an ``ok``, ``ambiguous`` or no frame;
- corner error: how far the detected corners lie from the frames in the
  layout file (the worst corner of each sheet, scan px). Some of these
  reference frames were measured by eye, others come from an earlier
  version of the detector, so this measures agreement, not truth;
- placed: scans of the layout the grid placed;
- neighbour pairs: pairs of full sheets whose sections meet that are
  joined by a seam the sections agree with (recall);
- wrong seams: seams the sections contradict (precision);
- residual: how far the content still disagrees across seams (px);
- margin: how clearly the layout beats the next best one.

Run::

    python -m cadastral_mosaic.benchmark [layout names] [--output DIR]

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
from cadastral_mosaic.frame_detection import FrameSummary
from cadastral_mosaic.layouts import Layout
from cadastral_mosaic.matching import EdgeMatcher
from cadastral_mosaic.pipeline import ArchivePipeline, ArchiveRun

NOT_CHECKED = "not in the layout"


@dataclass
class ArchiveScore:
    """How the pipeline did on one archive."""

    village: str
    layout: str  # the layout file's name
    seconds: float
    frames: dict[str, int]  # scans by frame status ("skipped": white)
    scans: int  # scans named in the layout
    placed: int  # ... placed by the grid
    pairs: int  # neighbour pairs of full sheets in the layout
    joined: int  # ... joined by an agreeing seam
    joined_seams: int = 0  # seams the layout agrees with
    missing_pairs: list[list[int]] = field(default_factory=list)
    wrong_seams: list[str] = field(default_factory=list)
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


def why_unplaced(summary: FrameSummary | None) -> str:
    """Return why a scan of the layout was not placed, as far as known."""
    if summary is None:
        return "not in the archive"
    if summary.error:
        return summary.error
    if summary.frame is None:
        return f"no frame: {summary.reason}"
    if not summary.holds_map:
        return f"frame holds no map colour ({summary.status})"
    return f"not placed by the grid ({summary.status}: {summary.reason})"


def score(run: ArchiveRun, layout_name: str, seconds: float) -> ArchiveScore:
    """Score one archive's run against its layout file."""
    grid, layout = run.grid, run.layout
    assert grid is not None and layout is not None
    summaries = {
        int(summary.name.split()[-1]): summary for summary in run.summaries
    }
    frames = Counter(
        "skipped" if summary.error else summary.status
        for summary in run.summaries
    )
    in_layout = set(layout.cells())
    placed = {key[0] for key in grid.placed}
    agreeing = {
        frozenset((seam.first[0], seam.second[0]))
        for seam, verdict in zip(grid.seams, run.verdicts, strict=True)
        if verdict == "agrees"
    }
    expected = layout.neighbour_pairs()
    weak = EdgeMatcher(grid.config).is_weak
    residuals = [seam.residual for seam in grid.seams if seam.kind == "grid"]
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
            f"{seam.kind} {seam.first[0]}-{seam.second[0]} {seam.where}: "
            f"{verdict}"
            for seam, verdict in zip(grid.seams, run.verdicts, strict=True)
            if verdict not in ("agrees", NOT_CHECKED)
        ],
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
            if seam.kind == "grid" and weak(seam)
        ],
        joined_seams=sum(verdict == "agrees" for verdict in run.verdicts),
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
                }
                for summary in run.summaries
            ],
            "seams": [
                dataclasses.asdict(seam) | {"verdict": verdict}
                for seam, verdict in zip(grid.seams, run.verdicts, strict=True)
            ],
            "placed": {
                f"{key[0]},{key[1]}": position
                for key, position in grid.placed.items()
            },
        }
    )


def plain(value: Any) -> Any:
    """Return a value with arrays and numpy numbers made JSON-friendly."""
    if isinstance(value, np.ndarray):
        return np.round(value, 2).tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [plain(item) for item in value]
    return value


def totals(scores: list[ArchiveScore]) -> dict[str, Any]:
    """Return the scores summed over all archives."""
    frames: Counter[str] = Counter()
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
        "frames": dict(frames),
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
        "ambiguous layouts": sum(archive.ambiguous for archive in scores),
        "seconds": round(sum(archive.seconds for archive in scores)),
    }


def table(scores: list[ArchiveScore]) -> str:
    """Return the scores as a plain text table, one archive per row."""

    def frames(archive: ArchiveScore) -> str:
        counts = archive.frames
        return (
            f"{counts.get('ok', 0)}/{counts.get('ambiguous', 0)}/"
            f"{counts.get('no_frame', 0)}"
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
                corners(archive),
                residual,
                margin(archive),
            )
        )
    widths = [max(len(row[column]) for row in rows) for column in range(8)]
    return "\n".join(
        "  ".join(
            cell.ljust(width) for cell, width in zip(row, widths, strict=True)
        )
        for row in rows
    )


def main(argv: list[str] | None = None) -> None:
    """Benchmark every layout (or those named); write and print scores."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("layouts", nargs="*", help="layout names; none: all")
    parser.add_argument(
        "--output",
        type=Path,
        default=workdir.OUTPUTS / "benchmark" / time.strftime("%Y%m%d-%H%M"),
        help="folder for the results (default: workdir/outputs/benchmark)",
    )
    arguments = parser.parse_args(argv)
    arguments.output.mkdir(parents=True, exist_ok=True)
    pipeline = ArchivePipeline()
    scores = []
    for path in Layout.files():
        if arguments.layouts and path.stem not in arguments.layouts:
            continue
        layout = Layout.load(path)
        archive_file = workdir.WORKDIR / f"{layout.directory}.zip"
        if (
            not archive_file.is_file()
            and not (workdir.SCANS / layout.directory).is_dir()
        ):
            print(
                f"{layout.village}: no archive in {workdir.WORKDIR}, skipped"
            )
            continue
        start = time.time()
        run = pipeline.run(layout.directory)
        archive = score(run, path.stem, time.time() - start)
        scores.append(archive)
        result = arguments.output / f"{path.stem}.json"
        result.write_text(
            json.dumps(details(run, archive), indent=1, ensure_ascii=False)
        )
        print(f"{layout.village}: done in {archive.seconds:.0f} s", flush=True)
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


if __name__ == "__main__":
    main()
