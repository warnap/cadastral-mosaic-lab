"""Run the pipeline on every archive with a layout file; report each.

For each layout in ``workdir/layouts/`` (its archive in ``workdir/``):
frame statuses, how far the seams used agree with the survey sections,
fragments joined by the image, placed from metadata or not placed,
turned full sheets, how far the seams' content still disagrees and how
clearly the layout beats the next best one. Run:

    python -m cadastral_mosaic.validate_mosaics [layout names]
"""

import json
import sys
import time
from collections import Counter
from typing import Any

import numpy as np

from cadastral_mosaic import workdir
from cadastral_mosaic.layouts import Layout
from cadastral_mosaic.matching import EdgeMatcher
from cadastral_mosaic.pipeline import ArchivePipeline, ArchiveRun


def report(run: ArchiveRun, seconds: float) -> dict[str, Any]:
    """Return one archive's figures as a flat, printable record."""
    grid = run.grid
    assert grid is not None and run.layout is not None
    weak = EdgeMatcher(grid.config).is_weak
    statuses = Counter(
        "skipped" if summary.error else summary.status
        for summary in run.summaries
    )
    checked = [
        verdict for verdict in run.verdicts if verdict != "not in the layout"
    ]
    placement = grid.placement_report()
    residuals = [seam.residual for seam in grid.seams if seam.kind == "grid"]
    full = {fragment.number for fragment in grid.full}
    layout_report = grid.report
    margin = "-"
    if layout_report.margin is not None:
        margin = (
            f"{layout_report.margin:.2f} ({layout_report.relative_margin:.0%})"
        )
        if layout_report.ambiguous:
            margin += " AMBIGUOUS"
    return {
        "village": run.layout.village,
        "frames": dict(statuses),
        "seams": dict(Counter(seam.kind for seam in grid.seams)),
        "agree": f"{checked.count('agrees')}/{len(checked)}",
        "disagree": [
            f"{seam.kind} {seam.first[0]}-{seam.second[0]} {seam.where}: "
            f"{verdict}"
            for seam, verdict in zip(grid.seams, run.verdicts, strict=True)
            if verdict not in ("agrees", "not in the layout")
        ],
        "by image": len(placement["by image"]),
        "from metadata": len(placement["from metadata"]),
        "unplaced": placement["unplaced"],
        "sheets": len(run.fragments),
        "turned full sheets": sorted(
            key[0] for key in grid.placed if key[1] and key[0] in full
        ),
        "miss px (mean/worst)": (
            f"{np.mean(residuals):.1f}/{max(residuals):.1f}"
            if residuals
            else "-"
        ),
        "margin": margin,
        "unstable": layout_report.unstable,
        "left out": layout_report.left_out,
        "half offsets": [
            f"{seam.first[0]}-{seam.second[0]} {seam.where} {seam.offset:+d}"
            for seam in grid.seams
            if seam.kind == "grid" and seam.offset
        ],
        "weak seams": [
            f"{seam.first[0]}-{seam.second[0]}"
            for seam in grid.seams
            if seam.kind == "grid" and weak(seam)
        ],
        "seconds": round(seconds),
    }


def main() -> None:
    """Validate every layout (or those named); print one line each."""
    only = set(sys.argv[1:])
    pipeline = ArchivePipeline()
    for path in Layout.files():
        if only and path.stem not in only:
            continue
        layout = Layout.load(path)
        archive = workdir.WORKDIR / f"{layout.directory}.zip"
        scans = workdir.SCANS / layout.directory
        if not archive.is_file() and not scans.is_dir():
            print(
                f"{layout.village}: no archive in {workdir.WORKDIR}, skipped"
            )
            continue
        start = time.time()
        run = pipeline.run(layout.directory)
        record = report(run, time.time() - start)
        print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
