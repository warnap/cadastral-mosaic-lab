"""Diagnose one archive: every edge against every other, before joining.

Run::

    python -m cadastral_mosaic.diagnose <archive> [--output FILE]

Prints where the grid puts each scan, each side's best match among all
other edges and the scans that fit nowhere, and writes the same as JSON
(default ``workdir/outputs/diagnose/<archive>.json``).
"""

import argparse
import dataclasses
import json
from pathlib import Path

from cadastral_mosaic import workdir
from cadastral_mosaic.edge_report import EdgeReporter
from cadastral_mosaic.labels import plain
from cadastral_mosaic.pipeline import ArchivePipeline


def main(argv: list[str] | None = None) -> None:
    """Run the pipeline on an archive and print its edge report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("archive", help="archive name (its ZIP in workdir)")
    parser.add_argument("--output", type=Path, help="JSON file to write")
    arguments = parser.parse_args(argv)
    pipeline = ArchivePipeline()
    run = pipeline.run(arguments.archive)
    reporter = EdgeReporter(pipeline.config)
    report = reporter.report(run)
    print(reporter.text(report))
    output = arguments.output or (
        workdir.OUTPUTS / "diagnose" / f"{arguments.archive}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            plain(dataclasses.asdict(report)) | {"nowhere": report.nowhere},
            indent=1,
            ensure_ascii=False,
        )
    )
    print(f"\nwritten to {output}")


if __name__ == "__main__":
    main()
