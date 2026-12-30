"""Run the whole pipeline on one archive of scans.

Frames on every scan (in parallel), the map sheets straightened into
fragments at one scale, the connection grid laid out (declared flaps
from the layout file attached), the seams mended and checked against
the layout's sections.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from cadastral_mosaic import workdir
from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.content import MapContent
from cadastral_mosaic.export import FragmentSource, MapExporter
from cadastral_mosaic.fragment import (
    MapFragment,
    ScaleMatcher,
    ScaleReport,
    median_frame_width,
)
from cadastral_mosaic.frame.batch import detect_files
from cadastral_mosaic.frame.detection import FrameSummary
from cadastral_mosaic.layout.files import Layout
from cadastral_mosaic.layout.grid import ConnectionGrid, SeamCheck, Verdict
from cadastral_mosaic.workdir import number


@dataclass
class ArchiveRun:
    """What the pipeline found in one archive."""

    name: str
    paths: list[Path]
    summaries: list[FrameSummary]
    layout: Layout | None = None
    scale: float = 1.0  # straightened px per scan px
    fragments: list[MapFragment] = field(default_factory=list)
    scales: ScaleReport | None = None
    grid: ConnectionGrid | None = None
    verdicts: list[SeamCheck] = field(default_factory=list)

    @property
    def maps(self) -> list[tuple[Path, FrameSummary, np.ndarray]]:
        """Return the scans holding a map, their results and frames."""
        found = []
        for path, summary in zip(self.paths, self.summaries, strict=True):
            if summary.is_map and summary.frame is not None:
                found.append((path, summary, summary.frame))
        return found

    def sources(self) -> dict[int, FragmentSource]:
        """Return where each map fragment comes from (for the export)."""
        return {
            number(path): FragmentSource(path, frame, summary.edges)
            for path, summary, frame in self.maps
        }


class ArchivePipeline:
    """Frames, fragments and the connection grid of an archive."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Use one configuration for every stage."""
        self.config = config

    def detect(
        self,
        name: str,
        figures: bool = False,
        folder: Path | None = None,
        on_scan: Callable[[Path, FrameSummary], None] | None = None,
    ) -> ArchiveRun:
        """Unpack an archive and detect the frame on every scan.

        ``on_scan`` is called with each scan as its result comes in (to
        show figures while the rest are analysed).
        """
        paths = sorted(workdir.unpack(name).glob("*.jpg"), key=number)
        names = [f"scan {number(path)}" for path in paths]
        summaries = []
        for path, summary in zip(
            paths,
            detect_files(paths, names, self.config, folder, figures),
            strict=True,
        ):
            summaries.append(summary)
            if on_scan is not None:
                on_scan(path, summary)
        layout = Layout.for_directory(name)
        return ArchiveRun(name, paths, summaries, layout)

    def straighten(self, run: ArchiveRun) -> ArchiveRun:
        """Straighten every map sheet into a fragment at one scale.

        Strips scanned at another resolution are scaled to the scale most
        fragments share, by the frame's scale bar (``ScaleMatcher``).
        """
        maps = run.maps
        if not maps:
            raise ValueError(f"{run.name}: no map frame found on any scan")
        frames = [frame for _, _, frame in maps]
        run.scale = self.config.fragment.sheet_width / median_frame_width(
            frames, self.config
        )
        run.fragments = []
        for path, summary, frame in maps:
            assert summary.paper is not None
            with Image.open(path) as opened:
                scan = np.asarray(opened.convert("RGB"))
            run.fragments.append(
                MapFragment.from_scan(
                    number(path),
                    scan,
                    frame,
                    summary.edges,
                    summary.paper,
                    summary.status,
                    run.scale,
                    self.config,
                    summary.tick_period,
                )
            )
        run.fragments, run.scales = ScaleMatcher(self.config).match(
            run.fragments
        )
        return run

    def lay_out(self, run: ArchiveRun) -> ArchiveRun:
        """Lay the fragments out, mend the seams, check the layout."""
        grid = ConnectionGrid(run.fragments, self.config)
        if run.layout is not None:
            run.layout.attach_flaps(grid)
        grid.assemble().mend_seams()
        run.grid = grid
        if run.layout is not None:
            run.verdicts = grid.check_against(run.layout.cells())
        else:
            run.verdicts = [
                SeamCheck(Verdict.NOT_IN_LAYOUT) for _ in grid.seams
            ]
        return run

    def export(self, run: ArchiveRun, path: Path) -> tuple[int, int]:
        """Save the finished map of a laid-out run as a PNG at ``path``.

        The map is cut on the village boundary, re-straightened from the
        scans at their resolution with the seams mended. Return its width
        and height.
        """
        grid = run.grid
        assert grid is not None, "lay the fragments out first"
        content = MapContent(self.config)
        mask = content.mask(grid.placed, grid.laid)
        area = content.village_area(grid.placed, grid.laid, mask)
        return MapExporter(self.config).export(
            grid.placed,
            grid.laid,
            area.inside,
            run.sources(),
            1 / run.scale,
            path,
            area,
            grid.bends,
        )

    def run(self, name: str) -> ArchiveRun:
        """Run frames, fragments and the grid on an archive.

        An archive with no map frame raises ``ValueError``.
        """
        return self.lay_out(self.straighten(self.detect(name)))
