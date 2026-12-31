"""Run the whole pipeline on one archive of scans.

Frames on every scan (in parallel), the map sheets straightened into
fragments at one scale, the connection grid laid out (declared flaps
from the layout file attached), the seams mended and checked against
the layout's sections.
"""

import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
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
    Key,
    MapFragment,
    ScaleMatcher,
    ScaleReport,
    median_frame_width,
)
from cadastral_mosaic.frame.batch import detect_files
from cadastral_mosaic.frame.detection import FrameSummary
from cadastral_mosaic.layout.files import Layout
from cadastral_mosaic.layout.grid import ConnectionGrid, SeamCheck, Verdict
from cadastral_mosaic.matching import EdgeMatcher, Seam, SeamDirection
from cadastral_mosaic.paper import Levelling
from cadastral_mosaic.workdir import number

Box = tuple[float, float, float, float]  # left, top, right, bottom


def straighten_file(
    path: str, found: FrameSummary, scale: float, config: Config
) -> MapFragment:
    """Straighten the map sheet of one scan file (for a worker process)."""
    with Image.open(path) as opened:
        scan = np.asarray(opened.convert("RGB"))
    return MapFragment.from_scan(
        number(Path(path)), scan, found, scale, config
    )


@dataclass(frozen=True)
class SeamPlace:
    """Where two fragments meet on the finished map, and how well.

    ``seam`` is the grid's seam between them, with its check against the
    layout; fragments that only touch (joined through other seams) have
    none. ``start`` and ``stop`` are the ends of the seam on the
    exported PNG (column, row); ``factor`` is the PNG's pixels per
    pixel of the straightened fragments (the seam's units).
    """

    first: Key
    second: Key
    where: SeamDirection
    start: tuple[float, float]
    stop: tuple[float, float]
    seam: Seam | None = None
    check: SeamCheck | None = None
    weak: bool = False
    factor: float = 1.0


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
        # In parallel processes (``runtime.workers``), as frame detection.
        context = multiprocessing.get_context("spawn")
        workers = self.config.runtime.workers
        with ProcessPoolExecutor(workers, mp_context=context) as pool:
            futures = [
                pool.submit(
                    straighten_file, str(path), summary, run.scale, self.config
                )
                for path, summary, _ in maps
            ]
            run.fragments = [future.result() for future in futures]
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

    def export(
        self,
        run: ArchiveRun,
        paths: dict[Levelling, Path],
        scale: float = 1.0,
    ) -> tuple[int, int]:
        """Save the finished map of a laid-out run, a PNG per levelling.

        The map is cut on the village boundary, re-straightened from the
        scans at ``scale`` times their resolution with the seams mended;
        the images differ only in how the paper is levelled (``paths``).
        Return the width and height.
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
            scale / run.scale,
            paths=paths,
            area=area,
            bends=grid.bends,
        )

    def seam_places(
        self, run: ArchiveRun, scale: float = 1.0
    ) -> list[SeamPlace]:
        """Return every place where two laid fragments meet on the PNG.

        Positions on a map exported at ``scale`` times the scans'
        resolution.

        First the grid's seams, in the order it laid them; then the
        fragments that touch (no further apart than ``export.contact``)
        without a seam of their own.
        """
        grid = run.grid
        assert grid is not None, "lay the fragments out first"
        boxes: dict[Key, Box] = {}
        for key, (left, top) in grid.placed.items():
            width, height = grid.laid[key].size
            boxes[key] = (left, top, left + width, top + height)
        origin = (
            min(box[0] for box in boxes.values()),
            min(box[1] for box in boxes.values()),
        )
        factor = scale / run.scale
        weak = EdgeMatcher(self.config).is_weak
        places = []
        for seam, check in zip(grid.seams, run.verdicts, strict=True):
            if seam.first not in boxes or seam.second not in boxes:
                continue
            start, stop = self._line_on_png(
                boxes[seam.first],
                boxes[seam.second],
                seam.where,
                origin,
                factor,
            )
            places.append(
                SeamPlace(
                    seam.first,
                    seam.second,
                    seam.where,
                    start,
                    stop,
                    seam,
                    check,
                    weak(seam),
                    factor,
                )
            )
        joined = {frozenset((place.first, place.second)) for place in places}
        for first, second, where in self._contacts(boxes, joined):
            start, stop = self._line_on_png(
                boxes[first], boxes[second], where, origin, factor
            )
            places.append(
                SeamPlace(first, second, where, start, stop, factor=factor)
            )
        return places

    def _contacts(
        self, boxes: dict[Key, Box], joined: set[frozenset[Key]]
    ) -> list[tuple[Key, Key, SeamDirection]]:
        """Return fragments that touch without a seam of their own.

        No further apart than ``export.contact``; each pair once.
        """
        reach = self.config.export.contact * self.config.fragment.sheet_width
        found: list[tuple[Key, Key, SeamDirection]] = []
        seen = set(joined)
        keys = sorted(boxes)
        for first in keys:
            for second in keys:
                if first == second or frozenset((first, second)) in seen:
                    continue
                where = self._touching(boxes[first], boxes[second], reach)
                if where is not None:
                    found.append((first, second, where))
                    seen.add(frozenset((first, second)))
        return found

    def _line_on_png(
        self,
        first: Box,
        second: Box,
        where: SeamDirection,
        origin: tuple[float, float],
        factor: float,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return the ends on the PNG of the line where two boxes meet."""
        ends = self._meeting(first, second, where)
        return (
            (
                (ends[0][0] - origin[0]) * factor,
                (ends[0][1] - origin[1]) * factor,
            ),
            (
                (ends[1][0] - origin[0]) * factor,
                (ends[1][1] - origin[1]) * factor,
            ),
        )

    @staticmethod
    def _touching(
        first: Box, second: Box, reach: float
    ) -> SeamDirection | None:
        """Return where ``second`` touches ``first``, if it does."""
        left, top, right, bottom = first
        other_left, other_top, other_right, other_bottom = second
        if abs(other_left - right) <= reach and (
            min(bottom, other_bottom) - max(top, other_top) > reach
        ):
            return SeamDirection.RIGHT
        if abs(other_top - bottom) <= reach and (
            min(right, other_right) - max(left, other_left) > reach
        ):
            return SeamDirection.BELOW
        return None

    @staticmethod
    def _meeting(
        first: Box, second: Box, where: SeamDirection
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return the ends of the line where two boxes meet."""
        left, top, right, bottom = first
        other_left, other_top, other_right, other_bottom = second
        if where is SeamDirection.RIGHT:
            column = (right + other_left) / 2
            return (column, max(top, other_top)), (
                column,
                min(bottom, other_bottom),
            )
        row = (bottom + other_top) / 2
        return (max(left, other_left), row), (min(right, other_right), row)

    def run(self, name: str) -> ArchiveRun:
        """Run frames, fragments and the grid on an archive.

        An archive with no map frame raises ``ValueError``.
        """
        return self.lay_out(self.straighten(self.detect(name)))
