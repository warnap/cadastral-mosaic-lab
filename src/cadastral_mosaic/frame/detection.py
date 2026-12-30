"""Find the map frame on a scan: four inked lines and their corners.

1. On the working copy (``scan``), line segments of the dark pixels are
   grouped into lines per side and each side takes its frame line
   (``frame.lines``). A side without a line (a flap whose map runs to
   the paper's edge) runs parallel to the opposite side along the sheet's
   edge. The quadrilateral is checked (convex, large enough, corners near
   right angles) and gets a status: ``ok``, ``ambiguous`` (a side weak or
   missing) or ``no_frame``; nothing is forced into shape.
2. Each line found is fitted again on the full-resolution scan. A side
   along the sheet's edge is first looked for in the extracted ink: the
   outermost line inked along most of the side, parallel to it.
3. A parallel inked line beyond a side that both neighbouring sides run
   on to becomes the side (an inner line was taken for the frame).
4. Old paper bows: each side is measured along its length and follows a
   smooth curve; the corners are where the curves meet.
5. Verification with the extracted ink: each side must be inked along
   most of its length without long gaps, each corner on both arms, and no
   other inked line may run parallel beyond a side. Map colour outside
   the frame also makes the result ``ambiguous``; coloured areas outside
   the frame not touching the sheet's edge (a colour chart) are kept.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.frame.bowed_sides import SideFollower
from cadastral_mosaic.frame.ink_check import InkCheck, InkVerifier
from cadastral_mosaic.frame.lines import LineCandidate, LineDetector
from cadastral_mosaic.frame.scale_bar import ScaleBar, TickPeriod
from cadastral_mosaic.geometry import (
    SIDES,
    Line,
    Side,
    corners_of,
    normal_of,
    pixels,
    polygon_mask,
)
from cadastral_mosaic.ink.extraction import InkExtractor
from cadastral_mosaic.labels import label
from cadastral_mosaic.scan import ScanPreparer, WorkCopy


class FrameStatus(Enum):
    """How sure a scan's frame is."""

    OK = auto()  # four sides, all inked
    AMBIGUOUS = auto()  # found, but something is to be checked by eye
    NO_FRAME = auto()  # no frame (or only a rejected proposal)
    ERROR = auto()  # the scan could not be analysed (e.g. a white page)


class SideSource(Enum):
    """Where a frame side was found."""

    LINE = auto()  # a line of the ink (Hough, refined on the scan)
    EDGE = auto()  # no line: along the sheet's edge
    INK = auto()  # along the sheet's edge, found in the extracted ink


@dataclass
class WorkFrame:
    """The frame as found on the working copy (working copy px)."""

    status: FrameStatus
    reason: str
    lines: dict[Side, list[LineCandidate]]
    segments: np.ndarray
    how: dict[Side, SideSource]
    cover: dict[Side, float]
    sides: dict[Side, Line] = field(default_factory=dict)
    stretch: dict[Side, tuple[float, float]] = field(default_factory=dict)
    corners: np.ndarray | None = None
    proposal: np.ndarray | None = None  # a rejected quadrilateral
    confidence: float | None = None  # weakest side; edge sides count 0
    line_confidence: float | None = None  # weakest of the lines found


@dataclass
class FrameResult:
    """Everything found about one scan's frame.

    ``frame`` and ``edges`` are scan px; ``corners`` the same frame in
    working copy px (for the views).
    """

    status: FrameStatus
    reason: str
    how: dict[Side, SideSource]
    cover: dict[Side, float]
    confidence: float | None
    line_confidence: float | None
    work: WorkCopy
    found: WorkFrame
    ink_view: np.ndarray  # the extracted ink at the working copy's size
    shown: np.ndarray  # what the views show of the sheet
    kept: np.ndarray  # map colour outside the frame that is kept
    frame: np.ndarray | None = None
    edges: dict[Side, np.ndarray] | None = None
    corners: np.ndarray | None = None
    ink_check: InkCheck | None = None
    moved: dict[Side, float] = field(default_factory=dict)
    holds_map: bool = False
    ticks: dict[Side, TickPeriod] = field(default_factory=dict)
    tick_period: float | None = None  # the scan's, where sides agree

    @property
    def along_edge(self) -> set[Side]:
        """Return the sides that run along the sheet's edge (no line)."""
        return {
            side
            for side, source in self.how.items()
            if source == SideSource.EDGE
        }

    @property
    def paper(self) -> np.ndarray:
        """Return the paper colour of the scan (RGB)."""
        return self.work.paper

    def add_reason(self, note: str) -> None:
        """Make the result ambiguous for one more reason."""
        self.status = FrameStatus.AMBIGUOUS
        self.reason = "; ".join(
            entry for entry in (self.reason, note) if entry
        )

    def summary(self, name: str) -> "FrameSummary":
        """Return the result in brief (small: passed between processes)."""
        return FrameSummary(
            name=name,
            status=self.status,
            reason=self.reason,
            confidence=self.confidence,
            frame=self.frame,
            edges=self.edges,
            paper=self.paper,
            cover=self.cover,
            holds_map=self.holds_map,
            ticks=self.ticks,
            tick_period=self.tick_period,
        )


@dataclass
class FrameSummary:
    """One scan's frame in brief, with figures drawn for it."""

    name: str
    status: FrameStatus = FrameStatus.ERROR
    reason: str = ""
    confidence: float | None = None
    frame: np.ndarray | None = None
    edges: dict[Side, np.ndarray] | None = None
    paper: np.ndarray | None = None
    cover: dict[Side, float] = field(default_factory=dict)
    holds_map: bool = False
    ticks: dict[Side, TickPeriod] = field(default_factory=dict)
    tick_period: float | None = None  # scan px between scale bar ticks
    error: str | None = None
    figures: list[bytes] = field(default_factory=list)
    files: list[str] = field(default_factory=list)

    @property
    def ticks_across(self) -> float | None:
        """Return the frame's width in scale bar ticks (25 for a section)."""
        if self.frame is None or self.tick_period is None:
            return None
        corners = np.asarray(self.frame)
        top = np.linalg.norm(corners[1] - corners[0])
        bottom = np.linalg.norm(corners[2] - corners[3])
        return float((top + bottom) / 2 / self.tick_period)

    @property
    def is_map(self) -> bool:
        """Whether the scan is a map sheet with a frame."""
        return self.error is None and self.frame is not None and self.holds_map


class FrameDetector:
    """Find, refine and verify the frame of a scan."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Build the steps from one configuration."""
        self.config = config.frame
        self.edge = config.scan.edge
        self.min_cover = config.lines.min_cover
        self.preparer = ScanPreparer(config)
        self.lines = LineDetector(config)
        self.inks = InkExtractor(config)
        self.verifier = InkVerifier(config)
        self.follower = SideFollower(config)
        self.scale_bar = ScaleBar(config)

    def detect(self, scan: np.ndarray) -> FrameResult:
        """Run all steps on one scan.

        A white page (an archive card) is not analysed: ValueError.
        """
        if self.preparer.is_white_page(scan):
            raise ValueError("a white page (archive card): skipped")
        work = self.preparer.prepare(scan)
        found = self.find_in_work_copy(work.dark, work.sheet)
        ink = self.inks.layer(scan, work.paper)
        view = Image.fromarray((ink * 255).astype(np.uint8))
        ink_view = np.asarray(
            view.resize(work.sheet.shape[::-1], Image.Resampling.BOX)
        )
        result = FrameResult(
            status=found.status,
            reason=found.reason,
            how=found.how,
            cover=found.cover,
            confidence=found.confidence,
            line_confidence=found.line_confidence,
            work=work,
            found=found,
            ink_view=ink_view,
            shown=work.paper_area,
            kept=np.zeros_like(work.sheet),
            corners=found.corners,
        )
        if found.status == FrameStatus.NO_FRAME:
            return result
        scale = work.scale
        darkness = self.inks.darkness(scan, work.paper)
        lines = self.at_full_resolution(darkness, found, scale)
        from_ink = self.verifier.missing_from_ink(
            ink, darkness, lines, result.along_edge, work.inner, scale
        )
        for side, share in from_ink.items():
            result.how[side] = SideSource.INK
            result.cover[side] = share
        if from_ink:
            weak = [
                side for side in SIDES if result.cover[side] < self.min_cover
            ]
            result.status = FrameStatus.AMBIGUOUS if weak else FrameStatus.OK
            result.reason = (
                f"weak or missing: {' '.join(label(side) for side in weak)}"
                if weak
                else ""
            )
            result.confidence = min(result.cover.values())
        result.moved = self.verifier.take_outer_lines(
            ink, darkness, lines, result.along_edge, work.inner, scale
        )
        frame = corners_of(lines)
        if frame is None:
            assert found.corners is not None
            frame = found.corners / scale
        frame, result.edges = self.follower.sample_sides(
            darkness, frame, result.along_edge
        )
        del darkness
        result.corners = frame * scale
        result.ink_check = self.verifier.verify_with_ink(
            ink, frame, result.along_edge, work.inner, scale
        )
        result.ticks = self.scale_bar.periods(ink, frame, result.along_edge)
        result.tick_period = self.scale_bar.scan_period(result.ticks)
        del ink
        for problem in result.ink_check.problems:
            result.add_reason(problem)
        kept = self.colour_outside(
            work.classes.colour, result.corners, work.sheet
        )
        inside = polygon_mask(result.corners, work.sheet.shape)
        margin = pixels(self.config.colour_margin, work.sheet.shape)
        crop = inside | ndimage.binary_dilation(kept, iterations=margin)
        area = max(inside.sum(), 1)
        if kept.sum() > self.config.max_colour_outside * area:
            share = kept.sum() / area
            result.add_reason(
                f"map colour outside the frame ({share:.0%} of it)"
            )
        result.shown = work.paper_area | crop
        result.kept = kept
        result.frame = frame
        colour = work.classes.colour[inside]
        result.holds_map = bool(colour.mean() >= self.config.min_map_colour)
        return result

    def find_in_work_copy(
        self, dark: np.ndarray, sheet: np.ndarray
    ) -> WorkFrame:
        """Return the frame found on the working copy, with its lines."""
        segments = self.lines.segments(dark)
        grouped = self.lines.group(segments, sheet)
        chosen, cover = self.lines.choose(grouped)
        how = {
            side: SideSource.LINE
            if chosen[side] is not None
            else SideSource.EDGE
            for side in SIDES
        }
        found = WorkFrame(
            FrameStatus.NO_FRAME, "", grouped, segments, how, cover
        )
        sides: dict[Side, Line] = {}
        for side, candidate in chosen.items():
            if candidate is not None:
                fitted = self.lines.fit(candidate.segments)
                sides[side] = self.lines.refine(
                    dark, fitted, candidate.segments
                )
        for side in SIDES:
            if side not in sides:
                other = sides.get(side.opposite)
                if other is None:
                    found.reason = (
                        f"no lines on {label(side)} and its opposite side"
                    )
                    return found
                sides[side] = self.edge_line(sheet, side, other.direction)
        found.sides = sides
        for side, candidate in chosen.items():
            if candidate is not None:
                ends = sides[side].along(candidate.segments.reshape(-1, 2))
                found.stretch[side] = (float(ends.min()), float(ends.max()))
        corners = corners_of(sides)
        if corners is None:
            found.reason = "parallel sides"
            return found
        rejection = self.rejection(corners, sheet)
        if rejection:
            # A rejected quadrilateral is only shown, never cut out.
            found.reason = rejection
            found.proposal = corners
            return found
        weak = [side for side in SIDES if cover[side] < self.min_cover]
        found.status = FrameStatus.AMBIGUOUS if weak else FrameStatus.OK
        found.reason = (
            f"weak or missing: {' '.join(label(side) for side in weak)}"
            if weak
            else ""
        )
        found.corners = corners
        found.confidence = min(cover.values())
        found.line_confidence = min(
            cover[side] for side in SIDES if how[side] == SideSource.LINE
        )
        return found

    def edge_line(
        self, sheet: np.ndarray, side: Side, direction: np.ndarray
    ) -> Line:
        """Return a line along the sheet's edge on one side, in a direction."""
        rows, columns = np.nonzero(sheet[::4, ::4])
        points = np.column_stack([columns, rows]) * 4.0
        normal = normal_of(direction)
        if normal @ np.array(side.outward) < 0:
            normal = -normal
        reach = np.percentile(points @ normal, 99.5) - pixels(
            self.edge, sheet.shape
        )
        centre = points.mean(axis=0)
        return Line(centre + normal * (reach - centre @ normal), direction)

    def rejection(self, corners: np.ndarray, sheet: np.ndarray) -> str | None:
        """Return why a quadrilateral is no frame, or None if it may be."""
        columns, rows = corners[:, 0], corners[:, 1]
        edges = np.roll(corners, -1, axis=0) - corners
        following = np.roll(edges, -1, axis=0)
        turns = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
        if not (
            all(turn > 0 for turn in turns) or all(turn < 0 for turn in turns)
        ):
            return "not convex"
        area = 0.5 * abs(
            np.dot(columns, np.roll(rows, -1))
            - np.dot(rows, np.roll(columns, -1))
        )
        if area < self.config.min_area * sheet.sum():
            return "too small"
        for index in range(4):
            before = corners[index - 1] - corners[index]
            after = corners[(index + 1) % 4] - corners[index]
            cosine = (
                before
                @ after
                / (np.linalg.norm(before) * np.linalg.norm(after))
            )
            angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            if abs(90 - angle) > self.config.max_angle_off:
                return "corner far from a right angle"
        height, width = sheet.shape
        edge = pixels(self.edge, sheet.shape)
        if (
            (columns < -edge).any()
            or (rows < -edge).any()
            or (columns > width + edge).any()
            or (rows > height + edge).any()
        ):
            return "outside the scan"
        return None

    def at_full_resolution(
        self, darkness: np.ndarray, found: WorkFrame, scale: float
    ) -> dict[Side, Line]:
        """Return the four lines in scan px, found lines fitted again.

        Sides along the sheet's edge are only scaled.
        """
        lines = {}
        for side, line in found.sides.items():
            line = Line(
                np.asarray(line.point) / scale,
                np.asarray(line.direction, dtype=float),
            )
            if found.how[side] == SideSource.LINE:
                start, stop = (value / scale for value in found.stretch[side])
                line = self.lines.refine_on_scan(darkness, line, start, stop)
            lines[side] = line
        return lines

    def colour_outside(
        self, colour: np.ndarray, corners: np.ndarray, sheet: np.ndarray
    ) -> np.ndarray:
        """Return coloured areas outside the frame that must be kept.

        Areas of at least ``min_colour_area`` of the sheet, not touching
        the sheet's edge (stains and the scanner's light there).
        """
        outside = colour & ~polygon_mask(corners, colour.shape)
        labels, count = ndimage.label(outside)
        if count == 0:
            return np.zeros_like(colour)
        sizes = np.bincount(labels.ravel())
        reach = pixels(self.edge, sheet.shape) + 2
        edge = sheet & ~ndimage.binary_erosion(sheet, iterations=reach)
        touching = np.unique(labels[edge & (labels > 0)])
        keep = sizes >= self.config.min_colour_area * sheet.sum()
        keep[0] = False
        keep[touching] = False
        return keep[labels]


def detect_file(
    path: str,
    name: str,
    config: Config = DEFAULT,
    folder: str | None = None,
    figures: bool = True,
) -> FrameSummary:
    """Detect the frame on one scan file; return it in brief.

    For a worker process: with ``figures``, the overview and corner
    figures are drawn as JPEG thumbnails (and saved full size as PNG in
    ``folder``, if given). A scan that cannot be analysed returns its
    error.
    """
    with Image.open(path) as opened:
        scan = np.asarray(opened.convert("RGB"))
    try:
        result = FrameDetector(config).detect(scan)
    except ValueError as error:
        return FrameSummary(name=name, error=str(error))
    summary = result.summary(name)
    if figures:
        from cadastral_mosaic import plotting

        drawn = plotting.FramePlots(config).render(scan, result, name, folder)
        summary.figures, summary.files = drawn
    return summary


def detect_files(
    paths: list[Any],
    names: list[str],
    config: Config = DEFAULT,
    folder: Any = None,
    figures: bool = True,
) -> Iterator[FrameSummary]:
    """Detect frames on scan files in parallel processes; yield in order.

    See detect_file; ``runtime.workers`` processes at once (memory bounds
    it).
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    context = multiprocessing.get_context("spawn")
    workers = config.runtime.workers
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        futures = [
            pool.submit(
                detect_file,
                str(path),
                name,
                config,
                folder and str(folder),
                figures,
            )
            for path, name in zip(paths, names, strict=True)
        ]
        for future in futures:
            yield future.result()
