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

from dataclasses import dataclass, field
from enum import Enum, auto

import numpy as np
from PIL import Image
from scipy import ndimage

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.frame.bowed_sides import SideFollower
from cadastral_mosaic.frame.faint import FaintFrameFinder
from cadastral_mosaic.frame.ink_check import InkCheck, InkLayer, InkVerifier
from cadastral_mosaic.frame.lines import LineCandidate, LineDetector
from cadastral_mosaic.frame.scale_bar import ScaleBar, TickPeriod
from cadastral_mosaic.geometry import (
    SIDES,
    Line,
    Side,
    corners_of,
    normal_of,
    outward_normal,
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
        self.faint = FaintFrameFinder(config)

    def detect(self, scan: np.ndarray) -> FrameResult:
        """Run all steps on one scan.

        A white page (an archive card) is not analysed: ValueError.
        """
        if self.preparer.is_white_page(scan):
            raise ValueError("a white page (archive card): skipped")
        work = self.preparer.prepare(scan)
        found = self.find_in_work_copy(work.dark, work.sheet)
        ink = self.inks.layer(scan, work.paper)
        result = self._first_result(work, found, ink)
        if found.status != FrameStatus.NO_FRAME:
            frame = self._on_scan(scan, ink, result)
        else:
            faint = self._faint_frame(scan, ink, result)
            if faint is None:
                return result
            frame = faint
        self._checked(scan, ink, frame, result)
        return result

    def _checked(
        self,
        scan: np.ndarray,
        ink: np.ndarray,
        frame: np.ndarray,
        result: FrameResult,
    ) -> None:
        """Check a frame against the ink and its scale bar; complete it."""
        work = result.work
        inside = self._section_inside(ink, frame, result.along_edge)
        if inside is not None:
            frame, side, distance = inside
            result.moved[side] = result.moved.get(side, 0.0) - distance
            darkness = self.inks.darkness(scan, work.paper)
            frame, result.edges = self.follower.sample_sides(
                darkness, frame, result.along_edge
            )
        result.corners = frame * work.scale
        layer = InkLayer(ink, work.inner, work.scale)
        result.ink_check = self.verifier.verify_with_ink(
            layer, frame, result.along_edge
        )
        result.ticks = self.scale_bar.periods(ink, frame, result.along_edge)
        result.tick_period = self.scale_bar.scan_period(result.ticks)
        del ink
        for problem in result.ink_check.problems:
            result.add_reason(problem)
        self._colour_outside_frame(result)
        result.frame = frame

    def _section_inside(
        self, ink: np.ndarray, frame: np.ndarray, along_edge: set[Side]
    ) -> tuple[np.ndarray, Side, float] | None:
        """Return the frame with a side moved in to a whole section's.

        A frame a whole section's ticks across (``scale_bar.section``,
        within ``faint.tolerance``) but a whole number of ticks more down
        (or the other way round) took a rule beyond the frame for one
        side (the signatures' under a title sheet). The inked parallel
        line that many ticks inside the top or the bottom (left or right)
        becomes that side. Return the frame, the side and how far it
        moved (px); None when the frame holds its section or no such line
        is found.
        """
        ticks = self.scale_bar.periods(ink, frame, along_edge)
        period = self.scale_bar.scan_period(ticks)
        excess = None if period is None else self._excess(frame, period)
        if excess is None:
            return None
        distance, sides = excess
        slack = self.faint.settings.tolerance * (period or 0.0)
        found = {
            side: line
            for side in sides
            if side not in along_edge
            and (
                line := self.verifier.inner_line(
                    ink, frame, side, (distance - slack, distance + slack)
                )
            )
        }
        if not found:
            return None
        side = max(found, key=lambda name: found[name][1])
        offset = found[side][0]
        inwards = -outward_normal(frame, side)
        moved = frame.copy()
        for corner in side.corners:
            moved[corner] = frame[corner] + offset * inwards
        return moved, side, offset

    def _excess(
        self, frame: np.ndarray, period: float
    ) -> tuple[float, tuple[Side, Side]] | None:
        """Return how far a frame is whole ticks beyond a section, and where.

        None unless one way it holds a section's ticks and the other way a
        whole number more (within ``faint.tolerance``).
        """
        tolerance = self.faint.settings.tolerance
        top, right, bottom, left = np.linalg.norm(
            np.roll(frame, -1, axis=0) - frame, axis=1
        )
        wanted_across, wanted_down = self.scale_bar.config.section
        across = (top + bottom) / 2 / period - wanted_across
        down = (left + right) / 2 / period - wanted_down
        if abs(across) <= tolerance and round(down) >= 1:
            extra, sides = down, (Side.BOTTOM, Side.TOP)
        elif abs(down) <= tolerance and round(across) >= 1:
            extra, sides = across, (Side.RIGHT, Side.LEFT)
        else:
            return None
        if abs(extra - round(extra)) > tolerance:
            return None
        return round(extra) * period, sides

    def _faint_frame(
        self, scan: np.ndarray, ink: np.ndarray, result: FrameResult
    ) -> np.ndarray | None:
        """Return a frame of faint lines found by its ticks, or None.

        Only where no line was found (see FaintFrameFinder); its sides
        follow the paper's bow like any other.
        """
        work = result.work
        rows, columns = np.nonzero(work.sheet)
        bounds = (
            columns.min() / work.scale,
            rows.min() / work.scale,
            columns.max() / work.scale,
            rows.max() / work.scale,
        )
        darkness = self.inks.darkness(scan, work.paper)
        frame = self.faint.find(darkness, ink, bounds)
        if frame is None:
            return None
        result.status = FrameStatus.AMBIGUOUS
        result.reason = "faint lines: the frame found by its scale bar"
        result.how = dict.fromkeys(SIDES, SideSource.LINE)
        frame, result.edges = self.follower.sample_sides(
            darkness, frame, set()
        )
        return frame

    def _first_result(
        self, work: WorkCopy, found: WorkFrame, ink: np.ndarray
    ) -> FrameResult:
        """Return the result as found on the working copy."""
        view = Image.fromarray((ink * 255).astype(np.uint8))
        ink_view = np.asarray(
            view.resize(work.sheet.shape[::-1], Image.Resampling.BOX)
        )
        return FrameResult(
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

    def _on_scan(
        self, scan: np.ndarray, ink: np.ndarray, result: FrameResult
    ) -> np.ndarray:
        """Return the frame refined on the scan, sides found and followed.

        Sides along the sheet's edge are looked for in the ink, sides move
        out to the lines the frame runs on to, and each side follows the
        paper's bow (``edges``).
        """
        work, found, scale = result.work, result.found, result.work.scale
        darkness = self.inks.darkness(scan, work.paper)
        lines = self.at_full_resolution(darkness, found, scale)
        layer = InkLayer(ink, work.inner, scale)
        from_ink = self.verifier.missing_from_ink(
            layer, darkness, lines, result.along_edge
        )
        for side, share in from_ink.items():
            result.how[side] = SideSource.INK
            result.cover[side] = share
        if from_ink:
            result.status, result.reason = self._graded(result.cover)
            result.confidence = min(result.cover.values())
        result.moved = self.verifier.take_outer_lines(
            layer, darkness, lines, result.along_edge
        )
        frame = corners_of(lines)
        if frame is None:
            assert found.corners is not None
            frame = found.corners / scale
        frame, result.edges = self.follower.sample_sides(
            darkness, frame, result.along_edge
        )
        return frame

    def _graded(self, cover: dict[Side, float]) -> tuple[FrameStatus, str]:
        """Return the status and reason of sides covered this much."""
        weak = [side for side in SIDES if cover[side] < self.min_cover]
        if not weak:
            return FrameStatus.OK, ""
        names = " ".join(label(side) for side in weak)
        return FrameStatus.AMBIGUOUS, f"weak or missing: {names}"

    def _colour_outside_frame(self, result: FrameResult) -> None:
        """Note map colour outside the frame; set what is shown and kept.

        Coloured areas outside the frame not touching the sheet's edge (a
        colour chart) are kept; too much map colour outside makes the
        frame ambiguous. A frame holds a map with enough map inside
        (_holds_map).
        """
        work = result.work
        assert result.corners is not None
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
        result.holds_map = self._holds_map(work, inside)

    def _holds_map(self, work: WorkCopy, inside: np.ndarray) -> bool:
        """Whether a frame holds a map: its colour or washes, enough of it.

        Washes are neutral, darker than the paper and no ink (grey woods,
        waste land: a sheet may show nothing else), as in a fragment's
        map area (``ColourClassifier.map_area``); specks are dropped.
        """
        colours = self.preparer.colours
        washed = colours.wash(work.balanced) & work.inner & ~work.dark
        mapped = ndimage.binary_opening(
            work.classes.colour | washed, iterations=2
        )
        mapped = ndimage.binary_closing(mapped, iterations=2)
        return bool(mapped[inside].mean() >= self.config.min_map_colour)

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
        sides = self._sides(dark, sheet, chosen)
        if isinstance(sides, str):
            found.reason = sides
            return found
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
        found.status, found.reason = self._graded(cover)
        found.corners = corners
        found.confidence = min(cover.values())
        found.line_confidence = min(
            cover[side] for side in SIDES if how[side] == SideSource.LINE
        )
        return found

    def _sides(
        self,
        dark: np.ndarray,
        sheet: np.ndarray,
        chosen: dict[Side, LineCandidate | None],
    ) -> dict[Side, Line] | str:
        """Return the four sides on the working copy, or why there are none.

        Chosen lines are fitted and refined; a side without one runs
        along the sheet's edge, parallel to the opposite side.
        """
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
                    return f"no lines on {label(side)} and its opposite side"
                sides[side] = self.edge_line(sheet, side, other.direction)
        return sides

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
