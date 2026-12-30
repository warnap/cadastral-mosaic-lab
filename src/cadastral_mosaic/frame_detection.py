"""Find the map frame on a scan: four inked lines and their corners.

1. On the working copy (``scan``), line segments of the dark pixels are
   grouped into lines per side and each side takes its frame line
   (``line_detection``). A side without a line (a flap whose map runs to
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

from cadastral_mosaic.config import DEFAULT, Config
from cadastral_mosaic.geometry import (
    CORNERS,
    SIDES,
    Corner,
    Line,
    Side,
    corners_of,
    normal_of,
    offsets_across,
    outward_normal,
    pixels,
    polygon_mask,
)
from cadastral_mosaic.ink_extraction import InkExtractor
from cadastral_mosaic.labels import label
from cadastral_mosaic.line_detection import LineCandidate, LineDetector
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


@dataclass(frozen=True)
class SideInk:
    """How well a frame side is inked."""

    support: float  # share of its length with ink
    gap: float  # its longest stretch without ink (share of the length)


@dataclass(frozen=True)
class TickPeriod:
    """The scale bar along one frame side: its period and how clear."""

    period: float | None  # scan px between ticks
    strength: float  # mean autocorrelation at the period's multiples


@dataclass(frozen=True)
class InkCheck:
    """The frame checked against the extracted ink."""

    sides: dict[Side, SideInk]
    corners: dict[Corner, float]  # share of ink on the weaker arm
    outer: dict[Side, float | None]  # distance to an inked line beyond
    problems: list[str]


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
        self.full_reach = config.lines.full_reach
        self.profile_ends = config.fragment.profile_ends
        self.peak = config.lines.peak
        self.preparer = ScanPreparer(config)
        self.lines = LineDetector(config)
        self.inks = InkExtractor(config)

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
        from_ink = self.missing_from_ink(
            ink, darkness, lines, result.how, work.inner, scale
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
        result.moved = self.take_outer_lines(
            ink, darkness, lines, result.how, work.inner, scale
        )
        frame = corners_of(lines)
        if frame is None:
            assert found.corners is not None
            frame = found.corners / scale
        frame, result.edges = self.sample_sides(darkness, frame, result.how)
        del darkness
        result.corners = frame * scale
        result.ink_check = self.verify_with_ink(
            ink, frame, result.how, work.inner, scale
        )
        result.ticks = self.tick_periods(ink, frame, result.how)
        result.tick_period = self.scan_tick_period(result.ticks)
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

    def _bands(self, ink: np.ndarray) -> tuple[float, float]:
        """Return the px bands around a side and around a corner's arms."""
        band = max(1.5, self.config.ink_band * max(ink.shape))
        corner_band = max(3.0, self.config.corner_band * max(ink.shape))
        return band, corner_band

    def _inked_rows(
        self,
        ink: np.ndarray,
        centres: np.ndarray,
        normal: np.ndarray,
        band: float,
        inner: np.ndarray,
        scale: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return for points (scan px) if they lie on the sheet, and inked.

        A point is inked when ink lies within ``band`` px along the normal.
        """
        sheet = inner.astype(np.float32)
        on_sheet = (
            ndimage.map_coordinates(
                sheet,
                [centres[:, 1] * scale, centres[:, 0] * scale],
                order=0,
                cval=0,
            )
            > 0.5
        )
        across = offsets_across(band)
        columns = centres[:, 0:1] + across * normal[0]
        rows = centres[:, 1:2] + across * normal[1]
        values = ndimage.map_coordinates(ink, [rows, columns], order=0, cval=0)
        return on_sheet, self.inks.counted(values.max(axis=1)) & on_sheet

    def missing_from_ink(
        self,
        ink: np.ndarray,
        darkness: np.ndarray,
        lines: dict[Side, Line],
        how: dict[Side, SideSource],
        inner: np.ndarray,
        scale: float,
    ) -> dict[Side, float]:
        """Look for the frame line of each side along the sheet's edge.

        From the sheet's edge inwards (up to ``missing_reach`` of the
        frame's width across), parallel to the side, the first line inked
        along ``min_side_ink`` of the side (on the sheet) is taken, then
        fitted again on the scan. Return the sides found with their share
        of ink; ``lines`` is updated in place.
        """
        corners = corners_of(lines)
        if corners is None:
            return {}
        band, _ = self._bands(ink)
        found = {}
        for side in SIDES:
            first, second = side.corners
            if how[side] != SideSource.EDGE:
                continue
            start, stop = corners[first], corners[second]
            length = float(np.linalg.norm(stop - start))
            direction = (stop - start) / length
            inwards = -outward_normal(corners, side)
            far = lines[side.opposite].point
            width = abs((far - start) @ inwards)
            steps = np.arange(
                0.1 * length, 0.9 * length, self.config.outer_step
            )
            base = start + steps[:, None] * direction
            for offset in np.arange(0, self.config.missing_reach * width, 1.0):
                _, inked = self._inked_rows(
                    ink, base + offset * inwards, inwards, band, inner, scale
                )
                share = float(inked.mean())
                if share >= self.config.min_side_ink:
                    line = Line(start + offset * inwards, direction)
                    along = sorted((start @ direction, stop @ direction))
                    lines[side] = self.lines.refine_on_scan(
                        darkness, line, *along
                    )
                    found[side] = share
                    break
        return found

    def outer_line(
        self,
        ink: np.ndarray,
        frame: np.ndarray,
        side: Side,
        band: float,
        inner: np.ndarray,
        scale: float,
    ) -> float | None:
        """Return the distance to a parallel inked line beyond a side.

        Lines parallel to the side, from ``outer_from`` bands beyond it
        out to the edge of the sheet, are checked like the side itself
        (every ``outer_step`` px); one inked along ``min_side_ink`` of the
        length means the frame may lie further out (an inner line taken
        for the frame, or a second line such as a signature rule).
        """
        first, second = side.corners
        start, stop = frame[first], frame[second]
        length = float(np.linalg.norm(stop - start))
        direction = (stop - start) / length
        outwards = outward_normal(frame, side)
        steps = np.arange(0.1 * length, 0.9 * length, self.config.outer_step)
        base = start + steps[:, None] * direction
        for offset in np.arange(
            self.config.outer_from * band, max(ink.shape), 1.0
        ):
            on_sheet, inked = self._inked_rows(
                ink, base + offset * outwards, outwards, band, inner, scale
            )
            if on_sheet.mean() < 0.5:  # beyond the paper
                break
            if inked.mean() >= self.config.min_side_ink:
                return float(offset)
        return None

    def take_outer_lines(
        self,
        ink: np.ndarray,
        darkness: np.ndarray,
        lines: dict[Side, Line],
        how: dict[Side, SideSource],
        inner: np.ndarray,
        scale: float,
    ) -> dict[Side, float]:
        """Move sides out to the inked lines the frame runs on to; in place.

        A parallel inked line beyond a side (outer_line) becomes the side
        when, fitted again on the scan, it is inked along ``min_side_ink``
        of its length and both neighbouring sides run on to it (an inner
        line was taken for the frame). A rule under the frame (signatures)
        is not met by the sides and stays out. One side moves per round,
        then all are looked at again (``outer_rounds`` at most). Return the
        sides moved and by how far (px).
        """
        band, corner_band = self._bands(ink)
        enough = self.config.min_side_ink
        moved: dict[Side, float] = {}
        for _ in range(self.config.outer_rounds):
            frame = corners_of(lines)
            if frame is None:
                break
            for side in SIDES:
                first, second = side.corners
                if how[side] == SideSource.EDGE:
                    continue
                distance = self.outer_line(
                    ink, frame, side, band, inner, scale
                )
                if distance is None:
                    continue
                line = lines[side]
                outwards = line.normal
                middle = (frame[first] + frame[second]) / 2
                if middle @ outwards < frame.mean(axis=0) @ outwards:
                    outwards = -outwards
                along = sorted(line.along(frame[[first, second]]))
                moved_line = Line(
                    np.asarray(line.point) + distance * outwards,
                    line.direction,
                )
                trial = dict(lines)
                trial[side] = self.lines.refine_on_scan(
                    darkness, moved_line, *along
                )
                new = corners_of(trial)
                if new is None:
                    continue
                side_ink = self.inks.inked_along(
                    ink, new[first], new[second], band
                )
                reached = all(
                    self.inks.inked_along(
                        ink, frame[corner], new[corner], corner_band
                    ).mean()
                    >= enough
                    for corner in (first, second)
                )
                if side_ink.mean() >= enough and reached:
                    lines.update(trial)
                    moved[side] = moved.get(side, 0.0) + distance
                    break
            else:
                break
        return moved

    def sample_sides(
        self,
        darkness: np.ndarray,
        frame: np.ndarray,
        how: dict[Side, SideSource],
    ) -> tuple[np.ndarray, dict[Side, np.ndarray]]:
        """Measure how each frame side runs on the scan.

        Old paper bows: a side is not quite straight. Every
        ``sample_step`` of its length a profile of darkness across it
        gives the ink peak's offset from the straight side; a polynomial
        of ``bow_degree`` follows the offsets (bow). Along the sheet's
        edge the side stays straight. The corners are where the ends of
        neighbouring curves meet (their tangents). Return the corners and
        per side its points (scan px) from its first corner to its second.
        """
        reach = self.full_reach * min(darkness.shape)
        count = max(2, round(1 / self.config.sample_step))
        curves = {}
        for side in SIDES:
            first, second = side.corners
            start, stop = frame[first], frame[second]
            length = max(float(np.linalg.norm(stop - start)), 1.0)
            direction = (stop - start) / length
            normal = normal_of(direction)
            bow = np.zeros(self.config.bow_degree + 1)
            if how[side] != SideSource.EDGE:
                bow = self.bow(darkness, start, direction, length, count)
            curves[side] = (start, direction, normal, length, bow)

        def point(side: Side, along: float) -> np.ndarray:
            start, direction, normal, length, bow = curves[side]
            offset = np.polyval(bow, along / length)
            return start + along * direction + offset * normal

        def tangent(side: Side, along: float) -> np.ndarray:
            _, direction, normal, length, bow = curves[side]
            slope = np.polyval(np.polyder(bow), along / length) / length
            turned = direction + slope * normal
            return turned / np.linalg.norm(turned)

        corners = np.array(frame, dtype=float)
        # Corner i is where the side before it ends and the next begins.
        neighbours = [(SIDES[index - 1], SIDES[index]) for index in range(4)]
        for index, (before, after) in enumerate(neighbours):
            end = curves[before][3]
            met = Line(point(before, end), tangent(before, end)).meet(
                Line(point(after, 0.0), tangent(after, 0.0))
            )
            if met is None:
                continue
            if (
                np.linalg.norm(met - frame[index])
                <= self.config.corner_move * reach
            ):
                corners[index] = met
        sides = {}
        for side in SIDES:
            first, second = side.corners
            start, direction, _, _, _ = curves[side]
            begin = (corners[first] - start) @ direction
            end = (corners[second] - start) @ direction
            positions = np.linspace(begin, end, count + 1)
            points = np.array([point(side, along) for along in positions])
            points[0], points[-1] = corners[first], corners[second]
            sides[side] = points
        return corners, sides

    def bow(
        self,
        darkness: np.ndarray,
        start: np.ndarray,
        direction: np.ndarray,
        length: float,
        count: int,
    ) -> np.ndarray:
        """Fit how a side bows off its straight line (see sample_sides).

        Each sample averages profiles over its step along the side; the
        peak's offset is found to a sub-pixel (at least ``peak`` above the
        profile's median). Samples further than ``sample_trim`` from the
        curve are dropped (a neighbouring line caught); with fewer than
        ``min_samples`` left the side stays straight. Return polynomial
        coefficients of the offset (px) over the share of the length.
        """
        reach = self.full_reach * min(darkness.shape)
        normal = normal_of(direction)
        across = np.arange(-reach, reach + 0.5, 0.5)
        positions = np.linspace(0, length, count + 1)[1:-1]
        step = length / count
        along = positions[:, None] + np.arange(-step / 2, step / 2, 2.0)
        base = start + along[..., None] * direction
        columns = base[..., 0:1] + across * normal[0]
        rows = base[..., 1:2] + across * normal[1]
        profile = ndimage.map_coordinates(
            darkness, [rows, columns], order=1, mode="nearest"
        ).mean(axis=1)
        best = profile.argmax(axis=1)
        offset = across[best].astype(float)
        inside = (best > 0) & (best < across.size - 1)
        index = np.flatnonzero(inside)
        before = profile[index, best[index] - 1]
        middle = profile[index, best[index]]
        after = profile[index, best[index] + 1]
        curvature = before - 2 * middle + after
        shift = np.where(
            curvature < 0, 0.5 * (before - after) / curvature, 0.0
        )
        offset[index] += 0.5 * np.clip(shift, -1, 1)  # across steps of 0.5 px
        level = np.median(profile, axis=1)
        good = inside & (profile.max(axis=1) - level > self.peak)
        share = positions / length
        straight = np.zeros(self.config.bow_degree + 1)
        least = self.config.min_samples * positions.size
        trim = self.config.sample_trim
        if good.sum() < least:
            return straight
        # The straight side as the first guess, then the curve itself.
        keep = good & (np.abs(offset - np.median(offset[good])) <= 2 * trim)
        for _ in range(3):
            if keep.sum() < least:
                return straight
            bow = np.polyfit(share[keep], offset[keep], self.config.bow_degree)
            keep = good & (np.abs(offset - np.polyval(bow, share)) <= trim)
        if keep.sum() < least:
            return straight
        return np.polyfit(share[keep], offset[keep], self.config.bow_degree)

    def verify_with_ink(
        self,
        ink: np.ndarray,
        frame: np.ndarray,
        how: dict[Side, SideSource],
        inner: np.ndarray,
        scale: float,
    ) -> InkCheck:
        """Check the frame's sides and corners against the extracted ink.

        A side: the share of its length (corner to corner) with ink within
        ``ink_band``, and its longest gap. A corner: the share of ink on
        each of its two arms (``ink_arm`` of the longer side, within the
        wider ``corner_band``); the weaker arm counts. Sides along the
        sheet's edge are not checked; parallel lines beyond a side are
        looked for only on the sheet without its edge (``inner``).
        """
        band, corner_band = self._bands(ink)
        arm = self.config.ink_arm * max(ink.shape)
        sides: dict[Side, SideInk] = {}
        for side in SIDES:
            first, second = side.corners
            if how[side] == SideSource.EDGE:
                continue
            inked = self.inks.inked_along(
                ink, frame[first], frame[second], band
            )
            gaps = np.diff(np.flatnonzero(np.r_[True, inked, True])) - 1
            sides[side] = SideInk(
                support=float(inked.mean()) if inked.size else 0.0,
                gap=float(gaps.max() / max(inked.size, 1)),
            )
        corners: dict[Corner, float] = {}
        for index, name in enumerate(CORNERS):
            if any(how[side] == SideSource.EDGE for side in name.sides):
                continue
            point = frame[index]
            shares = []
            for neighbour in (frame[index - 1], frame[(index + 1) % 4]):
                towards = (neighbour - point) / np.linalg.norm(
                    neighbour - point
                )
                inked = self.inks.inked_along(
                    ink, point, point + arm * towards, corner_band
                )
                shares.append(float(inked.mean()) if inked.size else 0.0)
            corners[name] = min(shares)
        outer = {
            side: self.outer_line(ink, frame, side, band, inner, scale)
            for side, check in sides.items()
            if check.support >= self.config.min_side_ink
        }
        problems = (
            [
                f"side {label(side)} inked {check.support:.0%}"
                for side, check in sides.items()
                if not self.side_is_inked(check)
            ]
            + [
                f"corner {label(name)} inked {share:.0%}"
                for name, share in corners.items()
                if share < self.config.min_corner_ink
            ]
            + [
                f"outer line {distance:.0f} px beyond side {label(side)}"
                for side, distance in outer.items()
                if distance is not None
            ]
        )
        return InkCheck(sides, corners, outer, problems)

    def tick_periods(
        self, ink: np.ndarray, frame: np.ndarray, how: dict[Side, SideSource]
    ) -> dict[Side, TickPeriod]:
        """Measure the scale bar's period along each side with a line.

        The frame carries ticks every 40 fathoms just outside each side.
        Along the side, the share of ink across a band from ``tick_near``
        to ``tick_far`` outside the line (less its running median: stains
        and lettering) rises at every tick; the period is the one whose
        first ``tick_harmonics`` multiples the profile's autocorrelation
        agrees with best, to ``tick_step`` px.
        """
        return {
            side: self._period(self._tick_profile(ink, frame, side), ink)
            for side in SIDES
            if how[side] != SideSource.EDGE
        }

    def _tick_profile(
        self, ink: np.ndarray, frame: np.ndarray, side: Side
    ) -> np.ndarray:
        """Return the ink across the tick band along a side, detrended."""
        settings = self.config
        short = min(ink.shape)
        first, second = side.corners
        start, stop = frame[first], frame[second]
        length = float(np.linalg.norm(stop - start))
        direction = (stop - start) / length
        outwards = outward_normal(frame, side)
        along = np.arange(0, length)
        offsets = np.arange(
            round(settings.tick_near * short),
            round(settings.tick_far * short) + 1,
        )
        columns = (
            start[0] + along[:, None] * direction[0] + offsets * outwards[0]
        )
        rows = start[1] + along[:, None] * direction[1] + offsets * outwards[1]
        band = ndimage.map_coordinates(ink, [rows, columns], order=1, cval=0)
        profile = self.inks.counted(band).mean(axis=1)
        window = max(3, round(settings.tick_detrend * short) | 1)
        profile = profile - ndimage.median_filter(profile, window)
        ends = round(self.profile_ends * length)
        profile[:ends] = profile[-ends:] = 0
        return profile - profile.mean()

    def _period(self, profile: np.ndarray, ink: np.ndarray) -> TickPeriod:
        """Return the period a profile repeats with, and how clearly."""
        settings = self.config
        correlation = np.correlate(profile, profile, "full")[
            profile.size - 1 :
        ]
        if correlation[0] <= 0:
            return TickPeriod(None, 0.0)
        correlation = correlation / correlation[0]
        short = min(ink.shape)
        periods = np.arange(
            settings.tick_shortest * short,
            settings.tick_longest * short,
            settings.tick_step,
        )
        multiples = periods[:, None] * np.arange(
            1, settings.tick_harmonics + 1
        )
        fits = multiples[:, -1] < correlation.size - 1
        if not fits.any():
            return TickPeriod(None, 0.0)
        lags = np.arange(correlation.size)
        scores = np.interp(multiples[fits], lags, correlation).mean(axis=1)
        best = int(np.argmax(scores))
        return TickPeriod(float(periods[fits][best]), float(scores[best]))

    def scan_tick_period(self, ticks: dict[Side, TickPeriod]) -> float | None:
        """Return the scan's tick period: the median of agreeing sides.

        Sides scoring at least ``tick_strength`` vote; the largest group
        within ``tick_agree`` of each other, of two sides or more, wins.
        """
        strong = [
            tick.period
            for tick in ticks.values()
            if tick.period is not None
            and tick.strength >= self.config.tick_strength
        ]
        best: list[float] = []
        for candidate in strong:
            members = [
                period
                for period in strong
                if abs(period / candidate - 1) <= self.config.tick_agree
            ]
            if len(members) > len(best):
                best = members
        return float(np.median(best)) if len(best) >= 2 else None

    def side_is_inked(self, check: SideInk) -> bool:
        """Whether a side is inked along enough of it without long gaps."""
        return (
            check.support >= self.config.min_side_ink
            and check.gap <= self.config.max_ink_gap
        )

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
