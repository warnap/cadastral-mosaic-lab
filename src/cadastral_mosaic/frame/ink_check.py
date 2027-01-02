"""Check a frame against the extracted ink; find outer and missing sides.

Each side must be inked along most of its length without long gaps, each
corner on both arms, and no other inked line may run parallel beyond a
side (the frame is the outermost line). Such a line that both
neighbouring sides run on to becomes the side; a side along the sheet's
edge is looked for in the ink, from the edge inwards.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.frame.lines import LineDetector
from cadastral_mosaic.geometry import (
    CORNERS,
    SIDES,
    Corner,
    Line,
    Side,
    corners_of,
    offsets_across,
    outward_normal,
)
from cadastral_mosaic.ink.extraction import InkExtractor
from cadastral_mosaic.labels import label


@dataclass(frozen=True)
class SideInk:
    """How well a frame side is inked."""

    support: float  # share of its length with ink
    gap: float  # its longest stretch without ink (share of the length)


@dataclass(frozen=True)
class InkCheck:
    """The frame checked against the extracted ink."""

    sides: dict[Side, SideInk]
    corners: dict[Corner, float]  # share of ink on the weaker arm
    outer: dict[Side, float | None]  # distance to an inked line beyond
    problems: list[str]


@dataclass(frozen=True)
class InkLayer:
    """A scan's extracted ink with the sheet it lies on.

    ``inner`` is the sheet without its edge on the working copy, ``scale``
    working copy px per scan px.
    """

    ink: np.ndarray
    inner: np.ndarray
    scale: float


class InkVerifier:
    """Check frame sides and corners in the ink; move or find sides."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep the ink check parameters."""
        self.config = config.ink_check
        self.inks = InkExtractor(config)
        self.lines = LineDetector(config)

    def _bands(self, ink: np.ndarray) -> tuple[float, float]:
        """Return the px bands around a side and around a corner's arms."""
        band = max(1.5, self.config.band * max(ink.shape))
        corner_band = max(3.0, self.config.corner_band * max(ink.shape))
        return band, corner_band

    def _inked_rows(
        self,
        layer: InkLayer,
        centres: np.ndarray,
        normal: np.ndarray,
        band: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return for points (scan px) if they lie on the sheet, and inked.

        A point is inked when ink lies within ``band`` px along the normal.
        """
        sheet = layer.inner.astype(np.float32)
        scale = layer.scale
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
        values = ndimage.map_coordinates(
            layer.ink, [rows, columns], order=0, cval=0
        )
        return on_sheet, self.inks.counted(values.max(axis=1)) & on_sheet

    def missing_from_ink(
        self,
        layer: InkLayer,
        darkness: np.ndarray,
        lines: dict[Side, Line],
        along_edge: set[Side],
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
        found = {}
        for side in SIDES:
            if side not in along_edge:
                continue
            first, second = side.corners
            start, stop = corners[first], corners[second]
            inwards = -outward_normal(corners, side)
            far = lines[side.opposite].point
            reach = self.config.missing_reach * abs((far - start) @ inwards)
            inked = self._first_inked(layer, (start, stop), inwards, reach)
            if inked is None:
                continue
            offset, share = inked
            direction = (stop - start) / np.linalg.norm(stop - start)
            line = Line(start + offset * inwards, direction)
            along = sorted((start @ direction, stop @ direction))
            lines[side] = self.lines.refine_on_scan(darkness, line, *along)
            found[side] = share
        return found

    def _first_inked(
        self,
        layer: InkLayer,
        ends: tuple[np.ndarray, np.ndarray],
        inwards: np.ndarray,
        reach: float,
    ) -> tuple[float, float] | None:
        """Return the first line from a side inwards inked enough.

        Its offset (px, up to ``reach``) and share of ink, sampled every
        ``outer_step`` px along the side's middle.
        """
        band, _ = self._bands(layer.ink)
        start, stop = ends
        length = float(np.linalg.norm(stop - start))
        direction = (stop - start) / length
        steps = np.arange(0.1 * length, 0.9 * length, self.config.outer_step)
        base = start + steps[:, None] * direction
        for offset in np.arange(0, reach, 1.0):
            centres = base + offset * inwards
            _, inked = self._inked_rows(layer, centres, inwards, band)
            share = float(inked.mean())
            if share >= self.config.min_side_ink:
                return float(offset), share
        return None

    def outer_line(
        self, layer: InkLayer, frame: np.ndarray, side: Side, band: float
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
            self.config.outer_from * band, max(layer.ink.shape), 1.0
        ):
            centres = base + offset * outwards
            on_sheet, inked = self._inked_rows(layer, centres, outwards, band)
            if on_sheet.mean() < 0.5:  # beyond the paper
                break
            if inked.mean() >= self.config.min_side_ink:
                return float(offset)
        return None

    def inner_line(
        self,
        ink: np.ndarray,
        frame: np.ndarray,
        side: Side,
        reach: tuple[float, float],
    ) -> tuple[float, float] | None:
        """Return the best inked line parallel inside a side, and its ink.

        Lines ``reach`` px (from, to) inside the side are checked like the
        side itself; the one inked along the most of its length, at least
        ``min_side_ink``, is returned with its share; None if none is.
        """
        band, _ = self._bands(ink)
        inwards = -outward_normal(frame, side)
        first, second = side.corners
        best: tuple[float, float] | None = None
        for offset in np.arange(reach[0], reach[1] + 1, 1.0):
            share = float(
                self.inks.inked_along(
                    ink,
                    frame[first] + offset * inwards,
                    frame[second] + offset * inwards,
                    band,
                ).mean()
            )
            if share >= self.config.min_side_ink and (
                best is None or share > best[1]
            ):
                best = (float(offset), share)
        return best

    @staticmethod
    def _turn(first: Line, second: Line) -> float:
        """Return the angle between two lines (degrees, 0 to 90)."""
        one = np.asarray(first.direction, dtype=float)
        other = np.asarray(second.direction, dtype=float)
        cross = abs(one[0] * other[1] - one[1] * other[0])
        sine = cross / (np.linalg.norm(one) * np.linalg.norm(other))
        return float(np.degrees(np.arcsin(min(1.0, sine))))

    def take_outer_lines(
        self,
        layer: InkLayer,
        darkness: np.ndarray,
        lines: dict[Side, Line],
        along_edge: set[Side],
    ) -> dict[Side, float]:
        """Move sides out to the inked lines the frame runs on to; in place.

        A parallel inked line beyond a side (outer_line) becomes the side
        when, fitted again on the scan, it is inked along ``min_side_ink``
        of its length, still runs parallel to the side (within
        ``outer_turn`` degrees: frame and grid lines were ruled parallel)
        and both neighbouring sides run on to it (an inner line was taken
        for the frame). Parcel lines drawn a little beyond the frame end
        on a ragged line that a fit turns away: the frame stays. A rule
        under the frame (signatures) is not met by the sides and stays
        out. One side moves per round, then all are looked at again
        (``outer_rounds`` at most). Return the sides moved and by how far
        (px).
        """
        band, _ = self._bands(layer.ink)
        moved: dict[Side, float] = {}
        for _ in range(self.config.outer_rounds):
            frame = corners_of(lines)
            if frame is None:
                break
            for side in SIDES:
                if side in along_edge:
                    continue
                distance = self.outer_line(layer, frame, side, band)
                if distance is None:
                    continue
                trial = self._moved_out(layer, darkness, lines, side, distance)
                if trial is not None:
                    lines.update(trial)
                    moved[side] = moved.get(side, 0.0) + distance
                    break
            else:
                break
        return moved

    def _moved_out(
        self,
        layer: InkLayer,
        darkness: np.ndarray,
        lines: dict[Side, Line],
        side: Side,
        distance: float,
    ) -> dict[Side, Line] | None:
        """Return the sides with one moved out, if the new side holds.

        Refitted on the scan, it is inked enough, the neighbouring sides
        run on to it and it stays parallel (see take_outer_lines).
        """
        frame = corners_of(lines)
        assert frame is not None
        line = lines[side]
        first, second = side.corners
        outwards = line.normal
        middle = (frame[first] + frame[second]) / 2
        if middle @ outwards < frame.mean(axis=0) @ outwards:
            outwards = -outwards
        along = sorted(line.along(frame[[first, second]]))
        point = np.asarray(line.point) + distance * outwards
        trial = dict(lines)
        trial[side] = self.lines.refine_on_scan(
            darkness, Line(point, line.direction), *along
        )
        new = corners_of(trial)
        if new is None or not self._holds(layer.ink, frame, new, side):
            return None
        parallel = self._turn(line, trial[side]) <= self.config.outer_turn
        return trial if parallel else None

    def _holds(
        self, ink: np.ndarray, frame: np.ndarray, new: np.ndarray, side: Side
    ) -> bool:
        """Whether a side moved out is inked and its neighbours reach it.

        Only inked neighbours count, at least one: a missing side (a
        strip's torn edge) can neither confirm nor refuse the move.
        """
        band, corner_band = self._bands(ink)
        enough = self.config.min_side_ink
        first, second = side.corners
        if (
            self.inks.inked_along(ink, new[first], new[second], band).mean()
            < enough
        ):
            return False
        vouching = 0
        for corner in (first, second):
            neighbour = next(
                other for other in CORNERS[corner].sides if other != side
            )
            start, stop = (frame[index] for index in neighbour.corners)
            if self.inks.inked_along(ink, start, stop, band).mean() < enough:
                continue
            reach = self.inks.inked_along(
                ink, frame[corner], new[corner], corner_band
            )
            if reach.mean() < enough:
                return False
            vouching += 1
        return vouching > 0

    def verify_with_ink(
        self, layer: InkLayer, frame: np.ndarray, along_edge: set[Side]
    ) -> InkCheck:
        """Check the frame's sides and corners against the extracted ink.

        Sides (_side_inks) and corners (_corner_inks) along the sheet's
        edge are not checked; parallel lines beyond a side are looked for
        only on the sheet without its edge (``inner``).
        """
        band, _ = self._bands(layer.ink)
        sides = self._side_inks(layer.ink, frame, along_edge)
        corners = self._corner_inks(layer.ink, frame, along_edge)
        outer = {
            side: self.outer_line(layer, frame, side, band)
            for side, check in sides.items()
            if check.support >= self.config.min_side_ink
        }
        problems = (
            [
                problem
                for side, check in sides.items()
                for problem in self.side_problems(side, check)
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

    def _side_inks(
        self, ink: np.ndarray, frame: np.ndarray, along_edge: set[Side]
    ) -> dict[Side, SideInk]:
        """Return each side's share of ink within ``band`` and longest gap."""
        band, _ = self._bands(ink)
        sides: dict[Side, SideInk] = {}
        for side in SIDES:
            if side in along_edge:
                continue
            first, second = side.corners
            inked = self.inks.inked_along(
                ink, frame[first], frame[second], band
            )
            gaps = np.diff(np.flatnonzero(np.r_[True, inked, True])) - 1
            sides[side] = SideInk(
                support=float(inked.mean()) if inked.size else 0.0,
                gap=float(gaps.max() / max(inked.size, 1)),
            )
        return sides

    def _corner_inks(
        self, ink: np.ndarray, frame: np.ndarray, along_edge: set[Side]
    ) -> dict[Corner, float]:
        """Return each corner's share of ink on its weaker arm.

        An arm is ``arm`` of the longer side, but no longer than the side
        it runs along, within the wider ``corner_band``.
        """
        _, corner_band = self._bands(ink)
        arm = self.config.arm * max(ink.shape)
        corners: dict[Corner, float] = {}
        for index, name in enumerate(CORNERS):
            if any(side in along_edge for side in name.sides):
                continue
            point = frame[index]
            shares = []
            for neighbour in (frame[index - 1], frame[(index + 1) % 4]):
                length = float(np.linalg.norm(neighbour - point))
                towards = (neighbour - point) / length
                reach = min(arm, length)  # not past the next corner
                inked = self.inks.inked_along(
                    ink, point, point + reach * towards, corner_band
                )
                shares.append(float(inked.mean()) if inked.size else 0.0)
            corners[name] = min(shares)
        return corners

    def side_problems(self, side: Side, check: SideInk) -> list[str]:
        """Return why a side fails the ink check: too little ink, a gap."""
        problems = []
        if check.support < self.config.min_side_ink:
            problems.append(f"side {label(side)} inked {check.support:.0%}")
        if check.gap > self.config.max_gap:
            problems.append(
                f"side {label(side)} gap {check.gap:.0%} of its length"
            )
        return problems

    def side_is_inked(self, check: SideInk) -> bool:
        """Whether a side is inked along enough of it without long gaps."""
        return (
            check.support >= self.config.min_side_ink
            and check.gap <= self.config.max_gap
        )
