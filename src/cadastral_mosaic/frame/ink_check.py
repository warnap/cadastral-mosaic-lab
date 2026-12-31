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
        along_edge: set[Side],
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
            if side not in along_edge:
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
        ink: np.ndarray,
        darkness: np.ndarray,
        lines: dict[Side, Line],
        along_edge: set[Side],
        inner: np.ndarray,
        scale: float,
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
        band, corner_band = self._bands(ink)
        enough = self.config.min_side_ink
        moved: dict[Side, float] = {}
        for _ in range(self.config.outer_rounds):
            frame = corners_of(lines)
            if frame is None:
                break
            for side in SIDES:
                first, second = side.corners
                if side in along_edge:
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
                if (
                    side_ink.mean() >= enough
                    and reached
                    and self._turn(line, trial[side]) <= self.config.outer_turn
                ):
                    lines.update(trial)
                    moved[side] = moved.get(side, 0.0) + distance
                    break
            else:
                break
        return moved

    def verify_with_ink(
        self,
        ink: np.ndarray,
        frame: np.ndarray,
        along_edge: set[Side],
        inner: np.ndarray,
        scale: float,
    ) -> InkCheck:
        """Check the frame's sides and corners against the extracted ink.

        A side: the share of its length (corner to corner) with ink within
        ``band``, and its longest gap. A corner: the share of ink on
        each of its two arms (``arm`` of the longer side, but no longer
        than the side the arm runs along, within the wider
        ``corner_band``); the weaker arm counts. Sides along the
        sheet's edge are not checked; parallel lines beyond a side are
        looked for only on the sheet without its edge (``inner``).
        """
        band, corner_band = self._bands(ink)
        arm = self.config.arm * max(ink.shape)
        sides: dict[Side, SideInk] = {}
        for side in SIDES:
            first, second = side.corners
            if side in along_edge:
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
        outer = {
            side: self.outer_line(ink, frame, side, band, inner, scale)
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
