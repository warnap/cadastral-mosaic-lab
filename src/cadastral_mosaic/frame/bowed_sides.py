"""Follow the bowed sides of old paper along their length.

Old paper bows: a frame side is not quite straight. Each side is
measured every ``sample_step`` of its length and follows a smooth curve;
the corners are where the curves meet.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.geometry import SIDES, Line, Side, across_line, normal_of


@dataclass(frozen=True)
class Curve:
    """A side as measured: its straight line and the bow off it.

    ``bow`` holds polynomial coefficients of the offset (px, along the
    normal) over the share of the length.
    """

    start: np.ndarray
    direction: np.ndarray
    normal: np.ndarray
    length: float
    bow: np.ndarray

    def point(self, along: float) -> np.ndarray:
        """Return the point of the curve ``along`` px from its start."""
        offset = np.polyval(self.bow, along / self.length)
        return self.start + along * self.direction + offset * self.normal

    def tangent(self, along: float) -> np.ndarray:
        """Return the curve's unit direction ``along`` px from its start."""
        slope = np.polyval(np.polyder(self.bow), along / self.length)
        turned = self.direction + slope / self.length * self.normal
        return turned / np.linalg.norm(turned)


class SideFollower:
    """Measure how each frame side runs on the scan."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep the bow parameters and the profile reach and peak."""
        self.config = config.bow
        self.full_reach = config.lines.full_reach
        self.peak = config.lines.peak

    def sample_sides(
        self,
        darkness: np.ndarray,
        frame: np.ndarray,
        along_edge: set[Side],
    ) -> tuple[np.ndarray, dict[Side, np.ndarray]]:
        """Measure how each frame side runs on the scan.

        Old paper bows: a side is not quite straight. Every
        ``sample_step`` of its length a profile of darkness across it
        gives the ink peak's offset from the straight side; a polynomial
        of ``degree`` follows the offsets (bow). Along the sheet's
        edge the side stays straight. The corners are where the ends of
        neighbouring curves meet (their tangents). Return the corners and
        per side its points (scan px) from its first corner to its second.
        """
        count = max(2, round(1 / self.config.sample_step))
        curves = self._curves(darkness, frame, along_edge, count)
        reach = self.full_reach * min(darkness.shape)
        corners = self._corners(curves, frame, reach)
        sides = {}
        for side in SIDES:
            first, second = side.corners
            curve = curves[side]
            begin = (corners[first] - curve.start) @ curve.direction
            end = (corners[second] - curve.start) @ curve.direction
            positions = np.linspace(begin, end, count + 1)
            points = np.array([curve.point(along) for along in positions])
            points[0], points[-1] = corners[first], corners[second]
            sides[side] = points
        return corners, sides

    def _curves(
        self,
        darkness: np.ndarray,
        frame: np.ndarray,
        along_edge: set[Side],
        count: int,
    ) -> dict[Side, Curve]:
        """Return each side's curve; sides along the sheet's edge straight."""
        curves = {}
        for side in SIDES:
            first, second = side.corners
            start, stop = frame[first], frame[second]
            length = max(float(np.linalg.norm(stop - start)), 1.0)
            direction = (stop - start) / length
            bow = np.zeros(self.config.degree + 1)
            if side not in along_edge:
                bow = self.bow(darkness, start, direction, length, count)
            curves[side] = Curve(
                start, direction, normal_of(direction), length, bow
            )
        return curves

    def _corners(
        self, curves: dict[Side, Curve], frame: np.ndarray, reach: float
    ) -> np.ndarray:
        """Return where the ends of neighbouring curves meet.

        A corner moves there by at most ``corner_move`` of the profile's
        ``reach``; otherwise it stays.
        """
        corners = np.array(frame, dtype=float)
        # Corner i is where the side before it ends and the next begins.
        for index in range(4):
            before, after = curves[SIDES[index - 1]], curves[SIDES[index]]
            met = Line(
                before.point(before.length), before.tangent(before.length)
            ).meet(Line(after.point(0.0), after.tangent(0.0)))
            if met is None:
                continue
            if (
                np.linalg.norm(met - frame[index])
                <= self.config.corner_move * reach
            ):
                corners[index] = met
        return corners

    def bow(
        self,
        darkness: np.ndarray,
        start: np.ndarray,
        direction: np.ndarray,
        length: float,
        count: int,
    ) -> np.ndarray:
        """Fit how a side bows off its straight line (see sample_sides).

        Each sample's offset comes from _offsets. Samples further than
        ``sample_trim`` from the curve are dropped (a neighbouring line
        caught); with fewer than ``min_samples`` left the side stays
        straight. Return polynomial coefficients of the offset (px) over
        the share of the length.
        """
        positions = np.linspace(0, length, count + 1)[1:-1]
        offset, good = self._offsets(darkness, start, direction, positions)
        share = positions / length
        straight = np.zeros(self.config.degree + 1)
        least = self.config.min_samples * positions.size
        trim = self.config.sample_trim
        if good.sum() < least:
            return straight
        # The straight side as the first guess, then the curve itself.
        keep = good & (np.abs(offset - np.median(offset[good])) <= 2 * trim)
        for _ in range(3):
            if keep.sum() < least:
                return straight
            bow = np.polyfit(share[keep], offset[keep], self.config.degree)
            keep = good & (np.abs(offset - np.polyval(bow, share)) <= trim)
        if keep.sum() < least:
            return straight
        return np.polyfit(share[keep], offset[keep], self.config.degree)

    def _offsets(
        self,
        darkness: np.ndarray,
        start: np.ndarray,
        direction: np.ndarray,
        positions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the ink peak's offset across a side at each position.

        Each sample averages profiles over its step along the side; the
        peak's offset is found to a sub-pixel. Also return which samples
        have a peak at least ``peak`` above the profile's median.
        """
        reach = self.full_reach * min(darkness.shape)
        across = np.arange(-reach, reach + 0.5, 0.5)
        step = positions[0] if positions.size else 1.0
        along = positions[:, None] + np.arange(-step / 2, step / 2, 2.0)
        profile = ndimage.map_coordinates(
            darkness,
            across_line(start, direction, normal_of(direction), along, across),
            order=1,
            mode="nearest",
        ).mean(axis=1)
        best = profile.argmax(axis=1)
        inside = (best > 0) & (best < across.size - 1)
        offset = self._sub_pixel(profile, best, across, inside)
        level = np.median(profile, axis=1)
        good = inside & (profile.max(axis=1) - level > self.peak)
        return offset, good

    @staticmethod
    def _sub_pixel(
        profile: np.ndarray,
        best: np.ndarray,
        across: np.ndarray,
        inside: np.ndarray,
    ) -> np.ndarray:
        """Return each profile's peak offset, to a sub-pixel inside it."""
        offset = across[best].astype(float)
        index = np.flatnonzero(inside)
        before = profile[index, best[index] - 1]
        middle = profile[index, best[index]]
        after = profile[index, best[index] + 1]
        curvature = before - 2 * middle + after
        shift = np.where(
            curvature < 0, 0.5 * (before - after) / curvature, 0.0
        )
        offset[index] += 0.5 * np.clip(shift, -1, 1)  # across steps of 0.5 px
        return offset
