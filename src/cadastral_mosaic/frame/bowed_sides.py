"""Follow the bowed sides of old paper along their length.

Old paper bows: a frame side is not quite straight. Each side is
measured every ``sample_step`` of its length and follows a smooth curve;
the corners are where the curves meet.
"""

import numpy as np
from scipy import ndimage

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.geometry import SIDES, Line, Side, normal_of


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
        reach = self.full_reach * min(darkness.shape)
        count = max(2, round(1 / self.config.sample_step))
        curves = {}
        for side in SIDES:
            first, second = side.corners
            start, stop = frame[first], frame[second]
            length = max(float(np.linalg.norm(stop - start)), 1.0)
            direction = (stop - start) / length
            normal = normal_of(direction)
            bow = np.zeros(self.config.degree + 1)
            if side not in along_edge:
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
