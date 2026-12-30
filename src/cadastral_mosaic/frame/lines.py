"""Find straight lines in the ink: frame sides and grid lines.

Lengths are shares of the image's shorter side, so the same parameters
work on working copies and on full scans.

1. ``segments``: a probabilistic Hough transform finds line segments of
   the ink up to ``max_tilt`` degrees off level or plumb.
2. ``group``: segments are sorted to the four sides by where they lie
   and grouped into lines (same offset within ``line_width``, same
   direction within ``same_direction``), outermost first; each line's
   cover is the share of its side it runs along.
3. ``choose``: each side takes its outermost line covering ``min_cover``,
   else its best line covering ``weak_cover``.
4. ``fit`` and ``refine``: total least squares through the segments,
   then again through the ink pixels in a narrowing band around the line.
5. ``refine_on_scan``: on the full-resolution scan, ink peaks in profiles
   across the line are collected and the line most of them lie on
   (RANSAC-like) replaces it, so a parallel line close by does not pull
   it.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.transform import probabilistic_hough_line

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.geometry import SIDES, Line, Side, pixels


@dataclass
class LineCandidate:
    """Segments of one side grouped into a line.

    ``offset`` is where the line crosses the sheet's middle (across the
    side), ``direction`` its angle off level or plumb (degrees), ``cover``
    the share of the side it runs along.
    """

    segments: np.ndarray  # rows: x0, y0, x1, y1
    offset: float
    direction: float
    cover: float = 0.0
    chosen: bool = False


def covered(intervals: np.ndarray) -> float:
    """Return the length covered by the union of intervals (start, end)."""
    total, end = 0.0, -np.inf
    for start, stop in intervals[np.argsort(intervals[:, 0])]:
        if start > end:
            total += stop - start
            end = stop
        elif stop > end:
            total += stop - end
            end = stop
    return total


class LineDetector:
    """Find, group, choose and refine the lines of the ink."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep the line parameters."""
        self.config = config.lines

    def segments(self, ink: np.ndarray) -> np.ndarray:
        """Return line segments of the ink near level or plumb.

        Rows: x0, y0, x1, y1.
        """
        tilt = np.deg2rad(self.config.max_tilt)
        step = np.deg2rad(self.config.hough_angle_step)
        angles = np.concatenate(
            [
                np.arange(-np.pi / 2, -np.pi / 2 + tilt, step),  # level
                np.arange(np.pi / 2 - tilt, np.pi / 2, step),
                np.arange(-tilt, tilt, step),  # plumb
            ]
        )
        found = probabilistic_hough_line(
            ink,
            threshold=self.config.hough_threshold,
            line_length=pixels(self.config.segment, ink.shape),
            line_gap=pixels(self.config.segment_gap, ink.shape),
            theta=angles,
            rng=0,
        )
        return np.array(
            [(x0, y0, x1, y1) for (x0, y0), (x1, y1) in found], dtype=float
        ).reshape(-1, 4)

    def group(
        self, found: np.ndarray, sheet: np.ndarray
    ) -> dict[Side, list[LineCandidate]]:
        """Group each side's segments into lines, outermost first."""
        rows, columns = np.nonzero(sheet)
        centre_x = (columns.min() + columns.max()) / 2
        centre_y = (rows.min() + rows.max()) / 2
        extent = {
            Side.TOP: float(np.ptp(columns)),
            Side.BOTTOM: float(np.ptp(columns)),
            Side.LEFT: float(np.ptp(rows)),
            Side.RIGHT: float(np.ptp(rows)),
        }
        run_x = found[:, 2] - found[:, 0]
        run_y = found[:, 3] - found[:, 1]
        angle = np.degrees(np.arctan2(run_y, run_x))
        angle = (angle + 90) % 180 - 90  # (-90, 90]
        level = np.abs(angle) <= self.config.max_tilt
        middle_x = (found[:, 0] + found[:, 2]) / 2
        middle_y = (found[:, 1] + found[:, 3]) / 2
        width = pixels(self.config.line_width, sheet.shape)
        grouped = {}
        for side in SIDES:
            horizontal = side.is_horizontal
            if horizontal:
                above = middle_y < centre_y
                chosen = level & (above if side == Side.TOP else ~above)
                slope = np.tan(np.radians(angle))
                offset = middle_y + slope * (centre_x - middle_x)
                direction = angle
            else:
                before = middle_x < centre_x
                chosen = ~level & (before if side == Side.LEFT else ~before)
                plumb = angle - 90 * np.sign(angle)  # degrees off plumb
                slope = np.tan(np.radians(-plumb))
                offset = middle_x + slope * (centre_y - middle_y)
                direction = plumb
            index = np.flatnonzero(chosen)
            outward = 1 if side.is_far else -1
            index = index[np.argsort(-outward * offset[index])]
            members: list[list[int]] = []
            lines: list[LineCandidate] = []
            for segment in index:
                for line, line_members in zip(lines, members, strict=True):
                    if (
                        abs(offset[segment] - line.offset) <= width
                        and abs(direction[segment] - line.direction)
                        <= self.config.same_direction
                    ):
                        line_members.append(segment)
                        break
                else:
                    lines.append(
                        LineCandidate(
                            found[[segment]],
                            offset[segment],
                            direction[segment],
                        )
                    )
                    members.append([segment])
            for line, line_members in zip(lines, members, strict=True):
                line.segments = found[line_members]
                ends = line.segments[:, [0, 2] if horizontal else [1, 3]]
                length = covered(np.sort(ends, axis=1))
                line.cover = length / max(extent[side], 1)
            grouped[side] = lines
        return grouped

    def choose(
        self, lines: dict[Side, list[LineCandidate]]
    ) -> tuple[dict[Side, LineCandidate | None], dict[Side, float]]:
        """Return each side's frame line and its cover.

        The outermost line covering ``min_cover``, else the best covering
        ``weak_cover``, else none.
        """
        chosen: dict[Side, LineCandidate | None] = {}
        cover = {}
        for side, candidates in lines.items():
            strong = [
                line
                for line in candidates
                if line.cover >= self.config.min_cover
            ]
            line: LineCandidate | None
            if strong:
                line = strong[0]  # the outermost
            else:
                weak = [
                    candidate
                    for candidate in candidates
                    if candidate.cover >= self.config.weak_cover
                ]
                line = (
                    max(weak, key=lambda candidate: candidate.cover)
                    if weak
                    else None
                )
            chosen[side] = line
            cover[side] = 0.0 if line is None else min(1.0, line.cover)
            if line is not None:
                line.chosen = True
        return chosen, cover

    @staticmethod
    def fit(segments: np.ndarray) -> Line:
        """Return the total least squares line through segments."""
        points = []
        for x0, y0, x1, y1 in segments:
            count = max(2, int(np.hypot(x1 - x0, y1 - y0) // 4))
            share = np.linspace(0, 1, count)[:, None]
            points.append(
                np.hstack([x0 + share * (x1 - x0), y0 + share * (y1 - y0)])
            )
        return Line.through(np.vstack(points))

    def refine(
        self, ink: np.ndarray, line: Line, segments: np.ndarray
    ) -> Line:
        """Fit a line again to the ink pixels in a narrowing band around it.

        Only the stretch its segments cover (plus a margin of ``segment``)
        counts, not neighbouring lines or lettering beyond them. The
        result runs along the middle of the drawn line.
        """
        rows, columns = np.nonzero(ink)
        points = np.column_stack([columns, rows]).astype(float)
        ends = line.along(segments.reshape(-1, 2))
        margin = pixels(self.config.segment, ink.shape)
        along = points @ line.direction
        stretch = (along >= ends.min() - margin) & (
            along <= ends.max() + margin
        )
        for share in self.config.refine_bands:
            band = max(1.0, share * min(ink.shape))
            distance = np.abs((points - line.point) @ line.normal)
            near = stretch & (distance <= band)
            if near.sum() < 2:
                break
            line = Line.through(points[near])
        return line

    def refine_on_scan(
        self, darkness: np.ndarray, line: Line, start: float, stop: float
    ) -> Line:
        """Fit a line again on the scan itself; keep it if that fails.

        Along the line from ``start`` to ``stop`` (positions along its
        direction), every ``along_step`` px a profile of darkness across
        it (``full_reach`` of the scan's shorter side either way) is
        taken and its ink peaks collected; the line most peaks lie on
        (the one running along the whole side, not a second, parallel
        line close by) is fitted to them.
        """
        reach = self.config.full_reach * min(darkness.shape)
        across = np.arange(-reach, reach + 0.5, 0.5)
        along = (
            np.arange(start, stop, self.config.along_step)
            - line.point @ line.direction
        )
        normal = line.normal
        columns = (
            line.point[0]
            + along[:, None] * line.direction[0]
            + across * normal[0]
        )
        rows = (
            line.point[1]
            + along[:, None] * line.direction[1]
            + across * normal[1]
        )
        profile = ndimage.map_coordinates(
            darkness, [rows, columns], order=1, mode="nearest"
        )
        level = np.median(profile, axis=1, keepdims=True)
        peak = (
            (profile[:, 1:-1] >= profile[:, :-2])
            & (profile[:, 1:-1] >= profile[:, 2:])
            & (profile[:, 1:-1] - level > self.config.peak)
        )
        peak_rows, peak_columns = np.nonzero(peak)
        if peak_rows.size == 0:
            return line
        positions, offsets = along[peak_rows], across[peak_columns + 1]
        keep = self._peaks_on_one_line(positions, offsets)
        if keep.sum() < self.config.min_peaks:
            return line
        slope, intercept = np.polyfit(positions[keep], offsets[keep], 1)
        turned = line.direction + slope * normal
        return Line(
            line.point + intercept * normal, turned / np.linalg.norm(turned)
        )

    def _peaks_on_one_line(
        self, positions: np.ndarray, offsets: np.ndarray
    ) -> np.ndarray:
        """Return the peaks on the line most of them lie on.

        Pairs of peaks propose lines (offset = intercept + slope *
        position) nearly in the found direction (slope up to
        ``max_slope``); the one with most peaks within ``trim`` px wins,
        ties to the one nearest the found line.
        """
        generator = np.random.default_rng(0)
        best = np.zeros(positions.size, dtype=bool)
        best_score = (-1, 0.0)
        if positions.size < 2:
            return best
        for _ in range(self.config.trials):
            first, second = generator.choice(positions.size, 2, replace=False)
            if positions[first] == positions[second]:
                continue
            slope = (offsets[second] - offsets[first]) / (
                positions[second] - positions[first]
            )
            if abs(slope) > self.config.max_slope:
                continue
            intercept = offsets[first] - slope * positions[first]
            fitted = intercept + slope * positions
            on_line = np.abs(offsets - fitted) <= self.config.trim
            score = (int(on_line.sum()), -abs(intercept))
            if score > best_score:
                best, best_score = on_line, score
        return best
