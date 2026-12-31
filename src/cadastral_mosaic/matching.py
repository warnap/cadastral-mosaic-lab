"""Compare two fragment edges: do the lines of one run on across the other.

Two sides are compared piece by piece: the overlap is cut into short
windows (``window`` of the shorter side, half overlapping) and the
correlation of the profiles is averaged over the windows with ink in
both (blank stretches prove nothing). Profiles are of the ink, of where
the map is and of which map colour lies along the side. Crossings are
matched between the two sides: same place within ``cross_match`` px and,
with drifts known, the line running on in the same direction. Full
sheets lie in the grid of sections, so their shift along a seam stays
small; a strip may lie anywhere along a side, so it slides to where most
crossings line up and is scored by how far its matches exceed chance.
"""

from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.fragment import FragmentEdge, Key, MapFragment
from cadastral_mosaic.geometry import Side


class SeamDirection(Enum):
    """Where the second fragment of a seam lies from the first."""

    RIGHT = auto()
    BELOW = auto()

    @property
    def sides(self) -> tuple[Side, Side]:
        """Return the sides of the first and second fragment that meet."""
        if self == SeamDirection.RIGHT:
            return Side.RIGHT, Side.LEFT
        return Side.BOTTOM, Side.TOP

    @property
    def along(self) -> int:
        """Return the axis (0: x, 1: y) the seam runs along."""
        return 1 if self == SeamDirection.RIGHT else 0


class SeamKind(Enum):
    """What placed the second fragment of a seam."""

    GRID = auto()  # full sheets on the grid of sections
    STRIP = auto()  # a strip whose crossings match beyond chance
    FIT = auto()  # a strip fitted flush with an edge (to be checked)
    LAYOUT = auto()  # an attached flap, where declared (to be checked)


@dataclass(frozen=True)
class Seam:
    """Fragment ``second`` meets fragment ``first`` on its right or below."""

    first: Key
    second: Key
    where: SeamDirection
    shift: int  # px ``second`` is moved along the seam from first's start
    score: float  # correlation of the windows plus the crossings' bonus
    correlation: float = -1.0  # mean over windows with ink (-1: blank)
    crossings: int = 0  # lines crossing the seam matched on both sides
    windows: int = 0  # windows with ink on both sides
    kind: SeamKind = SeamKind.GRID
    residual: float = 0.0  # px the content still disagrees by (rms)
    offset: int = 0  # full sheets: second off first's row or column by
    # half sections
    chance: float = -1.0  # matched crossings beyond chance (sd)
    declared: bool = False  # declared by hand (ConnectionGrid.connect)

    @property
    def sides(self) -> tuple[Side, Side]:
        """Return the sides of ``first`` and ``second`` that meet."""
        return self.where.sides


def split_crossings(
    crossings: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return the positions and drifts of crossings (drifts may be None)."""
    table = np.asarray(crossings, dtype=float)
    if table.ndim == 2:
        return table[:, 0], table[:, 1]
    return table, None


class EdgeMatcher:
    """Score how well two fragment edges continue each other."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep the matching parameters."""
        self.config = config.matching

    def is_weak(self, seam: Seam) -> bool:
        """Whether a seam rests on little evidence (to be checked by eye)."""
        return (
            seam.score < self.config.min_score
            or seam.crossings < self.config.min_crossings
        )

    def continuing(
        self, first: np.ndarray, second: np.ndarray, shift: float
    ) -> np.ndarray:
        """Return which crossings of ``first`` and ``second`` continue.

        ``second`` is moved by ``shift``. A pair continues when the
        positions are within ``cross_match`` px and, with drifts known,
        the line runs on in the same direction: drifts are measured
        inwards on each side, so a straight line has opposite ones.
        """
        first_positions, first_drifts = split_crossings(first)
        second_positions, second_drifts = split_crossings(second)
        gaps = first_positions[:, None] - (second_positions + shift)[None, :]
        close = np.abs(gaps) <= self.config.cross_match
        if first_drifts is not None and second_drifts is not None:
            turns = np.abs(first_drifts[:, None] + second_drifts[None, :])
            close &= turns <= self.config.drift_match
        return close

    def matched_count(
        self, first: np.ndarray, second: np.ndarray, shift: float
    ) -> int:
        """Return how many crossings of ``second`` continue on ``first``."""
        return int(self.continuing(first, second, shift).any(axis=0).sum())

    def _shift_of(
        self, first: np.ndarray, second: np.ndarray, shift: float
    ) -> tuple[int, int]:
        """Return the median shift of the pairs continuing, and their count."""
        close = self.continuing(first, second, shift)
        matched = close.any(axis=0)
        if not matched.any():
            return round(shift), 0
        first_positions, _ = split_crossings(first)
        second_positions, _ = split_crossings(second)
        gaps = np.where(
            close,
            np.abs(
                first_positions[:, None] - (second_positions + shift)[None, :]
            ),
            np.inf,
        )
        nearest = gaps.argmin(axis=0)
        differences = (first_positions[nearest] - second_positions)[matched]
        return round(float(np.median(differences))), int(matched.sum())

    def refine_shift(
        self,
        first: np.ndarray,
        second: np.ndarray,
        length: int,
        centre: int = 0,
    ) -> tuple[int, int]:
        """Return the shift lining up two sides' crossings, and the matches.

        Every shift within ``cross_reach`` of the side around ``centre``
        is tried; the one where most crossings of ``second`` continue on
        ``first`` wins (ties: the nearer to the centre), and the median of
        the pairs' differences is the shift. With fewer than
        ``min_crossings`` matched, ``centre`` stays.
        """
        if len(first) == 0 or len(second) == 0:
            return centre, 0
        reach = round(self.config.cross_reach * length)
        best_count, best_shift = 0, centre
        for step in sorted(range(-reach, reach + 1), key=abs):
            count = self.matched_count(first, second, centre + step)
            if count > best_count:
                best_count, best_shift = count, centre + step
        if best_count < self.config.min_crossings:
            return centre, best_count
        return self._shift_of(first, second, best_shift)

    def slide(
        self, first: np.ndarray, second: np.ndarray, low: int, high: int
    ) -> tuple[int, int]:
        """Return the shift (low to high) where most crossings continue.

        Every pair of crossings running on in the same direction proposes
        a shift; the one where most continue wins, refined to the median
        of its pairs' differences.
        """
        if len(first) == 0 or len(second) == 0:
            return 0, 0
        first_positions, first_drifts = split_crossings(first)
        second_positions, second_drifts = split_crossings(second)
        proposals = first_positions[:, None] - second_positions[None, :]
        if first_drifts is not None and second_drifts is not None:
            turns = np.abs(first_drifts[:, None] + second_drifts[None, :])
            proposals = proposals[turns <= self.config.drift_match]
        proposals = proposals.ravel()
        proposals = proposals[(proposals >= low) & (proposals <= high)]
        best_count, best_shift = 0, 0.0
        for shift in proposals:
            count = self.matched_count(first, second, shift)
            if count > best_count:
                best_count, best_shift = count, float(shift)
        if best_count == 0:
            return 0, 0
        return self._shift_of(first, second, best_shift)

    def beyond_chance(
        self, first: np.ndarray, second: np.ndarray, shift: int, matched: int
    ) -> float:
        """Return how far matched crossings exceed chance (sd).

        Over the overlap of the two sides, crossings placed at random
        would match ``n1 * n2 * (2 cross_match + 1) / overlap`` times,
        times the share of pairs running in the same direction; the score
        is (matched - chance) / sqrt(chance + 1).
        """
        first_positions, first_drifts = split_crossings(first)
        second_positions, second_drifts = split_crossings(second)
        if (
            first_positions.size == 0
            or second_positions.size == 0
            or matched < self.config.min_crossings
        ):
            return -1.0
        moved = second_positions + shift
        low = max(first_positions.min(), moved.min())
        high = min(first_positions.max(), moved.max())
        if high <= low:
            return -1.0
        first_inside = (first_positions >= low) & (first_positions <= high)
        second_inside = (moved >= low) & (moved <= high)
        first_count = int(first_inside.sum())
        second_count = int(second_inside.sum())
        same_way = 1.0
        if (
            first_drifts is not None
            and second_drifts is not None
            and first_count
            and second_count
        ):
            turns = np.abs(
                first_drifts[first_inside][:, None]
                + second_drifts[second_inside][None, :]
            )
            same_way = float((turns <= self.config.drift_match).mean())
        chance = (
            first_count
            * second_count
            * (2 * self.config.cross_match + 1)
            / (high - low)
            * same_way
        )
        return float((matched - chance) / np.sqrt(chance + 1))

    def scores_at(
        self, first: np.ndarray, second: np.ndarray, shifts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the windowed correlation of two profiles at each shift.

        ``second[i]`` lies at ``first[i + shift]``. Over the overlap,
        windows of ``window`` of the shorter profile overlap by half; the
        score is the mean correlation over the windows with ink in both
        (spread at least ``min_signal``), weighted up to ``full_windows``
        of them; -1 with fewer than ``min_windows``. All shifts at once,
        from running sums. Return the scores and the windows counted.
        """
        values_first = first.astype(np.float64)
        values_second = second.astype(np.float64)
        shifts = np.asarray(shifts, dtype=int)
        found = self._windows(values_first.size, values_second.size, shifts)
        if found is None:
            return (
                np.full(shifts.size, -1.0),
                np.zeros(shifts.size, dtype=int),
            )
        starts, at_second, valid, size = found
        mean_product = self._mean_products(
            values_first, values_second, shifts, starts, size
        )
        correlation, inked = self._correlation(
            valid,
            self._window_stats(values_first, starts, size),
            self._window_stats(values_second, at_second, size),
            mean_product,
        )
        return self._scored(correlation, inked.sum(axis=1))

    def _correlation(
        self,
        valid: np.ndarray,
        first: tuple[np.ndarray, np.ndarray],
        second: tuple[np.ndarray, np.ndarray],
        mean_product: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return each window's correlation, and which windows have ink.

        ``first`` and ``second`` are the windows' means and variances; a
        window has ink in both with a spread of at least ``min_signal``.
        """
        mean_first, variance_first = first
        mean_second, variance_second = second
        spread_first = np.sqrt(np.maximum(variance_first, 0))
        spread_second = np.sqrt(np.maximum(variance_second, 0))
        inked = (
            valid
            & (spread_first >= self.config.min_signal)
            & (spread_second >= self.config.min_signal)
        )
        correlation = np.where(
            inked,
            (mean_product - mean_first * mean_second)
            / np.maximum(spread_first * spread_second, 1e-12),
            0,
        )
        return correlation, inked

    def _windows(
        self, count_first: int, count_second: int, shifts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
        """Return the windows of each shift: starts on both, which fit, size.

        None when a profile is shorter than a window.
        """
        size = max(
            24, round(self.config.window * min(count_first, count_second))
        )
        step = max(1, size // 2)
        low = np.maximum(0, shifts)
        span = np.minimum(count_first, shifts + count_second) - low
        count = np.where(span >= size, (span - size) // step + 1, 0)
        starts = low[:, None] + step * np.arange(max(1, count.max()))
        valid = np.arange(starts.shape[1]) < count[:, None]
        if count_first < size or count_second < size:
            return None
        # Windows that do not fit are ignored; keep their indices in range.
        starts = np.where(valid, starts, low[:, None]).clip(
            0, count_first - size
        )
        at_second = (starts - shifts[:, None]).clip(0, count_second - size)
        return starts, at_second, valid, size

    @staticmethod
    def _window_stats(
        values: np.ndarray, at: np.ndarray, size: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the mean and variance of windows starting at ``at``."""

        def window(squared: bool) -> np.ndarray:
            terms = values * values if squared else values
            sums = np.concatenate([[0.0], np.cumsum(terms)])
            return (sums[at + size] - sums[at]) / size

        mean = window(squared=False)
        return mean, window(squared=True) - mean * mean

    @staticmethod
    def _mean_products(
        first: np.ndarray,
        second: np.ndarray,
        shifts: np.ndarray,
        starts: np.ndarray,
        size: int,
    ) -> np.ndarray:
        """Return the mean product of first and moved second per window."""
        count = first.size
        # Products of first with second moved by each shift, summed along.
        padded = np.concatenate([np.zeros(count), second, np.zeros(count)])
        moved = np.lib.stride_tricks.sliding_window_view(padded, count)[
            count - shifts
        ]
        product = first[None, :] * moved  # zero where second is not
        sums = np.concatenate(
            [np.zeros((shifts.size, 1)), np.cumsum(product, axis=1)], axis=1
        )
        rows = np.arange(shifts.size)[:, None]
        return (sums[rows, starts + size] - sums[rows, starts]) / size

    def _scored(
        self, correlation: np.ndarray, windows: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the scores of windows' correlations, and their count.

        The mean over the windows with ink, weighted up to
        ``full_windows`` of them; -1 with fewer than ``min_windows``.
        """
        mean = correlation.sum(axis=1) / np.maximum(windows, 1)
        # Few windows with ink prove little: full weight from full_windows.
        score = mean * np.minimum(1.0, windows / self.config.full_windows)
        return np.where(
            windows >= self.config.min_windows, score, -1.0
        ), windows

    def match(
        self, first: np.ndarray, second: np.ndarray, centre: int = 0
    ) -> tuple[int, float, int]:
        """Return the best shift of ``second`` along ``first``, score, windows.

        Full sheets shift by at most ``max_shift`` of the side from
        ``centre``.
        """
        shifts = self._shifts(first.size, second.size, centre)
        scores, windows = self.scores_at(first, second, shifts)
        return self._best(shifts, scores, windows)

    def match_colours(
        self, first: np.ndarray, second: np.ndarray, centre: int = 0
    ) -> tuple[int, float, int]:
        """Return the best shift of two colour profiles, score, windows.

        Profiles have one row per colour channel; at each shift the score
        is the mean over the channels with a score (ink in both, see
        scores_at), the windows those of the best channel.
        """
        shifts = self._shifts(first.shape[1], second.shape[1], centre)
        scored = [
            self.scores_at(first_channel, second_channel, shifts)
            for first_channel, second_channel in zip(
                first, second, strict=True
            )
        ]
        scores = np.stack([channel_scores for channel_scores, _ in scored])
        windows = np.stack([channel_windows for _, channel_windows in scored])
        valid = scores > -1
        counted = valid.sum(axis=0)
        mean = np.where(
            counted > 0,
            np.where(valid, scores, 0).sum(axis=0) / np.maximum(counted, 1),
            -1.0,
        )
        return self._best(shifts, mean, windows.max(axis=0))

    def _shifts(
        self, first_size: int, second_size: int, centre: int
    ) -> np.ndarray:
        """Return the shifts a full sheet may lie at along a seam."""
        reach = round(self.config.max_shift * min(first_size, second_size))
        return centre + np.arange(-reach, reach + 1)

    @staticmethod
    def _best(
        shifts: np.ndarray, scores: np.ndarray, windows: np.ndarray
    ) -> tuple[int, float, int]:
        """Return the shift with the best score, the score and windows."""
        best = int(np.argmax(scores))
        if scores[best] <= -1:
            return 0, -1.0, 0
        return int(shifts[best]), float(scores[best]), int(windows[best])

    def seam_between(
        self,
        first: MapFragment,
        second: MapFragment,
        where: SeamDirection,
        offset: int = 0,
    ) -> Seam:
        """Score full sheet ``second`` meeting ``first`` on its right or below.

        ``offset``: ``second`` lies that many half sides along the seam
        (half a section off the grid). The score is the windows'
        correlation (the highest of the ink's, the map area's and the map
        colours') plus up to ``cross_bonus`` for the matched crossings.
        The shift is searched only close to none, so positions suffice;
        directions are left to strips sliding along.
        """
        mine, theirs = where.sides
        first_edge, second_edge = first.edges[mine], second.edges[theirs]
        centre = round(offset * first_edge.profile.size / 2)
        correlation, windows = self._best_correlation(
            first_edge, second_edge, centre
        )
        positions = first_edge.positions, second_edge.positions
        length = min(first_edge.profile.size, second_edge.profile.size)
        shift, matched = self.refine_shift(*positions, length, centre)
        chance = self.beyond_chance(*positions, shift, matched)
        bonus = self.crossing_bonus(matched)
        if correlation > -1:
            score = correlation + bonus
        else:
            score = bonus if bonus else -1.0
        return Seam(
            first.key,
            second.key,
            where,
            shift,
            score,
            correlation,
            matched,
            windows,
            offset=offset,
            chance=chance,
        )

    def _best_correlation(
        self, first: FragmentEdge, second: FragmentEdge, centre: int
    ) -> tuple[float, int]:
        """Return the highest of the edges' correlations, and its windows.

        Of the ink; of where the map's area begins or ends along the side
        (a boundary or wash running on, without ink lines across it); and
        of which colour runs on (fields keep their wash across).
        """
        _, correlation, windows = self.match(
            first.profile, second.profile, centre
        )
        _, by_area, area_windows = self.match(first.area, second.area, centre)
        if by_area > correlation:
            correlation, windows = by_area, area_windows
        _, by_colour, colour_windows = self.match_colours(
            first.colours, second.colours, centre
        )
        if by_colour > correlation:
            correlation, windows = by_colour, colour_windows
        return correlation, windows

    def correlation_at(
        self, first: FragmentEdge, second: FragmentEdge, shift: int
    ) -> float:
        """Return two edges' best windowed correlation at one shift.

        The highest of the ink's, the map area's and the map colours'
        (the mean of the colour channels with a score); -1 if blank.
        """
        shifts = np.array([shift])

        def at(first_profile: np.ndarray, second_profile: np.ndarray) -> float:
            scores, _ = self.scores_at(first_profile, second_profile, shifts)
            return float(scores[0])

        found = [
            at(first.profile, second.profile),
            at(first.area, second.area),
        ]
        colours = [
            at(first_channel, second_channel)
            for first_channel, second_channel in zip(
                first.colours, second.colours, strict=True
            )
        ]
        scored = [value for value in colours if value > -1]
        if scored:
            found.append(float(np.mean(scored)))
        return max(found)

    def crossing_bonus(self, matched: int) -> float:
        """Return what matched crossings add to a seam's score."""
        if matched < self.config.min_crossings:
            return 0.0
        capped = min(matched, self.config.cross_cap)
        return self.config.cross_bonus * capped / self.config.cross_cap
