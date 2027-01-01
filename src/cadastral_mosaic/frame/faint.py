"""Find a frame of faint lines by its scale bar, where no line was found.

Some frames are drawn as faint dotted or dashed lines that no Hough
segment follows. Their ticks still repeat along every side. Here the
darkness above its mean across a line (local contrast, capped so that
lettering does not outweigh a line) is summed along the sheet in bands,
the bands shifted for a slight turn of the lines; the most prominent
lines near each end of the sheet are the candidates. Each is scored by
the scale bar outside it (``ScaleBar``); the best of each side are put
together, and a frame is taken when the ticks of enough sides agree and
it holds a whole section (``section`` ticks across and down).
"""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.frame.scale_bar import ScaleBar, largest_agreeing
from cadastral_mosaic.geometry import Line, Side, corners_of

Bounds = tuple[float, float, float, float]  # left, top, right, bottom


@dataclass(frozen=True)
class Candidate:
    """A faint line: where it crosses the sheet's middle, and its turn."""

    position: float  # px across the sheet (x of a plumb line, y of a level)
    turn: float  # radians off plumb or level
    prominence: float  # its contrast above the profile around it


class FaintFrameFinder:
    """Find a frame of faint lines, checked by the ticks of its sides."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Use the ``faint`` section and the scale bar's parameters."""
        self.settings = config.faint
        self.scale_bar = ScaleBar(config)

    def find(
        self, darkness: np.ndarray, ink: np.ndarray, bounds: Bounds
    ) -> np.ndarray | None:
        """Return the frame's corners (scan px), or None if none holds."""
        shortlist = {
            side: self._shortlist(darkness, ink, bounds, side)
            for side in (Side.LEFT, Side.RIGHT, Side.TOP, Side.BOTTOM)
        }
        best: tuple[float, np.ndarray] | None = None
        for lines in itertools.product(*shortlist.values()):
            frame = corners_of(dict(zip(shortlist, lines, strict=True)))
            score = None if frame is None else self._score(ink, frame)
            if score is not None and (best is None or score > best[0]):
                assert frame is not None
                best = (score, frame)
        return None if best is None else best[1]

    def _shortlist(
        self,
        darkness: np.ndarray,
        ink: np.ndarray,
        bounds: Bounds,
        side: Side,
    ) -> list[Line]:
        """Return a side's candidate lines with the clearest ticks."""
        lines = [
            self._line(candidate, side, bounds)
            for candidate in self._candidates(darkness, bounds, side)
        ]
        strengths = [
            self._strength(ink, self._provisional(line, side, bounds), side)
            for line in lines
        ]
        order = np.argsort(strengths)[::-1][: self.settings.shortlist]
        return [lines[index] for index in order]

    def _candidates(
        self, darkness: np.ndarray, bounds: Bounds, side: Side
    ) -> list[Candidate]:
        """Return the most prominent faint lines near one end of the sheet.

        Plumb lines are looked for down the rows, level ones across them
        (on the image turned over its diagonal).
        """
        settings = self.settings
        plumb = not side.is_horizontal
        local = self._contrast(darkness if plumb else darkness.T)
        start, top, stop, bottom = (
            bounds if plumb else (bounds[1], bounds[0], bounds[3], bounds[2])
        )
        reach = settings.zone * (stop - start)
        zone = (stop - reach, stop) if side.is_far else (start, start + reach)
        found = []
        for turn, profile in self._profiles(local, top, bottom):
            peaks, properties = signal.find_peaks(profile, prominence=0)
            inside = (peaks >= zone[0]) & (peaks < zone[1])
            found += [
                Candidate(float(peak), turn, float(prominence))
                for peak, prominence in zip(
                    peaks[inside],
                    properties["prominences"][inside],
                    strict=True,
                )
            ]
        return self._apart(found, settings.apart * min(darkness.shape))

    def _contrast(self, values: np.ndarray) -> np.ndarray:
        """Return the darkness above its mean across plumb lines, capped."""
        width = round(self.settings.contrast * min(values.shape)) | 1
        local = values - ndimage.uniform_filter1d(values, width, axis=1)
        return np.clip(local, 0, self.settings.cap)

    def _profiles(
        self, local: np.ndarray, top: float, bottom: float
    ) -> list[tuple[float, np.ndarray]]:
        """Return the contrast summed along the lines, for each turn tried.

        Lines run down the rows; the sheet's ends (``inset``) are left
        out; each band's profile is shifted by its distance from the
        middle times the turn's tangent.
        """
        settings = self.settings
        inset = settings.inset * (bottom - top)
        edges = np.linspace(top + inset, bottom - inset, settings.bands + 1)
        edges = edges.astype(int)
        profiles = [
            local[first:last].mean(axis=0)
            for first, last in itertools.pairwise(edges)
        ]
        centres = (edges[:-1] + edges[1:]) / 2 - (top + bottom) / 2
        across = np.arange(local.shape[1], dtype=float)
        limit, step = settings.max_turn, settings.turn_step
        summed = []
        for turn in np.deg2rad(np.arange(-limit, limit + step / 2, step)):
            shifted = [
                np.interp(across + centre * np.tan(turn), across, profile)
                for profile, centre in zip(profiles, centres, strict=True)
            ]
            summed.append((float(turn), np.mean(shifted, axis=0)))
        return summed

    def _apart(self, found: list[Candidate], apart: float) -> list[Candidate]:
        """Return the ``keep`` most prominent lines, ``apart`` px apart."""
        kept: list[Candidate] = []
        for candidate in sorted(
            found, key=lambda line: line.prominence, reverse=True
        ):
            if all(
                abs(candidate.position - other.position) > apart
                for other in kept
            ):
                kept.append(candidate)
            if len(kept) == self.settings.keep:
                break
        return kept

    @staticmethod
    def _line(candidate: Candidate, side: Side, bounds: Bounds) -> Line:
        """Return a candidate as a line on the scan (x, y)."""
        left, top, right, bottom = bounds
        sine, cosine = np.sin(candidate.turn), np.cos(candidate.turn)
        if side.is_horizontal:
            point = np.array([(left + right) / 2, candidate.position])
            return Line(point, np.array([cosine, sine]))
        point = np.array([candidate.position, (top + bottom) / 2])
        return Line(point, np.array([sine, cosine]))

    def _provisional(
        self, line: Line, side: Side, bounds: Bounds
    ) -> np.ndarray:
        """Return a frame with one candidate side, the rest at the inset."""
        left, top, right, bottom = bounds
        inset = self.settings.inset
        middle = np.array([(left + right) / 2, (top + bottom) / 2])
        across = inset * np.array([right - left, bottom - top])
        low, high = (
            np.array([left, top]) + across,
            np.array([right, bottom]) - across,
        )
        level, plumb = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        lines = {
            Side.TOP: Line(np.array([middle[0], low[1]]), level),
            Side.BOTTOM: Line(np.array([middle[0], high[1]]), level),
            Side.LEFT: Line(np.array([low[0], middle[1]]), plumb),
            Side.RIGHT: Line(np.array([high[0], middle[1]]), plumb),
        }
        lines[side] = line
        lines[side.opposite] = Line(middle, line.direction)
        frame = corners_of(lines)
        assert frame is not None
        return frame

    def _strength(
        self, ink: np.ndarray, frame: np.ndarray, side: Side
    ) -> float:
        """Return how clearly ticks repeat outside one side of a frame."""
        others = {other for other in Side if other != side}
        return self.scale_bar.periods(ink, frame, others)[side].strength

    def _score(self, ink: np.ndarray, frame: np.ndarray) -> float | None:
        """Return a frame's mean tick strength, None if it does not hold.

        At least ``min_sides`` sides carry ticks of one period, and the
        frame is ``section`` ticks across and down within ``tolerance``.
        """
        settings = self.settings
        ticks = self.scale_bar.periods(ink, frame, set())
        strong = [
            tick.period
            for tick in ticks.values()
            if tick.period is not None
            and tick.strength >= self.scale_bar.config.strength
        ]
        agreeing = largest_agreeing(strong, self.scale_bar.config.agree)
        if len(agreeing) < settings.min_sides:
            return None
        period = float(np.median(agreeing))
        across = np.linalg.norm(frame[[1, 2]] - frame[[0, 3]], axis=1).mean()
        down = np.linalg.norm(frame[[3, 2]] - frame[[0, 1]], axis=1).mean()
        wanted_across, wanted_down = settings.section
        if (
            abs(across / period - wanted_across) > settings.tolerance
            or abs(down / period - wanted_down) > settings.tolerance
        ):
            return None
        return float(np.mean([tick.strength for tick in ticks.values()]))
