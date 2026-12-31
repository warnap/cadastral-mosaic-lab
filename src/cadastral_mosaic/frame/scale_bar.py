"""Measure the frame's scale bar: ticks every 40 fathoms outside each side.

The period gives each scan's absolute scale: a whole survey section's
frame is 25 ticks wide, whatever the scan's resolution.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.geometry import SIDES, Side, across_line, outward_normal
from cadastral_mosaic.ink.extraction import InkExtractor


def largest_agreeing(periods: list[float], agree: float) -> list[float]:
    """Return the largest group of periods within ``agree`` of one of them.

    The first such group wins a tie; empty when there are no periods.
    """
    best: list[float] = []
    for candidate in periods:
        members = [
            period
            for period in periods
            if abs(period / candidate - 1) <= agree
        ]
        if len(members) > len(best):
            best = members
    return best


@dataclass(frozen=True)
class TickPeriod:
    """The scale bar along one frame side: its period and how clear."""

    period: float | None  # scan px between ticks
    strength: float  # mean autocorrelation at the period's multiples


class ScaleBar:
    """Measure the tick period along each side and the scan's period."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep the scale bar parameters."""
        self.config = config.scale_bar
        self.inks = InkExtractor(config)
        self.profile_ends = config.fragment.profile_ends

    def periods(
        self, ink: np.ndarray, frame: np.ndarray, along_edge: set[Side]
    ) -> dict[Side, TickPeriod]:
        """Measure the scale bar's period along each side with a line.

        The frame carries ticks every 40 fathoms just outside each side.
        Along the side, the share of ink across a band from ``near``
        to ``far`` outside the line (less its running median: stains
        and lettering) rises at every tick; the period is the one whose
        first ``harmonics`` multiples the profile's autocorrelation
        agrees with best, to ``step`` px.
        """
        return {
            side: self._period(self._profile(ink, frame, side), ink)
            for side in SIDES
            if side not in along_edge
        }

    def _profile(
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
            round(settings.near * short),
            round(settings.far * short) + 1,
        )
        band = ndimage.map_coordinates(
            ink,
            across_line(start, direction, outwards, along, offsets),
            order=1,
            cval=0,
        )
        profile = self.inks.counted(band).mean(axis=1)
        window = max(3, round(settings.detrend * short) | 1)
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
            settings.shortest * short,
            settings.longest * short,
            settings.step,
        )
        multiples = periods[:, None] * np.arange(1, settings.harmonics + 1)
        fits = multiples[:, -1] < correlation.size - 1
        if not fits.any():
            return TickPeriod(None, 0.0)
        lags = np.arange(correlation.size)
        scores = np.interp(multiples[fits], lags, correlation).mean(axis=1)
        best = int(np.argmax(scores))
        return TickPeriod(float(periods[fits][best]), float(scores[best]))

    def scan_period(self, ticks: dict[Side, TickPeriod]) -> float | None:
        """Return the scan's tick period: the median of agreeing sides.

        Sides scoring at least ``strength`` vote; the largest group
        within ``agree`` of each other, of two sides or more, wins.
        """
        strong = [
            tick.period
            for tick in ticks.values()
            if tick.period is not None
            and tick.strength >= self.config.strength
        ]
        best = largest_agreeing(strong, self.config.agree)
        return float(np.median(best)) if len(best) >= 2 else None
