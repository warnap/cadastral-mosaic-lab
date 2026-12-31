"""Mend seams: line the content up across each, bending the fragments.

The matched crossings of a seam give how far the content still disagrees
along it; both fragments are bent by half of it near the seam, not in
their middle.
"""

from dataclasses import replace

import numpy as np

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.fragment import Key, MapFragment
from cadastral_mosaic.geometry import Side
from cadastral_mosaic.layout.search import Position
from cadastral_mosaic.matching import Seam, SeamDirection
from cadastral_mosaic.warping import bend_image


class SeamMender:
    """Fit and mend how far each seam's content disagrees along it."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep the mending parameters."""
        self.config = config
        self.settings = config.mending

    def mend(
        self,
        seams: list[Seam],
        placed: dict[Key, Position],
        laid: dict[Key, MapFragment],
    ) -> tuple[
        dict[Key, MapFragment],
        list[Seam],
        dict[Key, list[tuple[Side, float, float]]],
    ]:
        """Line content up across each seam, bending the fragments.

        The matched crossings of a seam (within ``reach``) give how
        far the content disagrees along it; a shift that may change
        linearly along the seam (by at most ``tilt``) is fitted to
        them, without crossings further than ``trim`` from the fit.
        Each fragment takes half of it, fading over ``fade`` inwards,
        so the seam meets and the middle stays. Seams get their remaining
        disagreement as the residual (rms px). Return the fragments bent,
        the seams and the bends (for the export).
        """
        bends: dict[Key, list[tuple[Side, float, float]]] = {
            key: [] for key in placed
        }
        mended = []
        for seam in seams:
            if seam.first not in placed or seam.second not in placed:
                mended.append(seam)
                continue
            found = self._disagreement(seam, placed, laid)
            if found is None:
                mended.append(seam)
                continue
            shift, tilt, residual = found
            along = 1 if seam.where == SeamDirection.RIGHT else 0
            mine, theirs = seam.sides
            start_first = placed[seam.first][along]
            start_second = placed[seam.second][along]
            bends[seam.first].append(
                (mine, (shift + tilt * start_first) / 2, tilt / 2)
            )
            bends[seam.second].append(
                (theirs, -(shift + tilt * start_second) / 2, -tilt / 2)
            )
            mended.append(replace(seam, residual=residual))
        fade = self.settings.fade * self.config.fragment.sheet_width
        bent = {
            key: replace(
                fragment,
                colour=bend_image(fragment.colour, bends[key], fade),
                ink=bend_image(fragment.ink, bends[key], fade),
            )
            if bends.get(key)
            else fragment
            for key, fragment in laid.items()
        }
        return bent, mended, bends

    def _disagreement(
        self,
        seam: Seam,
        placed: dict[Key, Position],
        laid: dict[Key, MapFragment],
    ) -> tuple[float, float, float] | None:
        """Fit how a seam's content disagrees along it; None without evidence.

        Return the shift at mosaic position 0 along the seam, its change
        per px (tilt) and the crossings' remaining rms disagreement.
        """
        settings = self.settings
        minimum = self.config.matching.min_crossings
        found = self._differences(seam, placed, laid)
        if found is None:
            return None
        first, differences = found
        reach = settings.reach * self.config.fragment.sheet_width
        close = np.abs(differences) <= reach
        if close.sum() < minimum:
            return None
        level = np.median(differences[close])
        keep = close & (np.abs(differences - level) <= 2 * settings.trim)
        for _ in range(3):
            if keep.sum() < minimum:
                return None
            tilt, shift = np.polyfit(first[keep], differences[keep], 1)
            tilt = float(np.clip(tilt, -settings.tilt, settings.tilt))
            shift = float(np.median(differences[keep] - tilt * first[keep]))
            misses = differences - (shift + tilt * first)
            keep = close & (np.abs(misses) <= settings.trim)
        if keep.sum() < minimum:
            return None
        residual = float(np.sqrt(np.mean(misses[keep] ** 2)))
        return shift, tilt, residual

    def _differences(
        self,
        seam: Seam,
        placed: dict[Key, Position],
        laid: dict[Key, MapFragment],
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Return the first side's crossings and how far off the nearest.

        Positions along the seam in the mosaic; None with fewer than
        ``min_crossings`` on a side.
        """
        minimum = self.config.matching.min_crossings
        along = 1 if seam.where == SeamDirection.RIGHT else 0
        mine, theirs = seam.sides
        first = (
            laid[seam.first].edges[mine].positions + placed[seam.first][along]
        )
        second = (
            laid[seam.second].edges[theirs].positions
            + placed[seam.second][along]
        )
        if len(first) < minimum or len(second) < minimum:
            return None
        gaps = second[None, :] - first[:, None]
        nearest = np.abs(gaps).argmin(axis=1)
        return first, gaps[np.arange(len(first)), nearest]
