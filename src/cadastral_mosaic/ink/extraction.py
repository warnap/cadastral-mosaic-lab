"""Extract the ink of a scanned map: thin dark strokes without a hue.

Old cadastral maps are drawn in black ink on yellowed paper, coloured with
washes (fields, gardens) and pink or red boundaries. The ink carries the
geometry (frame lines, parcel boundaries, roads), so it is separated from
everything else before lines are searched:

1. White balance: the paper colour becomes neutral white, so darkness is
   measured against the paper under the ink, not against pure white.
2. A black top-hat (grey closing minus the image) over ``stroke`` of the
   scan's longer side keeps strokes narrower than that and drops washes,
   stains and wide dark areas.
3. Pixels with a hue of their own (channels spread by ``max_hue_change``
   or more) are not ink: coloured boundaries and fields are dropped.
4. ``contrast`` of darkening above the surroundings counts as full ink;
   ``present`` and more counts as ink when lines are checked.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.geometry import normal_of, offsets_across


@dataclass(frozen=True)
class InkSteps:
    """The intermediate images of the ink extraction, the ink last."""

    lightness: np.ndarray  # mean of the white-balanced channels, 0-1
    closing: np.ndarray  # lightness with strokes filled in
    top_hat: np.ndarray  # closing - lightness, scaled by the contrast
    hued: np.ndarray  # pixels with a hue of their own: not ink
    ink: np.ndarray  # the ink layer, 0-1


class InkExtractor:
    """Extract the ink layer of a scan and check lines against it."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep the ink parameters."""
        self.config = config.ink
        self.paper_white = config.colour.paper_white

    def balanced(self, scan: np.ndarray, paper: np.ndarray) -> np.ndarray:
        """Return the scan white-balanced on the paper colour, 0-1."""
        scaled = scan.astype(np.float32) / paper * self.paper_white
        return np.clip(scaled, 0, 1)

    def darkness(self, scan: np.ndarray, paper: np.ndarray) -> np.ndarray:
        """Return how much darker than the paper each pixel is, 0 to 1."""
        return 1 - self.balanced(scan, paper).mean(axis=2)

    def steps(
        self, scan: np.ndarray, paper: np.ndarray, longer: int | None = None
    ) -> InkSteps:
        """Return the steps of the ink extraction, the ink last.

        Stroke widths follow the whole scan's size: ``longer`` is the
        longer side of the scan a piece is cut from (default: this one).
        """
        balanced = self.balanced(scan, paper)
        lightness = balanced.mean(axis=2)
        spread = balanced.max(axis=2) - balanced.min(axis=2)
        hued = spread >= self.config.max_hue_change
        del balanced
        longer = longer or max(scan.shape[:2])
        size = max(5, round(self.config.stroke * longer) | 1)
        closing = ndimage.grey_closing(lightness, size=(size, size))
        top_hat = np.clip((closing - lightness) / self.config.contrast, 0, 1)
        ink = np.where(hued, 0, top_hat).astype(np.float32)
        return InkSteps(lightness, closing, top_hat, hued, ink)

    def layer(self, scan: np.ndarray, paper: np.ndarray) -> np.ndarray:
        """Return the ink layer of a scan, 0 to 1 (see steps)."""
        return self.steps(scan, paper).ink

    def counted(self, ink: np.ndarray) -> np.ndarray:
        """Return where an ink layer counts as ink (faint lines too)."""
        return ink >= self.config.present

    def inked_along(
        self, ink: np.ndarray, start: np.ndarray, stop: np.ndarray, band: float
    ) -> np.ndarray:
        """Tell for points every ``step`` px from start to stop if inked.

        A point is inked when ink lies within ``band`` px across the line.
        """
        start, stop = np.asarray(start, float), np.asarray(stop, float)
        length = float(np.linalg.norm(stop - start))
        if length < 1:
            return np.zeros(0, dtype=bool)
        direction = (stop - start) / length
        normal = normal_of(direction)
        steps = np.arange(0, length, self.config.step)
        across = offsets_across(band)
        columns = start[0] + steps[:, None] * direction[0] + across * normal[0]
        rows = start[1] + steps[:, None] * direction[1] + across * normal[1]
        values = ndimage.map_coordinates(
            ink, [rows, columns], order=1, mode="constant"
        )
        return self.counted(values.max(axis=1))
