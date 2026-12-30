"""Colour classes of an old map: paper, map colour, washes, red lines.

Everything is judged on white-balanced pixels: the paper colour scaled
to ``paper_white`` neutral white. Map colour is a spread of the channels
that is not the paper's own yellow-brown (stains are blue-poor and about
as red as green); washes are darker than the paper and neutral.
"""

import numpy as np
from scipy import ndimage

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT


class ColourClassifier:
    """Classify white-balanced pixels of a scan or a fragment."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep the colour and boundary parameters."""
        self.colour = config.colour
        self.ink_present = config.ink.present
        self.red_margin = config.boundary.red

    def balance(self, rgb: np.ndarray, paper: np.ndarray) -> np.ndarray:
        """Scale channels so that the paper colour becomes neutral white."""
        balanced = rgb / np.maximum(paper, 1e-3) * self.colour.paper_white
        return np.clip(balanced, 0, 1).astype(np.float32)

    def balance_on_median(self, colour: np.ndarray) -> np.ndarray:
        """White-balance a fragment (0-1) on its median colour (its paper)."""
        paper = np.median(colour.reshape(-1, 3), axis=0)
        return np.clip(
            colour / np.maximum(paper, 1e-3) * self.colour.paper_white, 0, 1
        )

    def spread(self, balanced: np.ndarray) -> np.ndarray:
        """Return the spread of the channels of each pixel."""
        return balanced.max(axis=2) - balanced.min(axis=2)

    def map_colour(self, balanced: np.ndarray) -> np.ndarray:
        """Return where balanced pixels show map colour, not stains."""
        red, green, blue = (balanced[..., channel] for channel in range(3))
        spread = self.spread(balanced)
        stain = (
            (blue <= red)
            & (blue <= green)
            & (np.abs(red - green) < 0.5 * spread)
        )
        return (spread > self.colour.spread) & ~stain

    def white(self, balanced: np.ndarray) -> np.ndarray:
        """Return where balanced pixels are white paper: bright, neutral."""
        bright = balanced.mean(axis=2) > self.colour.white_level
        return bright & (self.spread(balanced) < self.colour.neutral_spread)

    def wash(self, balanced: np.ndarray) -> np.ndarray:
        """Return where balanced pixels are a neutral wash, darker."""
        dark = balanced.mean(axis=2) < self.colour.white_level
        return dark & (self.spread(balanced) < self.colour.neutral_spread)

    def fragment_colour(self, colour: np.ndarray) -> np.ndarray:
        """Return where a straightened fragment (0-1) shows map colour."""
        return self.map_colour(self.balance_on_median(colour))

    def map_area(self, colour: np.ndarray, ink: np.ndarray) -> np.ndarray:
        """Return a fragment's map area: its colour and washes, no specks.

        Washes are neutral and darker than the paper, not ink (grey woods,
        waste land).
        """
        balanced = self.balance_on_median(colour)
        washed = self.wash(balanced) & (ink < self.ink_present)
        area = self.map_colour(balanced) | washed
        area = ndimage.binary_opening(area, iterations=2)
        return ndimage.binary_closing(area, iterations=2)

    def red(self, balanced: np.ndarray) -> np.ndarray:
        """Return where balanced pixels are red or pink (boundary lines)."""
        red = balanced[..., 0].astype(np.float32)
        others = np.maximum(balanced[..., 1], balanced[..., 2])
        return (red - others) > self.red_margin
