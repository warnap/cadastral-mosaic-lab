"""Prepare a scan for frame detection: working copy, paper, dark pixels.

The work is done on a copy whose shorter side is at most ``work_size``
px; lengths are shares of that copy's shorter side.

1. The black scanner background is set aside (thin dark lines are not
   background); the rest is the sheet.
2. White balance on the old paper: its colour is the most frequent colour
   of the sheet (nearly black and neutral white pixels, such as the white
   fill behind torn edges, left out); channels are scaled so that it
   becomes neutral white. Pixels close to it make up the paper area,
   which decides what is shown (not what is searched).
3. Paper flattening (dividing by the paper colour estimated everywhere)
   and sharpening; ink turns towards black: darker than the paper with no
   hue of its own.
4. Colour, ink and white paper: colour is a spread of the channels that
   is not the paper's own yellow-brown (stains).
"""

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.filters import unsharp_mask

from cadastral_mosaic.colour import ColourClassifier
from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.geometry import largest_component, pixels

Image.MAX_IMAGE_PIXELS = None  # scans are large, but trusted


@dataclass(frozen=True)
class PixelClasses:
    """Masks of the working copy: map colour, ink and white paper."""

    colour: np.ndarray
    ink: np.ndarray
    white: np.ndarray


@dataclass(frozen=True)
class WorkCopy:
    """A scan prepared for frame detection (working copy pixels)."""

    rgb: np.ndarray  # the scan scaled down, uint8
    scale: float  # working copy px per scan px
    sheet: np.ndarray  # everything but the scanner background
    inner: np.ndarray  # the sheet without its edge
    paper: np.ndarray  # the paper colour (RGB, 0-255)
    paper_area: np.ndarray  # pixels close to the paper colour, closed
    balanced: np.ndarray  # white-balanced on the paper, 0-1
    dark: np.ndarray  # towards black: darker than paper, no hue
    classes: PixelClasses


class ScanPreparer:
    """Turn a scan into a working copy with its paper and dark pixels."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep the scan parameters."""
        self.config = config.scan
        self.max_hue_change = config.ink.max_hue_change
        self.colours = ColourClassifier(config)

    def is_white_page(self, rgb: np.ndarray) -> bool:
        """Whether a scan is a white page (an archive card), not a map.

        Map sheets are old paper (on the black scanner background); a
        white page is neutral white with some black (lettering, a strip
        of the scanner): less than ``white_page_paper`` of it is anything
        else. Checked on a small copy.
        """
        step = max(1, min(rgb.shape[:2]) // 200)
        small = rgb[::step][:, ::step].astype(np.int32)
        low, high = small.min(axis=2), small.max(axis=2)
        black = high < self.config.black
        white = (low > self.config.white_fill) & (
            high - low < self.config.white_spread
        )
        return bool((~white & ~black).mean() < self.config.white_page_paper)

    def prepare(self, scan: np.ndarray) -> WorkCopy:
        """Return the working copy with everything frame detection needs."""
        rgb, scale = self.work_copy(scan)
        sheet = self.sheet(rgb)
        paper = self.paper_colour(rgb, sheet)
        paper_area = self.paper_area(self.near_paper(rgb, sheet, paper))
        balanced = self.colours.balance(rgb, paper)
        inner = self.inner(sheet)
        dark = self.towards_black(self.sharpen(self.flatten(balanced)), inner)
        classes = self.pixel_classes(balanced, sheet, inner, dark)
        return WorkCopy(
            rgb,
            scale,
            sheet,
            inner,
            paper,
            paper_area,
            balanced,
            dark,
            classes,
        )

    def work_copy(self, rgb: np.ndarray) -> tuple[np.ndarray, float]:
        """Return the scan scaled down to ``work_size``, and the scale.

        Narrow strips are not enlarged.
        """
        height, width = rgb.shape[:2]
        scale = min(1.0, self.config.work_size / min(height, width))
        size = (round(width * scale), round(height * scale))
        image = Image.fromarray(rgb).resize(size, Image.Resampling.BOX)
        return np.asarray(image), scale

    def sheet(self, rgb: np.ndarray) -> np.ndarray:
        """Return the sheet: everything but the black background."""
        black = rgb.max(axis=2) < self.config.black
        black = ndimage.binary_opening(
            black, iterations=self.config.background_opening
        )
        labels, count = ndimage.label(~black)
        if count == 0:
            raise ValueError("the scan is black")
        return ndimage.binary_fill_holes(largest_component(labels))

    def inner(self, sheet: np.ndarray) -> np.ndarray:
        """Return the sheet without its edge (shadows, tears)."""
        return ndimage.binary_erosion(
            sheet, iterations=pixels(self.config.edge, sheet.shape)
        )

    def paper_colour(self, rgb: np.ndarray, sheet: np.ndarray) -> np.ndarray:
        """Return the most frequent colour of the old paper (RGB, 0-255).

        Among pixels that can be paper: yellowed paper and its stains are
        no greener than red and no bluer than green (a green field may
        cover more of the sheet than the paper does), and paper is the
        brightest of them (the ``brighter`` share: not grey-brown woods,
        which may cover more of a sheet than its paper).
        """
        channels = rgb.astype(np.int32)
        red, green, blue = (channels[..., channel] for channel in range(3))
        paper_like = sheet & (blue <= green) & (green <= red + 2)
        if paper_like.any():
            lightness = channels.sum(axis=2)
            share = 100 * (1 - self.config.brighter)
            darkest = np.percentile(lightness[paper_like], share)
            brightest = paper_like & (lightness > darkest)
            if brightest.any():  # else the paper itself is the brightest
                paper_like = brightest
        try:
            return self.most_frequent_colour(rgb, paper_like)
        except ValueError:  # nothing paper-like: the whole sheet
            return self.most_frequent_colour(rgb, sheet)

    def most_frequent_colour(
        self, rgb: np.ndarray, sheet: np.ndarray
    ) -> np.ndarray:
        """Return the most frequent colour of a sheet's old paper (RGB).

        Nearly black pixels and neutral white ones (archive cards, the
        scanner) are left out.
        """
        colours = rgb[sheet].astype(np.int32)
        low, high = colours.min(axis=1), colours.max(axis=1)
        white = (low > self.config.white_fill) & (
            high - low < self.config.white_spread
        )
        usable = colours[(high > self.config.nearly_black) & ~white]
        if usable.size == 0:
            raise ValueError("no old paper on this scan (an archive card?)")
        levels = self.config.histogram_levels
        steps = usable * levels // 256
        keys = (steps[:, 0] * levels + steps[:, 1]) * levels + steps[:, 2]
        return usable[keys == np.bincount(keys).argmax()].mean(axis=0)

    def near_paper(
        self, rgb: np.ndarray, sheet: np.ndarray, paper: np.ndarray
    ) -> np.ndarray:
        """Return the pixels of the sheet close to the paper colour."""
        distance = np.abs(rgb.astype(np.int32) - paper).max(axis=2)
        return sheet & (distance < self.config.near_paper)

    def paper_area(self, near: np.ndarray) -> np.ndarray:
        """Return the sheet of paper from the pixels of paper colour."""
        height, width = near.shape
        shrink = self.config.paper_shrink
        small = near[::shrink, ::shrink]
        closed = ndimage.binary_closing(
            small, iterations=self.config.paper_close_gaps
        )
        opened = ndimage.binary_opening(closed, iterations=2)
        labels, _ = ndimage.label(opened)
        filled = ndimage.binary_fill_holes(largest_component(labels))
        image = Image.fromarray(filled.astype(np.uint8) * 255)
        resized = image.resize((width, height), Image.Resampling.NEAREST)
        return np.asarray(resized) > 0

    def paper_background(self, balanced: np.ndarray) -> np.ndarray:
        """Return the paper's colour everywhere, without thin ink."""
        height, width = balanced.shape[:2]
        scale = self.config.background_scale
        size = self.config.background_filter
        small = balanced[::scale, ::scale]
        brightest = ndimage.maximum_filter(small, size, axes=(0, 1))
        background = ndimage.uniform_filter(brightest, size, axes=(0, 1))
        image = Image.fromarray((background * 255).astype(np.uint8))
        resized = image.resize((width, height), Image.Resampling.BILINEAR)
        return np.maximum(np.asarray(resized, dtype=np.float32) / 255, 0.05)

    def flatten(self, balanced: np.ndarray) -> np.ndarray:
        """Divide by the paper's colour so that paper is evenly white."""
        return np.clip(balanced / self.paper_background(balanced), 0, 1)

    def sharpen(self, image: np.ndarray) -> np.ndarray:
        """Sharpen with an unsharp mask."""
        sharp = unsharp_mask(
            image,
            radius=self.config.sharpen_radius,
            amount=self.config.sharpen_amount,
            channel_axis=2,
        )
        return np.clip(sharp, 0, 1)

    def towards_black(
        self, sharp: np.ndarray, inner: np.ndarray
    ) -> np.ndarray:
        """Return pixels darker than the paper with no hue of their own."""
        darkening = 1 - sharp.mean(axis=2)
        hue_change = sharp.max(axis=2) - sharp.min(axis=2)
        return (
            (darkening > self.config.dark)
            & (hue_change < self.max_hue_change)
            & inner
        )

    def pixel_classes(
        self,
        balanced: np.ndarray,
        sheet: np.ndarray,
        inner: np.ndarray,
        dark: np.ndarray,
    ) -> PixelClasses:
        """Return masks of map colour, ink and white paper on the sheet."""
        colour = self.colours.map_colour(balanced) & inner & ~dark
        white = self.colours.white(balanced) & sheet
        return PixelClasses(colour, dark, white)
