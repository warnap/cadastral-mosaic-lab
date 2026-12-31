"""Level the paper of the scans for the export, and measure it on seams.

Old paper is not evenly coloured: one sheet yellowed more than the next,
and within a sheet the colour drifts (light, damp, wear), so seams show
as steps of brightness and hue. A model of each scan's paper colour is
fitted on its working copy, on the pixels of paper only: the sheet
without its edge (no scanner background, no colour chart), close to the
paper around them (no ink, no strong stain, while the paper itself may
drift), and against the scan's one paper colour neither map colour nor
a dark neutral wash (a large pale field is no paper, though it fills
its surroundings). Smoothed per channel,
``P = G(RGB * M) / G(M)``; where little paper lies near, it turns into
the scan's one paper colour. Levelling divides the colours by the paper
(scaled to ``paper_white``) once, before sharpening: ``GLOBAL`` by the
one paper colour (a white balance), ``LOCAL`` by the model, kept near
that white balance. Ink, map colour and red lines keep their relation
to the paper around them; the geometry is not touched.

On each seam, the paper on both sides (the same pixels in every variant,
chosen on the original colours) is compared in windows along it: the
difference of lightness (L*) and the colour difference (ΔE, CIE 1976).
"""

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.color import rgb2lab

from cadastral_mosaic.colour import ColourClassifier
from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.geometry import polygon_mask
from cadastral_mosaic.matching import SeamDirection
from cadastral_mosaic.scan import ScanPreparer
from cadastral_mosaic.warping import sample_image

if TYPE_CHECKING:  # the pipeline exports with levelling: no cycle
    from cadastral_mosaic.pipeline import SeamPlace


class Levelling(Enum):
    """How the colours of a scan are levelled for the export."""

    NONE = auto()  # the scan's own colours
    GLOBAL = auto()  # one paper colour per scan: a white balance
    LOCAL = auto()  # the paper colour around each pixel


@dataclass(frozen=True)
class PaperModel:
    """The paper colour of one scan (RGB, 0-1)."""

    colour: np.ndarray  # the scan's paper colour
    local: np.ndarray  # the paper colour around each point (smaller copy)
    mask: np.ndarray  # the paper the model rests on (working copy)
    scale: float  # px of ``local`` per scan px

    def at(self, grid: np.ndarray, levelling: Levelling) -> np.ndarray:
        """Return the paper colour at grid points of the scan (rows, cols).

        ``grid`` is a coons grid (scan px); the result has its shape with
        the channels last.
        """
        shape = (*grid.shape[1:], 3)
        if levelling is Levelling.GLOBAL:
            return np.broadcast_to(self.colour, shape).astype(np.float32)
        height, width = self.local.shape[:2]
        # A pixel of the model covers 1 / scale scan px from its corner.
        rows = np.clip(grid[0] * self.scale - 0.5, 0, height - 1)
        columns = np.clip(grid[1] * self.scale - 0.5, 0, width - 1)
        return sample_image(self.local, np.stack([rows, columns]))


@dataclass(frozen=True)
class SeamColour:
    """How the paper differs across a seam, over windows along it."""

    lightness: tuple[float, float] | None  # |ΔL*|: median, 95th percentile
    difference: tuple[float, float] | None  # ΔE: median, 95th percentile
    missing: float  # share of windows without enough paper on a side


class PaperLeveller:
    """Fits the paper model of a scan and levels colours by it."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Use the ``paper`` section and the colour of white paper."""
        self.settings = config.paper
        self.paper_white = config.colour.paper_white
        self.preparer = ScanPreparer(config)
        self.colours = ColourClassifier(config)

    def model(
        self, scan: np.ndarray, frame: np.ndarray | None = None
    ) -> PaperModel:
        """Return the paper model of a scan (RGB bytes).

        Given the map's ``frame`` (corners, scan px), only the paper inside
        it counts: the margin beyond is cleaner and lighter, and seams run
        on the frame.
        """
        rgb, scale = self.preparer.work_copy(scan)
        inside = self._inside(rgb, scale, frame)
        paper = self.paper_colour(rgb, inside)
        mask = self.mask(rgb, self.preparer.inner(inside), paper)
        colour = (paper / 255).astype(np.float32)
        local = self.local(rgb.astype(np.float32) / 255, mask, colour)
        return PaperModel(colour, local, mask, scale / self.settings.reduce)

    def scan_paper(
        self, scan: np.ndarray, frame: np.ndarray | None = None
    ) -> np.ndarray:
        """Return the paper colour of a scan (RGB bytes) as 0-1."""
        rgb, scale = self.preparer.work_copy(scan)
        return self.paper_colour(rgb, self._inside(rgb, scale, frame)) / 255

    def _inside(
        self, rgb: np.ndarray, scale: float, frame: np.ndarray | None
    ) -> np.ndarray:
        """Return the sheet of a working copy, within the frame if given."""
        sheet = self.preparer.sheet(rgb)
        if frame is None:
            return sheet
        corners = np.asarray(frame, dtype=float) * scale
        return sheet & polygon_mask(corners, sheet.shape)

    def paper_colour(self, rgb: np.ndarray, sheet: np.ndarray) -> np.ndarray:
        """Return the most frequent colour of the paper (RGB, 0-255).

        Among pixels that can be paper: yellowed paper and its stains are
        no greener than red and no bluer than green (a green field may
        cover more of the sheet than the paper does), and paper is the
        brightest of them (the ``brighter`` share: not grey-brown woods).
        """
        channels = rgb.astype(np.int32)
        red, green, blue = (channels[..., channel] for channel in range(3))
        paper_like = sheet & (blue <= green) & (green <= red + 2)
        if paper_like.any():
            lightness = channels.sum(axis=2)
            share = 100 * (1 - self.settings.brighter)
            darkest = np.percentile(lightness[paper_like], share)
            brightest = paper_like & (lightness > darkest)
            if brightest.any():  # else the paper itself is the brightest
                paper_like = brightest
        try:
            return self.preparer.paper_colour(rgb, paper_like)
        except ValueError:  # nothing paper-like: the whole sheet
            return self.preparer.paper_colour(rgb, sheet)

    def mask(
        self, rgb: np.ndarray, inner: np.ndarray, paper: np.ndarray
    ) -> np.ndarray:
        """Return the pixels of paper: near the paper around them.

        The paper around a pixel is the brightest nearby, wider than a
        stroke (``ScanPreparer.paper_background``); a pixel of paper lies
        within ``near`` of it in every channel (no ink, no strong stain)
        and, white-balanced on the scan's paper colour, is neither map
        colour nor a wash (neutral, darker than white paper: woods,
        waste land; paper darkened as much is not levelled either).
        """
        balanced = self.colours.balance(rgb / 255, paper / 255)
        background = self.preparer.paper_background(balanced)
        distance = np.abs(balanced - background).max(axis=2) * 255
        return (
            inner
            & (distance < self.settings.near)
            & ~self.colours.map_colour(balanced)
            & ~self.colours.wash(balanced)
        )

    def local(
        self, rgb: np.ndarray, mask: np.ndarray, colour: np.ndarray
    ) -> np.ndarray:
        """Return the paper colour around each point, smoothed.

        The mean of the paper pixels under a Gaussian ``smooth`` (share of
        the shorter side) wide, on a copy ``reduce`` times smaller (the
        model is smooth); where they cover less than ``min_cover`` of it,
        blended into the scan's paper colour.
        """
        step = self.settings.reduce
        height, width = (size // step * step for size in mask.shape)
        blocks = (height // step, step, width // step, step)
        paper = mask[:height, :width].astype(np.float32)
        weighted = rgb[:height, :width] * paper[..., None]
        cover = paper.reshape(blocks).mean(axis=(1, 3))
        totals = weighted.reshape(*blocks, 3).mean(axis=(1, 3))
        sigma = self.settings.smooth * min(cover.shape)
        cover = ndimage.gaussian_filter(cover, sigma)
        sums = np.stack(
            [
                ndimage.gaussian_filter(totals[..., channel], sigma)
                for channel in range(3)
            ],
            axis=-1,
        )
        local = sums / np.maximum(cover, 1e-6)[..., None]
        share = np.clip(cover / self.settings.min_cover, 0, 1)[..., None]
        return (share * local + (1 - share) * colour).astype(np.float32)

    def level(
        self, colour: np.ndarray, paper: np.ndarray, scan_paper: np.ndarray
    ) -> np.ndarray:
        """Return colours (0-1) divided by the paper under them.

        The paper becomes ``paper_white``. The gain of a channel stays
        within ``max_gain`` (either way) of the scan's white balance (by
        its one paper colour, ``scan_paper``), where the model may err.
        """
        gain = self.paper_white / np.maximum(paper, 1e-3)
        balance = self.paper_white / np.maximum(scan_paper, 1e-3)
        limit = self.settings.max_gain
        gain = np.clip(gain, balance / limit, balance * limit)
        return np.clip(colour * gain, 0, 1).astype(np.float32)


class SeamColourMeter:
    """Compares the paper on both sides of seams of the exported map."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Use the ``paper`` section for the band and windows."""
        self.settings = config.paper
        self.colours = ColourClassifier(config)

    def measure(
        self,
        images: dict[Levelling, Image.Image],
        place: "SeamPlace",
        papers: tuple[np.ndarray, np.ndarray],
    ) -> dict[Levelling, SeamColour]:
        """Return the paper's difference across a seam in each image.

        Windows ``seam_window`` px long run along the seam; on each side a
        band from ``seam_near`` to ``seam_far`` px off it. The paper is
        chosen on the original colours (``Levelling.NONE``), white-
        balanced on the paper colour of the scan on that side (``papers``:
        first, second; RGB 0-1): opaque, neither map colour nor a wash
        (ink, washes, fields); a window counts with ``seam_samples`` such
        pixels on both sides.
        """
        settings = self.settings
        crops = self._bands(images, place)
        # Each crop runs across the seam (rows) and along it (columns).
        original = crops[Levelling.NONE]
        near, far = settings.seam_near, settings.seam_far
        sides = (slice(0, far - near), slice(far + near, 2 * far))
        differences: dict[Levelling, list[tuple[float, float]]] = {
            levelling: [] for levelling in crops
        }
        windows = range(0, original.shape[1], settings.seam_window)
        for start in windows:
            along = slice(start, start + settings.seam_window)
            masks = [
                self._paper(original[side, along], paper)
                for side, paper in zip(sides, papers, strict=True)
            ]
            if min(mask.sum() for mask in masks) < settings.seam_samples:
                continue
            for levelling, crop in crops.items():
                pieces = [
                    crop[side, along][mask]
                    for side, mask in zip(sides, masks, strict=True)
                ]
                differences[levelling].append(self._step(pieces))
        count = len(windows)
        return {
            levelling: self._summary(found, count)
            for levelling, found in differences.items()
        }

    def _bands(
        self, images: dict[Levelling, Image.Image], place: "SeamPlace"
    ) -> dict[Levelling, np.ndarray]:
        """Return each image's band along a seam, across it in rows."""
        far = self.settings.seam_far
        down = place.where is SeamDirection.RIGHT
        middle = round(place.start[0] if down else place.start[1])
        first = round(place.start[1] if down else place.start[0])
        last = round(place.stop[1] if down else place.stop[0])
        box = (
            (middle - far, first, middle + far, last)
            if down
            else (first, middle - far, last, middle + far)
        )
        crops = {}
        for levelling, image in images.items():
            crop = np.asarray(image.crop(box).convert("RGBA"))
            crops[levelling] = crop if not down else crop.swapaxes(0, 1)
        return crops

    @staticmethod
    def _step(pieces: list[np.ndarray]) -> tuple[float, float]:
        """Return |ΔL*| and ΔE between the mean colours of two pieces."""
        means = [
            rgb2lab(piece[None, :, :3] / 255)[0].mean(axis=0)
            for piece in pieces
        ]
        step = means[0] - means[1]
        return abs(float(step[0])), float(np.linalg.norm(step))

    def _paper(self, crop: np.ndarray, paper: np.ndarray) -> np.ndarray:
        """Return the paper pixels of a crop (RGBA bytes) of one scan."""
        balanced = self.colours.balance(crop[..., :3] / 255, paper)
        return (
            (crop[..., 3] == 255)
            & ~self.colours.map_colour(balanced)
            & ~self.colours.wash(balanced)
        )

    @staticmethod
    def _summary(found: list[tuple[float, float]], count: int) -> SeamColour:
        """Return the median and 95th percentile over the windows."""
        missing = 1 - len(found) / count if count else 1.0
        if not found:
            return SeamColour(None, None, missing)
        table = np.array(found)
        lightness, difference = (
            (
                float(np.median(table[:, column])),
                float(np.percentile(table[:, column], 95)),
            )
            for column in range(2)
        )
        return SeamColour(lightness, difference, missing)
