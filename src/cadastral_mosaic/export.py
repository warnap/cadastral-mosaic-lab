"""Export the finished map as one RGBA image at the scans' resolution.

Each fragment is straightened again from its scan at the export's size
(cut and turned as laid, bent as mended), its paper levelled if asked
(``paper``), the frame line left along its edges replaced by the paper
next to it, sharpened strongly and pasted; gaps between fragments are
painted over from both sides, and the map is cut exactly on the village
boundary's red line. Several levellings come from one pass: the same
pixels of the same fragments, the same cut (found on the original
colours), one image each.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.filters import unsharp_mask

from cadastral_mosaic.colour import ColourClassifier
from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.content import Laid, Placed, VillageArea
from cadastral_mosaic.fragment import Key, MapFragment
from cadastral_mosaic.geometry import Side
from cadastral_mosaic.paper import Levelling, PaperLeveller, PaperModel
from cadastral_mosaic.warping import bend_image, coons_grid, sample_image

Bends = list[tuple[Side, float, float]]


@dataclass(frozen=True)
class FragmentSource:
    """Where a fragment comes from: its scan file and frame (scan px)."""

    path: Path
    frame: np.ndarray
    edges: dict[Side, np.ndarray] | None


@dataclass(frozen=True)
class Gap:
    """Where a fragment's pixels end and the next one's begin, per line.

    ``first`` and ``last`` are rows of the (turned) canvas view; the gap
    covers ``columns`` of it.
    """

    first: int
    last: int
    columns: np.ndarray


@dataclass(frozen=True)
class Edge:
    """A fragment's edge on the canvas: a row (``across`` 0) or column.

    It spans ``span`` (columns or rows); the fragment lies before it
    (``inwards``: after it).
    """

    position: int
    span: tuple[int, int]
    across: int
    inwards: bool


@dataclass
class MapCanvas:
    """The map being assembled: an RGBA image per levelling, one owner."""

    images: dict[Levelling, np.ndarray]
    owner: np.ndarray  # index + 1 of the fragment each pixel comes from
    depth: np.ndarray  # px from the edge of that fragment

    @classmethod
    def empty(
        cls, height: int, width: int, levellings: list[Levelling]
    ) -> "MapCanvas":
        """Return a transparent canvas with an image per levelling."""
        return cls(
            {
                levelling: np.zeros((height, width, 4), dtype=np.uint8)
                for levelling in levellings
            },
            np.zeros((height, width), dtype=np.uint16),
            np.zeros((height, width), dtype=np.uint8),
        )

    def paste(
        self,
        images: dict[Levelling, np.ndarray],
        at: tuple[int, int],
        index: int,
    ) -> None:
        """Paste a fragment's RGB images at (column, row), clipped.

        Where fragments overlap, the pixel further from its own
        fragment's edge (``depth``) wins, so the seam falls midway; the
        same pixels win in every image.
        """
        shape = next(iter(images.values())).shape[:2]
        overlap = self._overlap(shape, at)
        if overlap is None:
            return
        area, own = overlap
        rows = np.arange(area[0].start, area[0].stop) - at[1]
        columns = np.arange(area[1].start, area[1].stop) - at[0]
        from_edge = np.minimum(
            np.minimum(rows, shape[0] - 1 - rows)[:, None],
            np.minimum(columns, shape[1] - 1 - columns)[None, :],
        )
        mine = np.minimum(from_edge, 255).astype(np.uint8)
        wins = mine >= self.depth[area]
        for levelling, image in images.items():
            target = self.images[levelling][area]
            target[..., :3][wins] = image[own][wins]
            target[..., 3][wins] = 255
        self.owner[area][wins] = index
        self.depth[area][wins] = mine[wins]

    def _overlap(
        self, shape: tuple[int, ...], at: tuple[int, int]
    ) -> tuple[tuple[slice, slice], tuple[slice, slice]] | None:
        """Return where an image at (column, row) overlaps the canvas.

        The canvas's rows and columns, and the image's own; None when it
        lies off the canvas.
        """
        at_column, at_row = at
        height, width = self.owner.shape
        left, top = max(0, at_column), max(0, at_row)
        right = min(width, at_column + shape[1])
        bottom = min(height, at_row + shape[0])
        if right <= left or bottom <= top:
            return None
        return (
            (slice(top, bottom), slice(left, right)),
            (
                slice(top - at_row, bottom - at_row),
                slice(left - at_column, right - at_column),
            ),
        )

    def bridge(self, index: int, edge: Edge, half: int, reach: int) -> None:
        """Paint over the gap where a fragment meets the next one beyond.

        Within ``reach`` px of the fragment's ``edge``, the gap
        runs from where the fragment's own pixels end (deeper pixels of a
        neighbour win an overlap) to where the next one's begin. It is
        painted, per line across it, linearly from the mean colour of
        ``half`` px on one side to that on the other; fragments that meet
        are left as they are.
        """
        owners = self._view(self.owner, edge)
        position = edge.position
        if edge.inwards:
            position = owners.shape[0] - position
        found = self._gaps(
            owners, index, position, edge.span, half=half, reach=reach
        )
        for gap in found:
            for image in self.images.values():
                self._paint(self._view(image, edge), gap, half)

    @staticmethod
    def _view(array: np.ndarray, edge: Edge) -> np.ndarray:
        """Return a view where the edge is a row, looking outwards."""
        view = array if edge.across == 0 else array.swapaxes(0, 1)
        return view[::-1] if edge.inwards else view

    @staticmethod
    def _gaps(
        owners: np.ndarray,
        index: int,
        position: int,
        span: tuple[int, int],
        *,
        half: int,
        reach: int,
    ) -> list[Gap]:
        """Return the gaps beyond a fragment's edge, alike lines together."""
        start, stop = max(0, span[0]), min(owners.shape[1], span[1])
        low, high = position - reach, position + reach
        if low - 2 * half < 0 or high + 2 * half > owners.shape[0]:
            return []
        if stop <= start:
            return []
        nearby = owners[low:high, start:stop]
        mine = nearby == index
        others = (nearby != index) & (nearby > 0)
        # Where the fragment's pixels end, then where another's begin.
        ends = np.where(
            mine.any(axis=0), reach * 2 - mine[::-1].argmax(axis=0), 0
        )
        after_end = others & (np.arange(high - low)[:, None] >= ends[None, :])
        found = mine.any(axis=0) & after_end.any(axis=0)
        begins = after_end.argmax(axis=0)
        gaps = []
        for end, begin in set(zip(ends[found], begins[found], strict=True)):
            if begin <= end:
                continue
            alike = found & (ends == end) & (begins == begin)
            columns = start + np.flatnonzero(alike)
            gaps.append(Gap(low + end, low + begin, columns))
        return gaps

    @staticmethod
    def _paint(view: np.ndarray, gap: Gap, half: int) -> None:
        """Paint a gap from the colour on one side to that on the other."""
        first, last, columns = gap.first, gap.last, gap.columns
        before = view[first - half : first, columns, :3].astype(np.float32)
        after = view[last : last + half, columns, :3].astype(np.float32)
        share = (np.arange(first, last) - (first - 1)) / (last - first + 1)
        share = share[:, None, None]
        band = (
            before.mean(axis=0)[None] * (1 - share)
            + after.mean(axis=0)[None] * share
        )
        view[first:last, columns, :3] = np.round(band).astype(np.uint8)
        view[first:last, columns, 3] = 255


class MapExporter:
    """Assemble the map from the scans and save it."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep the export parameters."""
        self.config = config
        self.settings = config.export
        self.colours = ColourClassifier(config)
        self.leveller = PaperLeveller(config)

    def export(
        self,
        placed: Placed,
        laid: Laid,
        mask: np.ndarray,
        sources: dict[int, FragmentSource],
        factor: float,
        *,
        paths: dict[Levelling, Path],
        area: VillageArea | None = None,
        bends: dict[Key, Bends] | None = None,
    ) -> tuple[int, int]:
        """Save the map, ``factor`` times the mosaic's size, very sharp.

        One image per levelling of the paper (``paths``), pixel for pixel
        alike but for the colours. Outside the map (``mask``) it is
        transparent; given the village's ``area``, the cut runs exactly on
        the red boundary line, found on the original colours; ``bends``
        mend the seams as in the mosaic. Return the width and height.
        """
        height, width = (round(value * factor) for value in mask.shape)
        levellings = [Levelling.NONE] + [
            levelling for levelling in paths if levelling is not Levelling.NONE
        ]
        canvas = MapCanvas.empty(height, width, levellings)
        origin = (
            min(left for left, _ in placed.values()),
            min(top for _, top in placed.values()),
        )
        half = self._frame_line(factor)
        for index, (key, place) in enumerate(placed.items(), start=1):
            images = self._fragment_images(
                laid[key],
                sources[key[0]],
                factor,
                half,
                levellings=levellings,
                bends=(bends or {}).get(key, []),
            )
            at = self._on_canvas(place, origin, factor)
            canvas.paste(images, at, index)
        self._bridge_gaps(
            canvas, placed, laid, origin, factor=factor, half=half
        )
        alpha = self._alpha(
            canvas, placed, laid, mask=mask, area=area, factor=factor
        )
        self._save(canvas, alpha, paths)
        return width, height

    def _frame_line(self, factor: float) -> int:
        """Return how many px of the frame line a fragment's edge keeps."""
        sheet_width = self.config.fragment.sheet_width
        return max(2, round(self.settings.seam_band * sheet_width * factor))

    @staticmethod
    def _on_canvas(
        place: tuple[int, int], origin: tuple[int, int], factor: float
    ) -> tuple[int, int]:
        """Return where a point of the mosaic lies on the canvas."""
        return (
            round((place[0] - origin[0]) * factor),
            round((place[1] - origin[1]) * factor),
        )

    def _fragment_images(
        self,
        fragment: MapFragment,
        source: FragmentSource,
        factor: float,
        half: int,
        *,
        levellings: list[Levelling],
        bends: Bends,
    ) -> dict[Levelling, np.ndarray]:
        """Return a fragment's RGB bytes for each levelling, as laid.

        Straightened again from its scan, its paper divided by the scan's
        paper model sampled at the same points as the colours, finished
        (``_finished``) and bent as mended.
        """
        colour, grid, model = self._straightened(
            fragment, source, factor, levellings
        )
        fade = self.config.mending.fade * self.config.fragment.sheet_width
        images = {}
        for levelling in levellings:
            levelled = colour
            if model is not None and levelling is not Levelling.NONE:
                paper = model.at(grid, levelling)
                levelled = self.leveller.level(colour, paper, model.colour)
            finished = self._finished(levelled, fragment, factor, half)
            bent = bend_image(finished, bends, fade, factor)
            images[levelling] = np.clip(bent * 255 + 0.5, 0, 255).astype(
                np.uint8
            )
        return images

    def _straightened(
        self,
        fragment: MapFragment,
        source: FragmentSource,
        factor: float,
        levellings: list[Levelling],
    ) -> tuple[np.ndarray, np.ndarray, PaperModel | None]:
        """Return a fragment's whole sheet straightened from its scan.

        At ``factor`` times the mosaic's size, uncut and unturned; with
        the sampling grid and, when a levelling asks, the paper model.
        """
        width, height = fragment.size
        if fragment.turns % 2:
            width, height = height, width  # its size as scanned
        cut = fragment.cut
        width += cut.get(Side.LEFT, 0) + cut.get(Side.RIGHT, 0)
        height += cut.get(Side.TOP, 0) + cut.get(Side.BOTTOM, 0)
        with Image.open(source.path) as opened:
            scan = np.asarray(opened.convert("RGB"))
        grid = coons_grid(
            source.frame,
            source.edges,
            round(width * factor),
            round(height * factor),
        )
        levelled = any(level is not Levelling.NONE for level in levellings)
        model = self.leveller.model(scan, source.frame) if levelled else None
        return sample_image(scan, grid), grid, model

    def _finished(
        self,
        colour: np.ndarray,
        fragment: MapFragment,
        factor: float,
        half: int,
    ) -> np.ndarray:
        """Return straightened colours cut, edged, sharpened and turned.

        What is left of the frame line along each edge repeats the paper
        next to it before sharpening: no dark line, and no bright halo
        beside it, along a seam.
        """
        cut = fragment.cut
        height, width = colour.shape[:2]
        top = round(cut.get(Side.TOP, 0) * factor)
        left = round(cut.get(Side.LEFT, 0) * factor)
        bottom = height - round(cut.get(Side.BOTTOM, 0) * factor)
        right = width - round(cut.get(Side.RIGHT, 0) * factor)
        colour = self._without_frame_line(
            colour[top:bottom, left:right].copy(), half
        )
        colour = unsharp_mask(
            colour,
            radius=self.settings.sharpen_radius,
            amount=self.settings.sharpen_amount,
            channel_axis=2,
        )
        return np.rot90(colour, -fragment.turns)

    @staticmethod
    def _without_frame_line(colour: np.ndarray, half: int) -> np.ndarray:
        """Return colours whose outer px repeat the paper inside them.

        Sampling from the frame's corners leaves ``half`` px of the line
        at the top and left, one fewer at the bottom and right.
        """
        end = max(1, half - 1)
        colour[:half] = colour[half]
        colour[-end:] = colour[-end - 1]
        colour[:, :half] = colour[:, half : half + 1]
        colour[:, -end:] = colour[:, -end - 1 : -end]
        return colour

    def _bridge_gaps(
        self,
        canvas: MapCanvas,
        placed: Placed,
        laid: Laid,
        origin: tuple[int, int],
        *,
        factor: float,
        half: int,
    ) -> None:
        """Paint over the gaps beyond each edge of every fragment."""
        reach = round(2 * self.config.content.seam_gap * factor) + half
        for index, (key, place) in enumerate(placed.items(), start=1):
            first_column, first_row = self._on_canvas(place, origin, factor)
            fragment_width, fragment_height = laid[key].size
            last_column = first_column + round(fragment_width * factor)
            last_row = first_row + round(fragment_height * factor)
            columns, rows = (first_column, last_column), (first_row, last_row)
            for edge in (
                Edge(last_row, columns, 0, inwards=False),
                Edge(first_row, columns, 0, inwards=True),
                Edge(last_column, rows, 1, inwards=False),
                Edge(first_column, rows, 1, inwards=True),
            ):
                canvas.bridge(index, edge, half, reach)

    def _alpha(
        self,
        canvas: MapCanvas,
        placed: Placed,
        laid: Laid,
        *,
        mask: np.ndarray,
        area: VillageArea | None,
        factor: float,
    ) -> np.ndarray:
        """Return the map's opacity: the mask, or the cut on the red line."""
        height, width = canvas.owner.shape
        if area is None:
            image = Image.fromarray(mask.astype(np.uint8) * 255)
            resized = image.resize((width, height), Image.Resampling.BILINEAR)
            return np.asarray(resized)
        papers = np.ones((len(placed) + 1, 3), dtype=np.float32)
        for index, key in enumerate(placed, start=1):
            papers[index] = np.median(laid[key].colour.reshape(-1, 3), axis=0)
        original = canvas.images[Levelling.NONE]
        inside = self._cut_on_red(original, canvas.owner, papers, area, factor)
        return inside * 255

    def _save(
        self,
        canvas: MapCanvas,
        alpha: np.ndarray,
        paths: dict[Levelling, Path],
    ) -> None:
        """Save each levelling's image, cut by the same opacity."""
        for levelling, path in paths.items():
            image = canvas.images[levelling]
            image[..., 3] = np.minimum(image[..., 3], alpha.astype(np.uint8))
            Image.fromarray(image, "RGBA").save(
                path, compress_level=self.settings.png_compression
            )

    def _cut_on_red(
        self,
        canvas: np.ndarray,
        owner: np.ndarray,
        papers: np.ndarray,
        area: VillageArea,
        factor: float,
    ) -> np.ndarray:
        """Return the map's area at full size, cut exactly on the red line.

        The inside is enlarged to the canvas, then grown pixel by pixel
        into the boundary band up to the red line's first pixels (white-
        balanced on each fragment's paper): the red line and all beyond
        it are cut away, sharply.
        """
        height, width = canvas.shape[:2]

        def enlarged(mask: np.ndarray) -> np.ndarray:
            image = Image.fromarray(mask.astype(np.uint8) * 255)
            resized = image.resize((width, height), Image.Resampling.NEAREST)
            return np.asarray(resized) > 0

        inside = enlarged(area.inside)
        band = enlarged(ndimage.binary_dilation(area.erase, iterations=2))
        red = self._red_in(canvas, owner, papers, band)
        open_band = band & ~red
        for _ in range(round(4 * factor) + 2):  # the band's inner part
            grown = ndimage.binary_dilation(inside) & open_band
            if not (grown & ~inside).any():
                break
            inside |= grown
        return inside

    def _red_in(
        self,
        canvas: np.ndarray,
        owner: np.ndarray,
        papers: np.ndarray,
        band: np.ndarray,
    ) -> np.ndarray:
        """Return the red line's pixels within a band, in slices of rows.

        Each pixel is white-balanced on the paper of its fragment.
        """
        red = np.zeros(band.shape, dtype=bool)
        rows = 512
        for top in range(0, band.shape[0], rows):
            part = slice(top, top + rows)
            where = band[part]
            if not where.any():
                continue
            colours = canvas[part][..., :3][where].astype(np.float32) / 255
            paper = papers[owner[part][where]]
            balanced = self.colours.balance(colours, paper)
            chunk = red[part]
            chunk[where] = self.colours.red(balanced)
        return red
