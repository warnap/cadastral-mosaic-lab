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
from cadastral_mosaic.paper import Levelling, PaperLeveller
from cadastral_mosaic.warping import bend_image, coons_grid, sample_image


@dataclass(frozen=True)
class FragmentSource:
    """Where a fragment comes from: its scan file and frame (scan px)."""

    path: Path
    frame: np.ndarray
    edges: dict[Side, np.ndarray] | None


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
        paths: dict[Levelling, Path],
        area: VillageArea | None = None,
        bends: dict[Key, list[tuple[Side, float, float]]] | None = None,
    ) -> tuple[int, int]:
        """Save the map, ``factor`` times the mosaic's size, very sharp.

        One image per levelling of the paper (``paths``), pixel for pixel
        alike but for the colours. Outside the map (``mask``) it is
        transparent; given the village's ``area``, the cut runs exactly on
        the red boundary line, found on the original colours; ``bends``
        mend the seams as in the mosaic. Return the width and height.
        """
        fragment_config = self.config.fragment
        left_edge = min(left for left, _ in placed.values())
        top_edge = min(top for _, top in placed.values())
        height, width = (round(value * factor) for value in mask.shape)
        levellings = [Levelling.NONE] + [
            levelling for levelling in paths if levelling is not Levelling.NONE
        ]
        canvases = {
            levelling: np.zeros((height, width, 4), dtype=np.uint8)
            for levelling in levellings
        }
        owner = np.zeros((height, width), dtype=np.uint16)  # index + 1
        depth = np.zeros((height, width), dtype=np.uint8)  # px from edge
        fade = self.config.mending.fade * fragment_config.sheet_width
        half = max(
            2,
            round(
                self.settings.seam_band * fragment_config.sheet_width * factor
            ),
        )
        for index, (key, (left, top)) in enumerate(placed.items(), start=1):
            fragment = laid[key]
            pixels = self._fragment_pixels(
                fragment, sources[key[0]], factor, half, levellings
            )
            rgbs = []
            for levelling in levellings:
                colour = bend_image(
                    pixels.pop(levelling),
                    (bends or {}).get(key, []),
                    fade,
                    factor,
                )
                rgbs.append(
                    np.clip(colour * 255 + 0.5, 0, 255).astype(np.uint8)
                )
                del colour
            at_column = round((left - left_edge) * factor)
            at_row = round((top - top_edge) * factor)
            self._paste(
                list(canvases.values()),
                owner,
                depth,
                rgbs,
                at_column,
                at_row,
                index,
            )
            del rgbs
        reach = round(2 * self.config.content.seam_gap * factor) + half
        for index, (key, (left, top)) in enumerate(placed.items(), start=1):
            fragment_width, fragment_height = laid[key].size
            first_column = round((left - left_edge) * factor)
            first_row = round((top - top_edge) * factor)
            last_column = first_column + round(fragment_width * factor)
            last_row = first_row + round(fragment_height * factor)
            for edge, start, stop, across, inwards in (
                (last_row, first_column, last_column, 0, False),
                (first_row, first_column, last_column, 0, True),
                (last_column, first_row, last_row, 1, False),
                (first_column, first_row, last_row, 1, True),
            ):
                for canvas in canvases.values():
                    self._bridge_seam(
                        canvas,
                        owner,
                        index,
                        edge,
                        (start, stop),
                        half,
                        reach,
                        across,
                        inwards,
                    )
        if area is None:
            alpha = np.asarray(
                Image.fromarray(mask.astype(np.uint8) * 255).resize(
                    (width, height), Image.Resampling.BILINEAR
                )
            )
        else:
            papers = np.ones((len(placed) + 1, 3), dtype=np.float32)
            for index, key in enumerate(placed, start=1):
                colour = laid[key].colour.reshape(-1, 3)
                papers[index] = np.median(colour, axis=0)
            original = canvases[Levelling.NONE]
            alpha = (
                self._cut_on_red(original, owner, papers, area, factor) * 255
            )
        for levelling, path in paths.items():
            canvas = canvases[levelling]
            canvas[..., 3] = np.minimum(canvas[..., 3], alpha.astype(np.uint8))
            Image.fromarray(canvas, "RGBA").save(path)
        return width, height

    def _fragment_pixels(
        self,
        fragment: MapFragment,
        source: FragmentSource,
        factor: float,
        half: int,
        levellings: list[Levelling],
    ) -> dict[Levelling, np.ndarray]:
        """Return a fragment straightened again from its scan, sharpened.

        One image per levelling of its paper, divided by the paper model
        of the scan sampled at the same points as the colours.

        Cut and turned as laid, at ``factor`` times the mosaic's size. What
        is left of the frame line along each edge repeats the paper next to
        it before sharpening: no dark line, and no bright halo beside it,
        along a seam. Sampling from the frame's corners leaves ``half`` px
        of the line at the top and left, one fewer at the bottom and right.
        """
        width, height = fragment.size
        if fragment.turns % 2:
            width, height = height, width  # its size as scanned
        cut = fragment.cut
        whole_width = width + cut.get(Side.LEFT, 0) + cut.get(Side.RIGHT, 0)
        whole_height = height + cut.get(Side.TOP, 0) + cut.get(Side.BOTTOM, 0)
        target_width = round(whole_width * factor)
        target_height = round(whole_height * factor)
        with Image.open(source.path) as opened:
            scan = np.asarray(opened.convert("RGB"))
        grid = coons_grid(
            source.frame, source.edges, target_width, target_height
        )
        colour = sample_image(scan, grid)
        model = (
            self.leveller.model(scan, source.frame)
            if any(levelling is not Levelling.NONE for levelling in levellings)
            else None
        )
        del scan
        images = {}
        for levelling in levellings:
            if levelling is Levelling.NONE or model is None:
                images[levelling] = self._finished(
                    colour, fragment, factor, half
                )
            else:
                levelled = self.leveller.level(
                    colour, model.at(grid, levelling), model.colour
                )
                images[levelling] = self._finished(
                    levelled, fragment, factor, half
                )
        return images

    def _finished(
        self,
        colour: np.ndarray,
        fragment: MapFragment,
        factor: float,
        half: int,
    ) -> np.ndarray:
        """Return straightened colours cut, edged, sharpened and turned."""
        cut = fragment.cut
        target_height, target_width = colour.shape[:2]
        top = round(cut.get(Side.TOP, 0) * factor)
        left = round(cut.get(Side.LEFT, 0) * factor)
        bottom = target_height - round(cut.get(Side.BOTTOM, 0) * factor)
        right = target_width - round(cut.get(Side.RIGHT, 0) * factor)
        colour = colour[top:bottom, left:right].copy()
        end = max(1, half - 1)
        colour[:half] = colour[half]
        colour[-end:] = colour[-end - 1]
        colour[:, :half] = colour[:, half : half + 1]
        colour[:, -end:] = colour[:, -end - 1 : -end]
        colour = unsharp_mask(
            colour,
            radius=self.settings.sharpen_radius,
            amount=self.settings.sharpen_amount,
            channel_axis=2,
        )
        return np.rot90(colour, -fragment.turns)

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
        red = np.zeros((height, width), dtype=bool)
        rows = 512
        for top in range(0, height, rows):
            part = slice(top, top + rows)
            where = band[part]
            if not where.any():
                continue
            colours = canvas[part][..., :3][where].astype(np.float32) / 255
            paper = papers[owner[part][where]]
            balanced = self.colours.balance(colours, paper)
            chunk = red[part]
            chunk[where] = self.colours.red(balanced)
        open_band = band & ~red
        for _ in range(round(4 * factor) + 2):  # the band's inner part
            grown = ndimage.binary_dilation(inside) & open_band
            if not (grown & ~inside).any():
                break
            inside |= grown
        return inside

    @staticmethod
    def _bridge_seam(
        canvas: np.ndarray,
        owner: np.ndarray,
        index: int,
        edge: int,
        span: tuple[int, int],
        half: int,
        reach: int,
        across: int,
        inwards: bool,
    ) -> None:
        """Paint over the seam where a fragment meets the next one beyond.

        ``edge`` is the fragment's edge, a row (``across`` 0) or column of
        the canvas over ``span``; the fragment lies before it
        (``inwards``: after it). Within ``reach`` px of the edge, the seam
        runs from where the fragment's own pixels end (deeper pixels of a
        neighbour win an overlap) to where the next one's begin (a gap
        between them). The gap is painted, per line across it, linearly
        from the mean colour of ``half`` px on one side to that on the
        other; fragments that meet are left as they are.
        """
        view = canvas if across == 0 else canvas.swapaxes(0, 1)
        owners = owner if across == 0 else owner.swapaxes(0, 1)
        if inwards:  # look outwards from the fragment in increasing index
            view, owners = view[::-1], owners[::-1]
            edge = view.shape[0] - edge
        start, stop = max(0, span[0]), min(view.shape[1], span[1])
        low, high = edge - reach, edge + reach
        if (
            low - 2 * half < 0
            or high + 2 * half > view.shape[0]
            or stop <= start
        ):
            return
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
        for end, begin in set(zip(ends[found], begins[found], strict=True)):
            columns = start + np.flatnonzero(
                found & (ends == end) & (begins == begin)
            )
            first, last = low + end, low + begin
            if last <= first:
                continue
            before = view[first - half : first, columns, :3].astype(np.float32)
            after = view[last : last + half, columns, :3].astype(np.float32)
            share = (np.arange(first, last) - (first - 1)) / (last - first + 1)
            band = (
                before.mean(axis=0)[None] * (1 - share[:, None, None])
                + after.mean(axis=0)[None] * share[:, None, None]
            )
            view[first:last, columns, :3] = np.round(band).astype(np.uint8)
            view[first:last, columns, 3] = 255

    @staticmethod
    def _paste(
        canvases: list[np.ndarray],
        owner: np.ndarray,
        depth: np.ndarray,
        rgbs: list[np.ndarray],
        at_column: int,
        at_row: int,
        index: int,
    ) -> None:
        """Paste a fragment's RGB pixels into the canvases (clipped).

        One image of the fragment per canvas, all of one size. Where
        fragments overlap, the pixel further from its own fragment's edge
        (``depth``) wins, so the seam falls midway; ``owner`` records
        whose.
        """
        height, width = owner.shape
        rgb = rgbs[0]
        left, top = max(0, at_column), max(0, at_row)
        right = min(width, at_column + rgb.shape[1])
        bottom = min(height, at_row + rgb.shape[0])
        if right <= left or bottom <= top:
            return
        rows = np.arange(top, bottom) - at_row
        columns = np.arange(left, right) - at_column
        pixel_height, pixel_width = rgb.shape[:2]
        from_edge = np.minimum(
            np.minimum(rows, pixel_height - 1 - rows)[:, None],
            np.minimum(columns, pixel_width - 1 - columns)[None, :],
        )
        mine = np.minimum(from_edge, 255).astype(np.uint8)
        wins = mine >= depth[top:bottom, left:right]
        for canvas, image in zip(canvases, rgbs, strict=True):
            part = image[
                top - at_row : bottom - at_row,
                left - at_column : right - at_column,
            ]
            area = canvas[top:bottom, left:right]
            area[..., :3][wins] = part[wins]
            area[..., 3][wins] = 255
        owner[top:bottom, left:right][wins] = index
        depth[top:bottom, left:right][wins] = mine[wins]
