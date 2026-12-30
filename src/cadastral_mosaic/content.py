"""The map on the mosaic: its content and the village boundary.

The content (the map's colour, washes and parcels, not blank paper,
stains or notes) shows roughly where the map is. The village boundary,
its red line, is then closed (gaps bridged by drawn lines, to be checked)
and the map is cut on it.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from cadastral_mosaic.colour import ColourClassifier
from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.fragment import Key, MapFragment

Placed = dict[Key, tuple[int, int]]
Laid = dict[Key, MapFragment]


@dataclass(frozen=True)
class MosaicBounds:
    """The px extent of placed fragments in the mosaic."""

    left: int
    top: int
    right: int
    bottom: int

    @classmethod
    def of(cls, placed: Placed, laid: Laid) -> "MosaicBounds":
        """Return the bounds of the placed fragments."""
        return cls(
            min(left for left, _ in placed.values()),
            min(top for _, top in placed.values()),
            max(left + laid[key].size[0] for key, (left, _) in placed.items()),
            max(top + laid[key].size[1] for key, (_, top) in placed.items()),
        )

    @property
    def shape(self) -> tuple[int, int]:
        """Return the mosaic's (height, width)."""
        return self.bottom - self.top, self.right - self.left

    def area_of(
        self, position: tuple[int, int], fragment: MapFragment
    ) -> tuple[slice, slice]:
        """Return the mosaic's rows and columns a fragment covers."""
        left, top = position
        width, height = fragment.size
        return (
            slice(top - self.top, top - self.top + height),
            slice(left - self.left, left - self.left + width),
        )


def mosaic_images(placed: Placed, laid: Laid) -> tuple[np.ndarray, np.ndarray]:
    """Return the colour (RGBA) and ink mosaics of the placed fragments."""
    bounds = MosaicBounds.of(placed, laid)
    colour = np.zeros((*bounds.shape, 4), dtype=np.float32)
    ink = np.zeros(bounds.shape, dtype=np.float32)
    for key, position in placed.items():
        fragment = laid[key]
        rows, columns = bounds.area_of(position, fragment)
        colour[rows, columns, :3] = fragment.colour
        colour[rows, columns, 3] = 1
        ink[rows, columns] = np.maximum(ink[rows, columns], fragment.ink)
    return colour, ink


def near(mask: np.ndarray, reach: int) -> np.ndarray:
    """Return where pixels lie within ``reach`` px of a mask."""
    return ndimage.distance_transform_edt(~mask) <= reach


@dataclass(frozen=True)
class VillageArea:
    """The village boundary closed and what lies inside it."""

    band: np.ndarray  # the boundary's red pieces
    bridges: list[tuple[tuple[int, int], tuple[int, int]]]  # drawn lines
    closed: bool  # whether the boundary closed the village
    inside: np.ndarray  # the map, its boundary erased
    erase: np.ndarray  # the boundary itself


class MapContent:
    """Find the map's content and the village boundary on a mosaic."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep the content and boundary parameters."""
        self.config = config
        self.settings = config.content
        self.boundary = config.boundary
        self.sheet_width = config.fragment.sheet_width
        self.colours = ColourClassifier(config)

    def pixels(self, share: float) -> int:
        """Return px for a share of the sheet width (at least 1)."""
        return max(1, round(share * self.sheet_width))

    def least_piece(self, largest: float) -> float:
        """Return the smallest piece of map kept (px), given the largest."""
        least = (
            self.settings.min_area
            * self.sheet_width
            * self.sheet_width
            / self.config.fragment.section_aspect
        )
        return max(least, self.settings.min_share * largest)

    def mask(self, placed: Placed, laid: Laid) -> np.ndarray:
        """Return where the mosaic shows map content, not paper or notes.

        This is the content's extent, not the village boundary (see
        village_area). The map is its colour, its washes wider than
        ``wash`` (grey woods, waste land) and its pale parcels: where thin
        ink strokes (pieces of ``stroke`` px or more, without the frame
        lines at the fragments' edges) cover ``density`` of a square
        ``around`` wide. Bold lettering, stamps, signatures and blank
        paper are not. Then specks narrower than ``open`` are dropped,
        gaps of ``close`` bridged, holes filled, necks narrower than
        ``neck`` cut, small pieces dropped and the rest grown by
        ``margin`` (its boundary line).
        """
        settings = self.settings
        bounds = MosaicBounds.of(placed, laid)
        shape = bounds.shape
        coloured = np.zeros(shape, dtype=bool)
        washed = np.zeros(shape, dtype=bool)
        inked = np.zeros(shape, dtype=bool)
        covered = np.zeros(shape, dtype=bool)
        edge = round(self.config.scan.edge * self.sheet_width)
        for key, position in placed.items():
            fragment = laid[key]
            width, height = fragment.size
            area = bounds.area_of(position, fragment)
            balanced = self.colours.balance_on_median(fragment.colour)
            ink = fragment.ink >= self.config.ink.present
            washed[area] |= self.colours.wash(balanced) & ~ink
            coloured[area] |= self.colours.map_colour(balanced)
            inner = np.zeros_like(ink)
            inner[edge : height - edge, edge : width - edge] = True
            inked[area] |= ink & inner
            covered[area] = True
        labels, _ = ndimage.label(inked, structure=np.ones((3, 3)))
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        strokes = (sizes >= settings.stroke)[labels]
        bold = ndimage.binary_dilation(
            ndimage.binary_opening(strokes, iterations=1), iterations=2
        )
        thin = (strokes & ~bold)[::2, ::2].astype(np.float32)
        density = ndimage.uniform_filter(
            thin, self.pixels(settings.around) // 2
        )
        density = np.kron(density, np.ones((2, 2), np.float32))
        parcels = density[: shape[0], : shape[1]] >= settings.density
        washes = ndimage.binary_opening(
            washed, iterations=self.pixels(settings.wash)
        )
        content = ndimage.binary_opening(
            coloured | washes | parcels, iterations=self.pixels(settings.open)
        )
        content = ndimage.binary_closing(
            content, iterations=self.pixels(settings.close)
        )
        content = ndimage.binary_fill_holes(content)
        content = ndimage.binary_opening(
            content, iterations=self.pixels(settings.neck)
        )
        labels, _ = ndimage.label(content)
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        kept = (sizes >= self.least_piece(float(sizes.max())))[labels]
        grown = ndimage.binary_dilation(
            kept, iterations=self.pixels(settings.margin)
        )
        # Thin gaps between neighbouring fragments belong to the map too.
        return grown & ndimage.binary_closing(
            covered, iterations=settings.seam_gap
        )

    def balanced_canvas(
        self, placed: Placed, laid: Laid
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the mosaic white-balanced per fragment, and its cover."""
        bounds = MosaicBounds.of(placed, laid)
        balanced = np.zeros((*bounds.shape, 3), dtype=np.float32)
        covered = np.zeros(bounds.shape, dtype=bool)
        for key, position in placed.items():
            fragment = laid[key]
            area = bounds.area_of(position, fragment)
            balanced[area] = self.colours.balance_on_median(fragment.colour)
            covered[area] = True
        return balanced, covered

    def village_area(
        self, placed: Placed, laid: Laid, content: np.ndarray
    ) -> VillageArea:
        """Close the village boundary and find what lies inside it.

        The boundary is a long red line (washed pink): red pieces spanning
        ``length`` and filling at most ``fill`` of their box (not parcel
        numbers or colour patches), joined across ``join`` (seams). Where
        it is broken, the nearest ends up to ``gap`` apart, at the map's
        edge (less than ``edge`` map around them), are bridged by straight
        lines; where it runs off the mosaic, the mosaic's edge closes it.
        The areas this barrier leaves are inside when mostly map
        (``content``), else outside. The boundary to erase is the red,
        bridges and edge within ``width`` of the outside (red lines inside
        the village stay). The boundary is closed when the inside agrees
        with the map's area within ``agree``; if not (faded red, a gap too
        wide), the cut runs on the red line where there is one and along
        the map's edge elsewhere.
        """
        from skimage.draw import line as draw_line
        from skimage.morphology import skeletonize

        boundary = self.boundary
        balanced, covered = self.balanced_canvas(placed, laid)
        red = ndimage.binary_closing(
            self.colours.red(balanced) & covered, iterations=2
        )
        labels, count = ndimage.label(red, structure=np.ones((3, 3)))
        sizes = np.bincount(labels.ravel())
        keep = np.zeros(count + 1, dtype=bool)
        for index, box in enumerate(ndimage.find_objects(labels), start=1):
            if box is None:
                continue
            height = box[0].stop - box[0].start
            width = box[1].stop - box[1].start
            long = max(height, width) >= self.pixels(boundary.length)
            keep[index] = (
                long and sizes[index] / (height * width) <= boundary.fill
            )
        band = ndimage.binary_closing(
            keep[labels], iterations=self.pixels(boundary.join)
        )
        # Ends of the boundary's pieces, bridged to the nearest other piece.
        skeleton = skeletonize(band)
        neighbours = ndimage.convolve(
            skeleton.astype(np.uint8),
            np.ones((3, 3), np.uint8),
            mode="constant",
        )
        around = ndimage.uniform_filter(
            content[::4, ::4].astype(np.float32),
            max(1, self.pixels(boundary.around) // 4),
        )
        ends = np.argwhere(skeleton & (neighbours == 2))
        at_edge = around[ends[:, 0] // 4, ends[:, 1] // 4] < boundary.edge
        ends = ends[at_edge]
        reach = self.pixels(boundary.gap)
        within_line = 3 * self.pixels(boundary.join)
        pairs = []
        for index in range(len(ends)):
            gaps = np.linalg.norm(ends - ends[index], axis=1)
            gaps[gaps < within_line] = np.inf
            nearest = int(np.argmin(gaps)) if len(gaps) else -1
            if nearest >= 0 and gaps[nearest] <= reach:
                pairs.append((float(gaps[nearest]), index, nearest))
        bridges = []
        used: set[int] = set()
        lines = np.zeros_like(band)
        for _, first, second in sorted(pairs):
            if first in used or second in used:
                continue
            used |= {first, second}
            (row_from, column_from), (row_to, column_to) = (
                ends[first],
                ends[second],
            )
            rows, columns = draw_line(
                int(row_from), int(column_from), int(row_to), int(column_to)
            )
            lines[rows, columns] = True
            bridges.append(
                (
                    (int(column_from), int(row_from)),
                    (int(column_to), int(row_to)),
                )
            )
        lines = ndimage.binary_dilation(lines, iterations=1)
        # Thin gaps between neighbouring fragments are no edge of the mosaic.
        covered = ndimage.binary_closing(
            covered, iterations=self.settings.seam_gap
        )
        rim = covered & ~ndimage.binary_erosion(covered)
        barrier = band | lines | rim | ~covered
        areas, count = ndimage.label(~barrier)
        total = np.bincount(areas.ravel(), minlength=count + 1)
        mapped = np.bincount(
            areas.ravel(), weights=content.ravel(), minlength=count + 1
        )
        inner = mapped / np.maximum(total, 1) >= 0.5
        inner[0] = False
        outside = ~inner[areas] & ~barrier | ~covered
        width = self.pixels(boundary.width)
        erase = (band | lines | rim) & near(outside, width)
        inside = covered & ~outside & ~erase
        agreement = abs(inside.sum() / max(content.sum(), 1) - 1)
        closed = agreement <= boundary.agree
        if not closed:
            # Cut on the red line where there is one, elsewhere on the
            # map's edge: strips of map beyond the red line are dropped.
            # Pale map the red line and the map enclose is map too.
            content = ndimage.binary_fill_holes(content | band) & covered
            pieces, count = ndimage.label(content & ~band)
            sizes = np.bincount(pieces.ravel())
            sizes[0] = 0
            edge = ndimage.binary_dilation(~content) & (pieces > 0)
            strips = np.zeros(count + 1, dtype=bool)
            strips[np.unique(pieces[edge])] = True
            strips &= sizes < self.settings.min_share * sizes.max()
            strips[0] = True
            kept = ~strips[pieces]
            outside = ~(kept | (band & content))
            erase = band & near(outside, width)
            inside = (kept | band & content) & ~erase & covered
        # Bits cut off the map (patches beyond the boundary) go; enclaves
        # of the village large enough stay.
        pieces, _ = ndimage.label(inside)
        sizes = np.bincount(pieces.ravel())
        sizes[0] = 0
        inside = (sizes >= self.least_piece(float(sizes.max())))[pieces]
        return VillageArea(band, bridges, bool(closed), inside, erase)
