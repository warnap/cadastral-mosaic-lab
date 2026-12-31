"""Map fragments: straightened sheets and strips with measured edges.

1. Each sheet with a frame is straightened: its frame becomes an upright
   rectangle at one scale for all sheets (the median frame width of the
   full sheets becomes ``sheet_width`` px), together with the extracted
   ink. A frame of a whole survey section's proportions becomes exactly
   ``sheet_width`` by ``sheet_height``: all sections are alike, so whole
   sheets fit the grid without gaps. Narrow strips (flaps holding part of
   a section) keep their own proportions.
2. A fragment holding only part of its frame's area is cut again, as
   often as needed: where a straight inked line runs along most of a side
   (a grid line of the section) with blank paper beyond it (no map
   colour, hardly any ink), the fragment is cut at that line; a fragment
   so cut is a strip.
3. Parcel boundaries, roads and streams run on across the frame onto the
   neighbouring sheet. Each edge's profile is the ink along it in a strip
   just inside the frame, and its crossings are where lines run through a
   narrow strip inside it (at any angle).
"""

from dataclasses import dataclass, field, replace
from typing import Self

import numpy as np
from scipy import ndimage

from cadastral_mosaic.colour import ColourClassifier
from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.frame.detection import FrameStatus, FrameSummary
from cadastral_mosaic.geometry import Side, view_from_side
from cadastral_mosaic.ink.extraction import InkExtractor
from cadastral_mosaic.warping import coons_grid, sample_image

# The order edges are measured (and ties between cuts broken) in.
EDGE_ORDER = (Side.TOP, Side.BOTTOM, Side.LEFT, Side.RIGHT)

Key = tuple[int, int]  # scan number and quarter turns clockwise


@dataclass(frozen=True)
class FragmentEdge:
    """What a fragment shows along one of its sides.

    ``profile``: the ink along the side in a strip just inside the frame;
    ``area``: the same of the map's area (where the village boundary and
    the edges of woods meet the side); ``crossings``: rows of position
    along the side and drift (px along it per row inwards: the line's
    direction) of the lines crossing it; ``colours``: which map colour
    lies along the side, as two rows of chromaticity (red and blue, each
    against green) of the map colour in the same strip, 0 elsewhere.
    """

    side: Side
    profile: np.ndarray
    area: np.ndarray
    crossings: np.ndarray
    colours: np.ndarray

    @property
    def positions(self) -> np.ndarray:
        """Return where lines cross the side (px along it)."""
        return self.crossings[:, 0]


@dataclass
class MapFragment:
    """A straightened map fragment (a sheet or a strip), possibly turned."""

    number: int
    status: FrameStatus
    colour: np.ndarray  # (h, w, 3) floats 0-1
    ink: np.ndarray  # (h, w) floats 0-1
    turns: int = 0  # quarter turns clockwise from the scan
    cut: dict[Side, int] = field(default_factory=dict)  # px cut off inside
    edges: dict[Side, FragmentEdge] = field(default_factory=dict)
    tick_period: float | None = None  # px between scale bar ticks
    whole_section: bool = False  # its frame holds a whole survey section
    config: Config = field(default=DEFAULT, repr=False, compare=False)

    @property
    def size(self) -> tuple[int, int]:
        """Return width and height in px."""
        return self.colour.shape[1], self.colour.shape[0]

    @property
    def key(self) -> Key:
        """Return the scan number and the turns."""
        return self.number, self.turns

    def length_of(self, side: Side) -> int:
        """Return the length of a side in px."""
        width, height = self.size
        return width if side.is_horizontal else height

    @classmethod
    def from_scan(
        cls,
        number: int,
        scan: np.ndarray,
        found: FrameSummary,
        scale: float,
        config: Config = DEFAULT,
    ) -> Self:
        """Straighten a sheet's frame and its ink; cut it at inner edges.

        A frame of a whole section's proportions becomes exactly the
        sheet size; other frames (flaps) keep their proportions at the
        common ``scale`` (straightened px per scan px). The frame
        (``found`` on the scan) follows its sampled sides, if any; its
        scale bar period is kept as straightened.
        """
        assert found.frame is not None and found.paper is not None
        settings = config.fragment
        corners = np.asarray(found.frame, dtype=float)

        def length(first: int, second: int) -> float:
            return float(np.linalg.norm(corners[second] - corners[first]))

        across = (length(0, 1) + length(3, 2)) / 2
        down = (length(0, 3) + length(1, 2)) / 2
        aspect = across / down / settings.section_aspect
        width, height = round(across * scale), round(down * scale)
        whole = abs(aspect - 1) <= settings.aspect_match
        if whole:
            width, height = settings.sheet_width, settings.sheet_height
        grid = coons_grid(corners, found.edges, width, height)
        colour = sample_image(scan, grid)
        ink = InkExtractor(config).layer(scan, found.paper)
        ink = sample_image(ink, grid)
        period = found.tick_period
        period = None if period is None else period * width / across
        return cls(
            number,
            found.status,
            colour,
            ink,
            tick_period=period,
            whole_section=whole,
            config=config,
        ).trimmed()

    def measured(self) -> Self:
        """Measure the profiles and crossings of the four edges; in place."""
        colours = ColourClassifier(self.config)
        area = colours.map_area(self.colour, self.ink).astype(np.float32)
        balanced = colours.balance_on_median(self.colour)
        coloured = colours.map_colour(balanced)
        green = balanced[..., 1]
        chromaticity = [
            np.where(coloured, balanced[..., channel] - green, 0).astype(
                np.float32
            )
            for channel in (0, 2)
        ]
        self.edges = {
            side: FragmentEdge(
                side,
                self.edge_profile(self.ink, side),
                self.edge_profile(area, side),
                self.crossings(side),
                np.stack(
                    [
                        self.colour_profile(image, side)
                        for image in chromaticity
                    ]
                ),
            )
            for side in EDGE_ORDER
        }
        return self

    def turned(self, turns: int) -> Self:
        """Return the fragment turned by quarter turns clockwise."""
        if turns % 4 == 0:
            return self
        return type(self)(
            self.number,
            self.status,
            np.ascontiguousarray(np.rot90(self.colour, -turns)),
            np.ascontiguousarray(np.rot90(self.ink, -turns)),
            (self.turns + turns) % 4,
            cut=self.cut,
            tick_period=self.tick_period,
            whole_section=self.whole_section,
            config=self.config,
        ).measured()

    def scaled(self, factor: float) -> Self:
        """Return the fragment scaled by a factor (scanned at another size)."""
        if abs(factor - 1) < 1e-3:
            return self
        height, width = self.ink.shape
        zoom = (round(height * factor) / height, round(width * factor) / width)
        return type(self)(
            self.number,
            self.status,
            ndimage.zoom(self.colour, (*zoom, 1), order=1),
            ndimage.zoom(self.ink, zoom, order=1),
            self.turns,
            cut={
                side: round(depth * factor) for side, depth in self.cut.items()
            },
            tick_period=None
            if self.tick_period is None
            else self.tick_period * factor,
            whole_section=self.whole_section,
            config=self.config,
        ).measured()

    def trimmed(self) -> Self:
        """Cut at inner map edges, again until none is left; measured.

        Each round cuts the side with the deepest inner edge; the cut
        changes what the other sides' lines cover, so they are looked for
        again.
        """
        colours = ColourClassifier(self.config)
        colour, ink, cut = self.colour, self.ink, dict(self.cut)
        while True:
            coloured = colours.fragment_colour(colour)
            depths = {
                side: self.inner_edge(ink, coloured, side)
                for side in EDGE_ORDER
            }
            side = max(depths, key=depths.__getitem__)
            depth = depths[side]
            if depth == 0:
                break
            height, width = ink.shape
            rows, columns = {
                Side.TOP: (slice(depth, height), slice(0, width)),
                Side.BOTTOM: (slice(0, height - depth), slice(0, width)),
                Side.LEFT: (slice(0, height), slice(depth, width)),
                Side.RIGHT: (slice(0, height), slice(0, width - depth)),
            }[side]
            colour = np.ascontiguousarray(colour[rows, columns])
            ink = np.ascontiguousarray(ink[rows, columns])
            cut[side] = cut.get(side, 0) + depth
        return replace(self, colour=colour, ink=ink, cut=cut).measured()

    def inner_edge(
        self, ink: np.ndarray, coloured: np.ndarray, side: Side
    ) -> int:
        """Return how far in from a side the map ends at an inked line (px).

        The line runs along at least ``inner_cover`` of the side (within
        ``inner_band`` px across), between ``inner_from`` and ``inner_to``
        of the way in, and beyond it, up to the frame, lie no map colour
        (``blank_colour``) and hardly any ink (``blank_ink``). The deepest
        such line counts; 0 if none.
        """
        settings = self.config.fragment
        inked = view_from_side(ink >= self.config.ink.present, side)
        colour = view_from_side(coloured, side)
        depth = inked.shape[0]
        cover = ndimage.maximum_filter1d(
            inked, settings.inner_band, axis=0
        ).mean(axis=1)
        colour_sum = np.concatenate([[0], np.cumsum(colour.mean(axis=1))])
        ink_sum = np.concatenate([[0], np.cumsum(inked.mean(axis=1))])
        start = round(self.config.scan.edge * depth)  # next to the frame
        deepest = round(settings.inner_to * depth)
        shallowest = round(settings.inner_from * depth)
        for row in range(deepest, shallowest, -1):
            stop = row - settings.inner_band
            if (
                cover[row] < settings.inner_cover
                or stop - start < settings.inner_from * depth
            ):
                continue
            span = stop - start
            blank_colour = (colour_sum[stop] - colour_sum[start]) / span
            blank_ink = (ink_sum[stop] - ink_sum[start]) / span
            if (
                blank_colour <= settings.blank_colour
                and blank_ink <= settings.blank_ink
            ):
                return row
        return 0

    def _strip(self, image: np.ndarray, side: Side) -> tuple[np.ndarray, int]:
        """Return the strip just inside a side (along it) and its length."""
        settings = self.config.fragment
        height, width = image.shape
        length = width if side.is_horizontal else height
        near = max(2, round(settings.strip_from * length))
        far = max(near + 3, round(settings.strip_to * length))
        strip = {
            Side.TOP: image[near:far, :],
            Side.BOTTOM: image[height - far : height - near, :],
            Side.LEFT: image[:, near:far].T,
            Side.RIGHT: image[:, width - far : width - near].T,
        }[side]
        return strip, length

    def edge_profile(self, image: np.ndarray, side: Side) -> np.ndarray:
        """Return the ink along a side in a strip just inside the frame."""
        strip, length = self._strip(image, side)
        # Ink present or not: the paper's own texture stays out.
        profile = (strip >= self.config.ink.present).mean(axis=0)
        return self._finished(profile, length)

    def colour_profile(self, image: np.ndarray, side: Side) -> np.ndarray:
        """Return the mean of an image along a side, just inside the frame."""
        strip, length = self._strip(image, side)
        return self._finished(strip.mean(axis=0), length)

    def _finished(self, profile: np.ndarray, length: int) -> np.ndarray:
        """Return a profile without its ends (the corners), smoothed."""
        ends = round(self.config.fragment.profile_ends * length)
        profile[:ends] = profile[-ends:] = 0
        sigma = max(1.0, self.config.fragment.smooth * length)
        return ndimage.gaussian_filter1d(profile, sigma)

    def crossings(self, side: Side) -> np.ndarray:
        """Return where lines cross a side: rows of position and drift.

        A line running across the edge passes through the whole depth of
        a narrow strip inside it (``cross_depth`` of the side), at any
        angle; lettering and hatching mostly do not. Crossings are the
        connected pieces of ink touching both the strip's frame side and
        its inner side, placed where they touch the frame side, off the
        frame's corners. Oblique lines move along the edge across the
        strip, so each is followed from the strip's inner row to its frame
        row and carried on to the frame line itself, where both sheets
        meet. Pieces running nearly along the edge (more than
        ``max_drift`` px along it per row: dashes of the frame line or its
        ticks) cross nothing.
        """
        settings = self.config.fragment
        strip, near, length = self._crossing_strip(side)
        labels, count = ndimage.label(
            strip >= self.config.ink.present, structure=np.ones((3, 3))
        )
        if count == 0:
            return np.zeros((0, 2))
        ends = round(settings.profile_ends * length)
        found = []
        for at_frame, drift in self._through(labels):
            if abs(drift) > settings.max_drift:  # nearly along: frame dashes
                continue
            position = at_frame - drift * near
            if ends <= position <= length - ends:
                found.append((position, drift))
        table = np.array(found, dtype=float).reshape(-1, 2)
        return table[np.argsort(table[:, 0])]

    def _crossing_strip(self, side: Side) -> tuple[np.ndarray, int, int]:
        """Return the ink strip inside a side, its offset and the length.

        The strip (``cross_depth`` of the side deep, from ``strip_from``
        in) runs along the side, its first row next to the frame.
        """
        settings = self.config.fragment
        ink = self.ink
        height, width = ink.shape
        length = width if side.is_horizontal else height
        near = max(2, round(settings.strip_from * length))
        far = near + max(4, round(settings.cross_depth * length))
        strip = {
            Side.TOP: ink[near:far, :],
            Side.BOTTOM: ink[height - near - 1 : height - far - 1 : -1, :],
            Side.LEFT: ink[:, near:far].T,
            Side.RIGHT: ink[:, width - near - 1 : width - far - 1 : -1].T,
        }[side]
        return strip, near, length

    @staticmethod
    def _through(labels: np.ndarray) -> list[tuple[float, float]]:
        """Return the pieces running through a strip, outer row to inner.

        Each with where it touches the outer row and how far along it
        moves per row inwards (its drift).
        """
        outer = set(np.unique(labels[0])) - {0}
        inner = set(np.unique(labels[-1])) - {0}
        depth = labels.shape[0] - 1
        found = []
        for label in outer & inner:
            at_frame = float(np.flatnonzero(labels[0] == label).mean())
            inside = float(np.flatnonzero(labels[-1] == label).mean())
            found.append((at_frame, (inside - at_frame) / depth))
        return found


def median_frame_width(
    frames: list[np.ndarray], config: Config = DEFAULT
) -> float:
    """Return the median width (scan px) of the full sheets' frames.

    Frames at least ``full_sheet`` of the widest count as full.
    """
    widths = []
    for frame in frames:
        corners = np.asarray(frame)
        top = np.linalg.norm(corners[1] - corners[0])
        bottom = np.linalg.norm(corners[2] - corners[3])
        widths.append((top + bottom) / 2)
    widths_array = np.array(widths)
    full = widths_array >= config.fragment.full_sheet * widths_array.max()
    return float(np.median(widths_array[full]))


def split_full(
    fragments: list[MapFragment], config: Config = DEFAULT
) -> tuple[list[MapFragment], list[MapFragment]]:
    """Split fragments into full sheets and strips.

    A strip is off the typical full sheet's size by more than ``partial``
    or was cut at an inner edge.
    """
    sizes = np.array([fragment.size for fragment in fragments], dtype=float)
    widest = sizes[:, 0] >= 0.9 * sizes[:, 0].max()
    typical = np.median(sizes[widest], axis=0)
    full: list[MapFragment] = []
    strips: list[MapFragment] = []
    for fragment, size in zip(fragments, sizes, strict=True):
        off = np.abs(size / typical - 1).max()
        partial = off > config.fragment.partial or bool(fragment.cut)
        (strips if partial else full).append(fragment)
    return full, strips


@dataclass(frozen=True)
class ScaleReport:
    """How the fragments' scales were matched to one another."""

    period: float | None  # the scale most fragments share (px per tick)
    rescaled: dict[int, float]  # strips scaled to it: scan, factor
    mismatched: list[int]  # whole sections off it: their frame is suspect


class ScaleMatcher:
    """Bring strips to the scale most fragments share, by the scale bar."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep how close two periods must be to count as one scale."""
        self.agree = config.fragment.scale_agree

    def match(
        self, fragments: list[MapFragment]
    ) -> tuple[list[MapFragment], ScaleReport]:
        """Return the fragments at one scale, and what was done.

        The winning scale is the largest group of fragments whose scale
        bar periods lie within ``scale_agree`` of each other (their
        median). A strip or flap off it was scanned at another
        resolution: it is scaled to it. A whole section's size is fixed
        by its frame, so a whole section off it is only reported: its
        frame is likely wrong (an inner line taken for the frame).
        """
        periods = [
            fragment.tick_period
            for fragment in fragments
            if fragment.tick_period is not None
        ]
        winner = self.winning_period(periods)
        if winner is None:
            return fragments, ScaleReport(None, {}, [])
        matched, rescaled, mismatched = [], {}, []
        for fragment in fragments:
            period = fragment.tick_period
            if period is None or abs(winner / period - 1) <= self.agree:
                matched.append(fragment)
            elif fragment.whole_section:
                mismatched.append(fragment.number)
                matched.append(fragment)
            else:
                factor = winner / period
                rescaled[fragment.number] = factor
                matched.append(fragment.scaled(factor))
        return matched, ScaleReport(winner, rescaled, mismatched)

    def winning_period(self, periods: list[float]) -> float | None:
        """Return the median of the largest group of agreeing periods."""
        best: list[float] = []
        for candidate in periods:
            members = [
                period
                for period in periods
                if abs(period / candidate - 1) <= self.agree
            ]
            if len(members) > len(best):
                best = members
        return float(np.median(best)) if best else None
