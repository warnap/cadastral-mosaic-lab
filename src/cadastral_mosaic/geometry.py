"""Plane geometry shared by the pipeline: lines, sides, corners, masks.

Points are (x, y) in image pixels; images are indexed [row, column].
A frame's corners run clockwise from the top left (``Corner``); its
sides are named by where they lie (``Side``) and run from one corner to
the next (``Side.corners``). Both are string enums, so their values
("t", "tl", ...) are what files and results store.
"""

from dataclasses import dataclass
from enum import Enum, auto
from typing import Self

import numpy as np
from PIL import Image, ImageDraw


class Side(Enum):
    """A side of a frame or fragment, named by where it lies."""

    TOP = auto()
    RIGHT = auto()
    BOTTOM = auto()
    LEFT = auto()

    @property
    def is_horizontal(self) -> bool:
        """Whether the side runs along x (top or bottom)."""
        return self in (Side.TOP, Side.BOTTOM)

    @property
    def is_far(self) -> bool:
        """Whether the side lies at the far end of its axis (right, bottom)."""
        return self in (Side.RIGHT, Side.BOTTOM)

    @property
    def opposite(self) -> "Side":
        """Return the side across the frame."""
        return {
            Side.TOP: Side.BOTTOM,
            Side.BOTTOM: Side.TOP,
            Side.LEFT: Side.RIGHT,
            Side.RIGHT: Side.LEFT,
        }[self]

    @property
    def outward(self) -> tuple[int, int]:
        """Return the unit step (x, y) pointing out of the frame."""
        return {
            Side.TOP: (0, -1),
            Side.BOTTOM: (0, 1),
            Side.LEFT: (-1, 0),
            Side.RIGHT: (1, 0),
        }[self]

    @property
    def corners(self) -> tuple[int, int]:
        """Return the indices of its first and second corner (clockwise)."""
        return {
            Side.TOP: (0, 1),
            Side.RIGHT: (1, 2),
            Side.BOTTOM: (2, 3),
            Side.LEFT: (3, 0),
        }[self]


class Corner(Enum):
    """A corner of a frame, clockwise from the top left."""

    TOP_LEFT = auto()
    TOP_RIGHT = auto()
    BOTTOM_RIGHT = auto()
    BOTTOM_LEFT = auto()

    @property
    def sides(self) -> tuple[Side, Side]:
        """Return the two sides meeting at the corner."""
        return {
            Corner.TOP_LEFT: (Side.TOP, Side.LEFT),
            Corner.TOP_RIGHT: (Side.TOP, Side.RIGHT),
            Corner.BOTTOM_RIGHT: (Side.BOTTOM, Side.RIGHT),
            Corner.BOTTOM_LEFT: (Side.BOTTOM, Side.LEFT),
        }[self]


SIDES = tuple(Side)  # clockwise from the top
CORNERS = tuple(Corner)  # clockwise from the top left


def pixels(share: float, shape: tuple[int, ...]) -> int:
    """Return pixels for a share of an image's shorter side (at least 1)."""
    return max(1, round(share * min(shape[:2])))


def normal_of(direction: np.ndarray) -> np.ndarray:
    """Return the direction turned a quarter counter-clockwise."""
    return np.array([-direction[1], direction[0]])


@dataclass(frozen=True)
class Line:
    """A straight line through ``point`` along the unit ``direction``."""

    point: np.ndarray
    direction: np.ndarray

    @property
    def normal(self) -> np.ndarray:
        """Return the unit normal (direction turned counter-clockwise)."""
        return normal_of(self.direction)

    def meet(self, other: "Line") -> np.ndarray | None:
        """Return where two lines meet; None if they are parallel."""
        system = np.column_stack([self.direction, -other.direction])
        if abs(np.linalg.det(system)) < 1e-9:
            return None
        steps = np.linalg.solve(system, other.point - self.point)
        return self.point + steps[0] * self.direction

    def along(self, points: np.ndarray) -> np.ndarray:
        """Return positions of points along the direction (projection)."""
        return np.asarray(points, dtype=float) @ self.direction

    def scaled(self, factor: float) -> Self:
        """Return the line with its point scaled (another resolution)."""
        return type(self)(np.asarray(self.point) * factor, self.direction)

    def moved(self, distance: float, normal: np.ndarray) -> Self:
        """Return the line moved by a distance along a normal."""
        return type(self)(self.point + distance * normal, self.direction)

    @classmethod
    def through(cls, points: np.ndarray) -> Self:
        """Return the total least squares line through points."""
        centre = points.mean(axis=0)
        _, _, axes = np.linalg.svd(points - centre, full_matrices=False)
        return cls(centre, axes[0])


def corners_of(lines: dict[Side, Line]) -> np.ndarray | None:
    """Return where four side lines meet, clockwise from the top left."""
    corners = [
        lines[first].meet(lines[second])
        for first, second in (corner.sides for corner in Corner)
    ]
    if any(corner is None for corner in corners):
        return None
    return np.array(corners)


def outward_normal(corners: np.ndarray, side: Side) -> np.ndarray:
    """Return the unit normal of a side pointing out of the quadrilateral."""
    first, second = side.corners
    start, stop = corners[first], corners[second]
    direction = (stop - start) / np.linalg.norm(stop - start)
    normal = normal_of(direction)
    if (start + stop) / 2 @ normal < corners.mean(axis=0) @ normal:
        normal = -normal
    return normal


def polygon_mask(corners: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Return the pixels inside a polygon (corners as x, y)."""
    image = Image.new("1", (shape[1], shape[0]), 0)
    outline = [(float(column), float(row)) for column, row in corners]
    ImageDraw.Draw(image).polygon(outline, fill=1)
    return np.asarray(image, dtype=bool)


def across_line(
    start: np.ndarray,
    direction: np.ndarray,
    normal: np.ndarray,
    along: np.ndarray,
    across: np.ndarray,
) -> list[np.ndarray]:
    """Return the (rows, columns) of points along a line and across it.

    ``along`` (any shape) are steps along ``direction`` from ``start``,
    ``across`` steps along ``normal``; the result has their shapes joined,
    for ``ndimage.map_coordinates``.
    """
    steps = along[..., None]
    return [
        start[1] + steps * direction[1] + across * normal[1],
        start[0] + steps * direction[0] + across * normal[0],
    ]


def offsets_across(band: float) -> np.ndarray:
    """Return offsets from -band to band (inclusive) every pixel."""
    return np.arange(-band, band + 0.5, 1.0)


def view_from_side(image: np.ndarray, side: Side) -> np.ndarray:
    """Return a view of an image with ``side`` as its first row."""
    return {
        Side.TOP: image,
        Side.BOTTOM: image[::-1],
        Side.LEFT: image.swapaxes(0, 1),
        Side.RIGHT: image.swapaxes(0, 1)[::-1],
    }[side]


def largest_component(labels: np.ndarray) -> np.ndarray:
    """Return the mask of the largest labelled component (label > 0)."""
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()
