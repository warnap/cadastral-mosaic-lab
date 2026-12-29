"""Plane geometry shared by the pipeline: lines, sides, corners, masks.

Points are (x, y) in image pixels; images are indexed [row, column].
A frame's corners run clockwise from the top left (``CORNERS``); its
sides are named by where they lie (``SIDES``) and run from one corner
to the next (``SIDE_CORNERS``).
"""

from dataclasses import dataclass
from typing import Self

import numpy as np
from PIL import Image, ImageDraw

SIDES = ("t", "r", "b", "l")
CORNERS = ("tl", "tr", "br", "bl")
SIDE_CORNERS = {"t": (0, 1), "r": (1, 2), "b": (2, 3), "l": (3, 0)}
CORNER_SIDES = {"tl": ("t", "l"), "tr": ("t", "r"), "br": ("b", "r")}
CORNER_SIDES["bl"] = ("b", "l")
OPPOSITE = {"t": "b", "b": "t", "l": "r", "r": "l"}
OUTWARD = {"t": (0, -1), "b": (0, 1), "l": (-1, 0), "r": (1, 0)}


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


def corners_of(lines: dict[str, Line]) -> np.ndarray | None:
    """Return where four side lines meet, clockwise from the top left."""
    pairs = (("t", "l"), ("t", "r"), ("b", "r"), ("b", "l"))
    corners = [lines[first].meet(lines[second]) for first, second in pairs]
    if any(corner is None for corner in corners):
        return None
    return np.array(corners)


def outward_normal(corners: np.ndarray, side: str) -> np.ndarray:
    """Return the unit normal of a side pointing out of the quadrilateral."""
    first, second = SIDE_CORNERS[side]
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


def offsets_across(band: float) -> np.ndarray:
    """Return offsets from -band to band (inclusive) every pixel."""
    return np.arange(-band, band + 0.5, 1.0)


def view_from_side(image: np.ndarray, side: str) -> np.ndarray:
    """Return a view of an image with ``side`` as its first row."""
    return {
        "t": image,
        "b": image[::-1],
        "l": image.swapaxes(0, 1),
        "r": image.swapaxes(0, 1)[::-1],
    }[side]


def largest_component(labels: np.ndarray) -> np.ndarray:
    """Return the mask of the largest labelled component (label > 0)."""
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()
