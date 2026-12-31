"""Place the finished map on the ground: control points, a world file.

Pairs of points name the same place twice: a pixel of the finished map
(column, row) and its ground coordinates (easting, northing) in the
configured EPSG system, read from a current orthophoto. An affine
transform fitted to them by least squares maps the map's pixels onto the
ground; its residuals show how well the pairs agree. The transform is
saved as a world file (``.pgw``) beside the PNG, which GIS software such
as QGIS reads; the system's EPSG code is set there by hand.

The orthophoto comes from a WMS service (GUGiK's Geoportal by default)
for a given extent; the map is warped onto it to compare the two.
"""

import io
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT

Point = tuple[float, float]
Pair = tuple[Point, Point]  # (column, row) on the map, (easting, northing)


@dataclass(frozen=True)
class Extent:
    """A rectangle on the ground, in the configured EPSG system."""

    west: float
    south: float
    east: float
    north: float

    @classmethod
    def around(cls, easting: float, northing: float, span: float) -> "Extent":
        """Return the square ``span`` wide centred on a point."""
        half = span / 2
        return cls(
            easting - half, northing - half, easting + half, northing + half
        )

    @property
    def corners(self) -> tuple[float, float, float, float]:
        """Return west, south, east and north (a WMS bounding box)."""
        return self.west, self.south, self.east, self.north

    @property
    def width(self) -> float:
        """Return the width on the ground."""
        return self.east - self.west

    @property
    def height(self) -> float:
        """Return the height on the ground."""
        return self.north - self.south


@dataclass(frozen=True)
class WorldTransform:
    """An affine map from pixel corners (column, row) to the ground.

    ``easting = matrix[0] @ (column, row, 1)`` and likewise the northing
    with ``matrix[1]``; pixel (0, 0) spans the corners (0, 0) to (1, 1).
    """

    matrix: np.ndarray  # 2 x 3

    def ground(self, pixels: np.ndarray) -> np.ndarray:
        """Return the ground coordinates of (column, row) points."""
        points = np.asarray(pixels, dtype=float).reshape(-1, 2)
        return points @ self.matrix[:, :2].T + self.matrix[:, 2]

    def pixels(self, ground: np.ndarray) -> np.ndarray:
        """Return the (column, row) points of ground coordinates."""
        points = np.asarray(ground, dtype=float).reshape(-1, 2)
        linear = self.matrix[:, :2]
        return np.linalg.solve(linear, (points - self.matrix[:, 2]).T).T

    def residuals(self, pairs: list[Pair]) -> np.ndarray:
        """Return how far each pair's ground point is from its pixel's."""
        pixels = np.array([pixel for pixel, _ in pairs], dtype=float)
        ground = np.array([point for _, point in pairs], dtype=float)
        return np.linalg.norm(self.ground(pixels) - ground, axis=1)

    def world_file(self) -> str:
        """Return the transform as a world file (six lines).

        A world file gives the scale terms, then the centre of the top
        left pixel: half a pixel in from the corner (0, 0).
        """
        (east_by_column, east_by_row, east_at_corner) = self.matrix[0]
        (north_by_column, north_by_row, north_at_corner) = self.matrix[1]
        values = [
            east_by_column,
            north_by_column,
            east_by_row,
            north_by_row,
            east_at_corner + (east_by_column + east_by_row) / 2,
            north_at_corner + (north_by_column + north_by_row) / 2,
        ]
        return "".join(f"{float(value)!r}\n" for value in values)


class Georeferencer:
    """Fits the map to control points and fetches orthophotos to check."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Use the ``georeference`` section of a configuration."""
        self.settings = config.georeference

    def fit(self, pairs: list[Pair]) -> WorldTransform:
        """Return the affine transform that fits the pairs best.

        At least three pairs, not all on one line, are needed; with
        exactly three the fit is exact and the residuals say nothing.
        """
        if len(pairs) < 3:
            raise ValueError("at least three pairs of points are needed")
        pixels = np.array([pixel for pixel, _ in pairs], dtype=float)
        ground = np.array([point for _, point in pairs], dtype=float)
        design = np.column_stack([pixels, np.ones(len(pairs))])
        solution, _, rank, _ = np.linalg.lstsq(design, ground, rcond=None)
        if rank < 3:
            raise ValueError("the pairs lie on one line")
        return WorldTransform(solution.T)

    def save(self, transform: WorldTransform, image: Path) -> Path:
        """Write the world file beside a PNG; return its path."""
        path = image.with_suffix(".pgw")
        path.write_text(transform.world_file())
        return path

    def orthophoto_url(self, extent: Extent, width: int) -> str:
        """Return the WMS request of an orthophoto ``width`` px wide."""
        height = round(width * extent.height / extent.width)
        query = {
            "SERVICE": "WMS",
            "REQUEST": "GetMap",
            "VERSION": "1.1.1",
            "SRS": f"EPSG:{self.settings.epsg}",
            "LAYERS": self.settings.layer,
            "STYLES": "",
            "FORMAT": "image/jpeg",
            "WIDTH": width,
            "HEIGHT": height,
            "BBOX": ",".join(map(str, extent.corners)),
        }
        return f"{self.settings.wms}?{urllib.parse.urlencode(query)}"

    def orthophoto(self, extent: Extent) -> np.ndarray:
        """Download the orthophoto of an extent (RGB, north up)."""
        url = self.orthophoto_url(extent, self.settings.preview)
        with urllib.request.urlopen(
            url, timeout=self.settings.timeout
        ) as reply:
            data = reply.read()
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))

    def warp(
        self,
        image: np.ndarray,
        scale: float,
        transform: WorldTransform,
        extent: Extent,
        shape: tuple[int, int],
    ) -> np.ndarray:
        """Return the map warped onto an orthophoto's grid.

        ``image`` is the finished map (RGBA) reduced ``scale`` times: the
        PNG's column ``column`` is its column ``scale * column``.
        ``shape`` is the orthophoto's (rows, columns). Outside the map
        the result is transparent.
        """
        rows, columns = shape
        # Ground at the centre of orthophoto pixel (row, column), and the
        # map's (column, row) there, both affine in (row, column).
        step = np.array(
            [[0, extent.width / columns], [-extent.height / rows, 0]]
        )
        start = np.array(
            [
                extent.west + step[0, 1] / 2,
                extent.north + step[1, 0] / 2,
            ]
        )
        inverse = np.linalg.inv(transform.matrix[:, :2])
        swap = np.array([[0, 1], [1, 0]])  # (column, row) to (row, column)
        matrix = swap @ (scale * inverse @ step)
        offset = swap @ (
            scale * inverse @ (start - transform.matrix[:, 2]) - 0.5
        )  # to pixel centres
        channels = [
            ndimage.affine_transform(
                image[..., channel],
                matrix,
                offset=offset,
                output_shape=shape,
                order=1,
                cval=0,
            )
            for channel in range(4)
        ]
        return np.stack(channels, axis=-1)
