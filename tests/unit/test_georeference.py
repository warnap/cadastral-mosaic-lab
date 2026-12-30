from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

from cadastral_mosaic.georeference import (
    Extent,
    Georeferencer,
    Pair,
    WorldTransform,
)

# 0.5 m per pixel, turned 10 degrees, the top left corner at (1000, 2000).
ANGLE = np.radians(10)
MATRIX = np.array(
    [
        [0.5 * np.cos(ANGLE), 0.5 * np.sin(ANGLE), 1000.0],
        [0.5 * np.sin(ANGLE), -0.5 * np.cos(ANGLE), 2000.0],
    ]
)


def pairs_of(pixels: list[tuple[float, float]]) -> list[Pair]:
    ground = WorldTransform(MATRIX).ground(np.array(pixels))
    return [
        (pixel, (float(east), float(north)))
        for pixel, (east, north) in zip(pixels, ground, strict=True)
    ]


def test_the_fit_recovers_the_transform_of_the_pairs() -> None:
    pairs = pairs_of([(0, 0), (800, 40), (60, 900), (700, 650)])
    transform = Georeferencer().fit(pairs)
    assert np.allclose(transform.matrix, MATRIX)
    assert transform.residuals(pairs).max() < 1e-6


def test_the_residuals_show_a_wrong_pair() -> None:
    pairs = pairs_of([(0, 0), (800, 40), (60, 900), (700, 650)])
    (pixel, (east, north)) = pairs[3]
    pairs[3] = (pixel, (east + 20, north))
    residuals = Georeferencer().fit(pairs).residuals(pairs)
    assert int(np.argmax(residuals)) == 3


@pytest.mark.parametrize(
    ("pixels", "problem"),
    [
        ([(0, 0), (100, 0)], "three"),
        ([(0, 0), (100, 100), (200, 200)], "one line"),
    ],
)
def test_too_few_or_aligned_pairs_are_refused(
    pixels: list[tuple[float, float]], problem: str
) -> None:
    with pytest.raises(ValueError, match=problem):
        Georeferencer().fit(pairs_of(pixels))


def test_ground_and_pixels_are_inverse() -> None:
    transform = WorldTransform(MATRIX)
    pixels = np.array([(3.0, 4.0), (500.0, 250.0)])
    assert np.allclose(transform.pixels(transform.ground(pixels)), pixels)


def test_the_world_file_names_the_centre_of_the_first_pixel(
    tmp_path: Path,
) -> None:
    transform = WorldTransform(
        np.array([[0.5, 0.0, 1000.0], [0.0, -0.5, 2000.0]])
    )
    path = Georeferencer().save(transform, tmp_path / "map.png")
    assert path == tmp_path / "map.pgw"
    lines = [float(line) for line in path.read_text().split()]
    assert lines == [0.5, 0.0, 0.0, -0.5, 1000.25, 1999.75]


def test_the_orthophoto_request_keeps_the_extent_shape() -> None:
    extent = Extent.around(669000, 190000, 4000)
    query = parse_qs(
        urlparse(Georeferencer().orthophoto_url(extent, 800)).query
    )
    assert query["BBOX"] == ["667000.0,188000.0,671000.0,192000.0"]
    assert query["WIDTH"] == query["HEIGHT"] == ["800"]
    assert query["SRS"] == ["EPSG:2180"]


def test_the_map_is_warped_onto_its_place_and_clear_elsewhere() -> None:
    image = np.full((10, 10, 4), 255, dtype=np.uint8)
    image[5:, :, 3] = 0  # only its top half is opaque: north stays up
    transform = WorldTransform(
        np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 10.0]])
    )  # 1 m per pixel, its 10 x 10 m from (0, 0) to (10, 10)
    extent = Extent(0, 0, 20, 10)  # the map, then as much beside it
    warped = Georeferencer().warp(image, 1.0, transform, extent, (10, 20))
    assert warped[:4, :9, 3].min() == 255
    assert warped[6:, :, 3].max() == 0
    assert warped[:, 11:, 3].max() == 0
