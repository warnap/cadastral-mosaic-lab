import numpy as np

from cadastral_mosaic.export import Edge, MapCanvas
from cadastral_mosaic.paper import Levelling


def two_fragments(gap: int) -> MapCanvas:
    """Return a canvas: fragment 1 left, 2 right of a gap (columns)."""
    canvas = MapCanvas.empty(8, 24, [Levelling.NONE])
    image = canvas.images[Levelling.NONE]
    image[:, :10] = (100, 100, 100, 255)
    canvas.owner[:, :10] = 1
    image[:, 10 + gap :] = (200, 200, 200, 255)
    canvas.owner[:, 10 + gap :] = 2
    return canvas


def bridge(canvas: MapCanvas) -> None:
    """Paint the seam on fragment 1's right edge (column 10)."""
    canvas.bridge(1, Edge(10, (0, 8), 1, inwards=False), half=2, reach=6)


def test_fragments_that_meet_are_left_as_they_are() -> None:
    canvas = two_fragments(gap=0)
    before = canvas.images[Levelling.NONE].copy()
    bridge(canvas)
    assert np.array_equal(canvas.images[Levelling.NONE], before)


def test_a_gap_is_painted_from_one_side_to_the_other() -> None:
    canvas = two_fragments(gap=4)
    bridge(canvas)
    image = canvas.images[Levelling.NONE]
    assert image[0, 10:14, 0].tolist() == [120, 140, 160, 180]
    assert image[:, 10:14, 3].min() == 255
    assert image[0, 9, 0] == 100 and image[0, 14, 0] == 200


def test_every_levelling_gets_the_same_pixels_of_a_fragment() -> None:
    canvas = MapCanvas.empty(6, 6, [Levelling.NONE, Levelling.LOCAL])
    images = {
        Levelling.NONE: np.full((4, 4, 3), 90, dtype=np.uint8),
        Levelling.LOCAL: np.full((4, 4, 3), 200, dtype=np.uint8),
    }
    canvas.paste(images, (1, 1), 1)
    original, levelled = canvas.images.values()
    assert np.array_equal(original[..., 3], levelled[..., 3])
    assert np.array_equal(original[..., 3] > 0, canvas.owner == 1)
    assert levelled[2, 2, 0] == 200
