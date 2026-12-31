import numpy as np

from cadastral_mosaic.export import MapExporter


def two_fragments(gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a canvas and its owners: fragment 1 left, 2 right of a gap."""
    rows, columns = 8, 24
    canvas = np.zeros((rows, columns, 4), dtype=np.uint8)
    owner = np.zeros((rows, columns), dtype=np.uint16)
    canvas[:, :10] = (100, 100, 100, 255)
    owner[:, :10] = 1
    canvas[:, 10 + gap :] = (200, 200, 200, 255)
    owner[:, 10 + gap :] = 2
    return canvas, owner


def bridge(canvas: np.ndarray, owner: np.ndarray) -> None:
    """Paint the seam on fragment 1's right edge (column 10)."""
    MapExporter._bridge_seam(
        canvas,
        owner,
        index=1,
        edge=10,
        span=(0, canvas.shape[0]),
        half=2,
        reach=6,
        across=1,
        inwards=False,
    )


def test_fragments_that_meet_are_left_as_they_are() -> None:
    canvas, owner = two_fragments(gap=0)
    before = canvas.copy()
    bridge(canvas, owner)
    assert np.array_equal(canvas, before)


def test_a_gap_is_painted_from_one_side_to_the_other() -> None:
    canvas, owner = two_fragments(gap=4)
    bridge(canvas, owner)
    assert canvas[0, 10:14, 0].tolist() == [120, 140, 160, 180]
    assert canvas[:, 10:14, 3].min() == 255
    assert canvas[0, 9, 0] == 100 and canvas[0, 14, 0] == 200


def test_every_levelling_gets_the_same_pixels_of_a_fragment() -> None:
    owner = np.zeros((6, 6), dtype=np.uint16)
    depth = np.zeros((6, 6), dtype=np.uint8)
    canvases = [np.zeros((6, 6, 4), dtype=np.uint8) for _ in range(2)]
    first = np.full((4, 4, 3), 90, dtype=np.uint8)
    second = np.full((4, 4, 3), 200, dtype=np.uint8)  # other colours
    MapExporter._paste(canvases, owner, depth, [first, second], 1, 1, 1)
    assert np.array_equal(canvases[0][..., 3], canvases[1][..., 3])
    assert np.array_equal(canvases[0][..., 3] > 0, owner == 1)
    assert canvases[1][2, 2, 0] == 200
