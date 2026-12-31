import numpy as np

from cadastral_mosaic.frame.ink_check import InkCheck, InkLayer, InkVerifier
from cadastral_mosaic.geometry import Side

SIZE = 2000  # the corner arm is 2% of it: 40 px


def frame_ink(
    corners: np.ndarray, gap: tuple[float, float] = (0, 0)
) -> np.ndarray:
    """Return ink of a frame's outline, the top side broken over ``gap``."""
    ink = np.zeros((SIZE, SIZE), dtype=np.float32)
    for index in range(4):
        start, stop = corners[index], corners[(index + 1) % 4]
        for share in np.linspace(0, 1, 2000):
            if index == 0 and gap[0] <= share <= gap[1]:
                continue
            column, row = start + share * (stop - start)
            ink[round(row), round(column)] = 1
    return ink


def check(corners: np.ndarray, ink: np.ndarray) -> InkCheck:
    inner = np.ones((SIZE, SIZE), dtype=bool)
    return InkVerifier().verify_with_ink(
        InkLayer(ink, inner, 1.0), corners, set()
    )


def test_corner_arms_stop_at_the_next_corner_of_a_short_side() -> None:
    corners = np.array([(900, 900), (920, 900), (920, 920), (900, 920)], float)
    result = check(corners, frame_ink(corners))
    assert min(result.corners.values()) > 0.9


def test_a_long_gap_is_named_even_when_the_side_is_mostly_inked() -> None:
    corners = np.array(
        [(500, 500), (1500, 500), (1500, 1300), (500, 1300)], float
    )
    result = check(corners, frame_ink(corners, gap=(0.4, 0.7)))
    assert result.sides[Side.TOP].support > 0.6
    assert result.problems == ["side top gap 30% of its length"]
