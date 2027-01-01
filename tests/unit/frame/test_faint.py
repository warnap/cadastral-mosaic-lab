import numpy as np

from cadastral_mosaic.frame.faint import FaintFrameFinder

WIDTH, HEIGHT = 1500, 1400
PERIOD = 50  # px between ticks: a section is 25 x 20 of them
CORNERS = np.array(
    [(125, 150), (1375, 150), (1375, 1150), (125, 1150)], dtype=float
)


def dotted_frame(ticks: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return the darkness and ink of a frame drawn in faint dots.

    With ``ticks``, a short stroke every PERIOD px just outside each
    side (the scale bar).
    """
    darkness = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    ink = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    (left, top), (right, bottom) = CORNERS[0], CORNERS[2]
    left, top, right, bottom = int(left), int(top), int(right), int(bottom)
    for layer, value in ((darkness, 0.3), (ink, 0.5)):
        for dot in range(0, right - left, 6):
            layer[top, left + dot : left + dot + 2] = value
            layer[bottom, left + dot : left + dot + 2] = value
        for dot in range(0, bottom - top, 6):
            layer[top + dot : top + dot + 2, left] = value
            layer[top + dot : top + dot + 2, right] = value
    if ticks:
        for column in range(left, right + 1, PERIOD):
            ink[top - 8 : top - 1, column] = 1
            ink[bottom + 2 : bottom + 9, column] = 1
        for row in range(top, bottom + 1, PERIOD):
            ink[row, left - 8 : left - 1] = 1
            ink[row, right + 2 : right + 9] = 1
    return darkness, ink


def test_a_frame_of_faint_dots_is_found_by_its_ticks() -> None:
    darkness, ink = dotted_frame(ticks=True)
    frame = FaintFrameFinder().find(darkness, ink, (0, 0, WIDTH, HEIGHT))
    assert frame is not None
    assert np.abs(frame - CORNERS).max() < 3


def test_faint_lines_without_ticks_make_no_frame() -> None:
    darkness, ink = dotted_frame(ticks=False)
    assert (
        FaintFrameFinder().find(darkness, ink, (0, 0, WIDTH, HEIGHT)) is None
    )
