from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from cadastral_mosaic.frame.detection import FrameDetector
from cadastral_mosaic.frame.faint import FaintFrameFinder
from cadastral_mosaic.geometry import Side

WIDTH, HEIGHT = 1500, 1400
PERIOD = 50  # px between ticks: a section is 25 x 20 of them
LEFT, TOP, RIGHT, BOTTOM = 125, 150, 1375, 1150
CORNERS = np.array(
    [(LEFT, TOP), (RIGHT, TOP), (RIGHT, BOTTOM), (LEFT, BOTTOM)], dtype=float
)
BOUNDS = (0, 0, WIDTH, HEIGHT)


@dataclass
class Drawing:
    """A frame of faint dots with its scale bar, and what is changed.

    ``periods``: the tick period of each side (top, right, bottom, left),
    0 for none; ``bottom``: the bottom line moved this far down, its
    ticks gone; ``inner``: a solid line without ticks this far above the
    bottom; ``turn``: degrees the whole sheet is turned.
    """

    periods: list[int] = field(default_factory=lambda: [PERIOD] * 4)
    bottom: int = 0
    inner: int = 0
    turn: float = 0.0


def dotted(drawing: Drawing) -> tuple[np.ndarray, np.ndarray]:
    """Return the darkness and ink of the frame's dots (and inner line)."""
    darkness = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    ink = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    bottom = BOTTOM + drawing.bottom
    for layer, value in ((darkness, 0.3), (ink, 0.5)):
        for dot in range(0, RIGHT - LEFT, 6):
            layer[TOP, LEFT + dot : LEFT + dot + 2] = value
            layer[bottom, LEFT + dot : LEFT + dot + 2] = value
        for dot in range(0, bottom - TOP, 6):
            layer[TOP + dot : TOP + dot + 2, LEFT] = value
            layer[TOP + dot : TOP + dot + 2, RIGHT] = value
        if drawing.inner:
            layer[BOTTOM - drawing.inner, LEFT : RIGHT + 1] = 2 * value
    return darkness, ink


def ticked(ink: np.ndarray, drawing: Drawing) -> None:
    """Draw the ticks just outside each side with a period; in place."""
    top, right, bottom, left = drawing.periods
    if drawing.bottom:
        bottom = 0
    for period, row in ((top, TOP - 8), (bottom, BOTTOM + 2)):
        for column in range(LEFT, RIGHT + 1, period) if period else ():
            ink[row : row + 7, column] = 1
    for period, column in ((left, LEFT - 8), (right, RIGHT + 2)):
        for row in range(TOP, BOTTOM + 1, period) if period else ():
            ink[row, column : column + 7] = 1


def drawn(drawing: Drawing) -> tuple[np.ndarray, np.ndarray]:
    """Return the darkness and ink of a drawing, turned if asked."""
    darkness, ink = dotted(drawing)
    ticked(ink, drawing)
    if drawing.turn:
        darkness = ndimage.rotate(darkness, drawing.turn, reshape=False)
        ink = ndimage.rotate(ink, drawing.turn, reshape=False, order=1)
    return darkness, ink


def found(drawing: Drawing) -> np.ndarray | None:
    darkness, ink = drawn(drawing)
    return FaintFrameFinder().find(darkness, ink, BOUNDS)


def test_a_frame_of_faint_dots_is_found_by_its_ticks() -> None:
    frame = found(Drawing())
    assert frame is not None
    assert np.abs(frame - CORNERS).max() < 3


def test_faint_lines_without_ticks_make_no_frame() -> None:
    assert found(Drawing(periods=[0, 0, 0, 0])) is None


def test_a_fourth_side_off_the_section_makes_no_frame() -> None:
    # The bottom line 40 px too low, without ticks: three sides agree,
    # but the sides down are 0.8 ticks longer than a section's.
    assert found(Drawing(bottom=40)) is None


def test_a_stronger_line_of_the_map_does_not_replace_the_frame() -> None:
    frame = found(Drawing(inner=120))  # the map's edge above the bottom
    assert frame is not None
    assert np.abs(frame - CORNERS).max() < 3


def test_a_turned_frame_is_found_turned() -> None:
    frame = found(Drawing(turn=0.5))
    assert frame is not None
    top = frame[1] - frame[0]
    turn = np.degrees(np.arctan2(top[1], top[0]))
    assert abs(abs(turn) - 0.5) < 0.15


def test_ticks_of_different_periods_make_no_frame() -> None:
    assert found(Drawing(periods=[PERIOD, 70, PERIOD, 70])) is None


def test_a_rule_a_tick_below_the_frame_is_left_for_the_frame() -> None:
    # A whole section's frame (25 x 20 ticks) with a signature rule one
    # tick below it, taken for the bottom: the bottom moves back up.
    ink = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    ink[TOP, LEFT : RIGHT + 1] = ink[BOTTOM, LEFT : RIGHT + 1] = 1
    ink[TOP : BOTTOM + 1, LEFT] = ink[TOP : BOTTOM + 1, RIGHT] = 1
    ink[BOTTOM + PERIOD, LEFT : RIGHT + 1] = 1  # the signatures' rule
    ticked(ink, Drawing())
    taken = CORNERS.copy()
    taken[2:, 1] += PERIOD
    found = FrameDetector()._section_inside(ink, taken, set())
    assert found is not None
    frame, side, distance = found
    assert side == Side.BOTTOM
    assert abs(distance - PERIOD) <= 2
    assert np.abs(frame - CORNERS).max() <= 2


def test_a_whole_section_frame_keeps_its_sides() -> None:
    ink = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    ink[TOP, LEFT : RIGHT + 1] = ink[BOTTOM, LEFT : RIGHT + 1] = 1
    ink[TOP : BOTTOM + 1, LEFT] = ink[TOP : BOTTOM + 1, RIGHT] = 1
    ticked(ink, Drawing())
    assert FrameDetector()._section_inside(ink, CORNERS, set()) is None
