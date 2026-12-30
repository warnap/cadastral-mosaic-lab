import pytest

from cadastral_mosaic.geometry import Corner, Side
from cadastral_mosaic.labels import label, parse
from cadastral_mosaic.layout.strips import FlapSide
from cadastral_mosaic.matching import SeamDirection


def test_sides_know_their_neighbours() -> None:
    assert Side.TOP.opposite == Side.BOTTOM
    assert Side.LEFT.corners == (3, 0)
    assert Side.RIGHT.is_far and not Side.RIGHT.is_horizontal
    assert Corner.BOTTOM_RIGHT.sides == (Side.BOTTOM, Side.RIGHT)


def test_seams_and_flaps_name_the_sides_that_meet() -> None:
    assert SeamDirection.BELOW.sides == (Side.BOTTOM, Side.TOP)
    assert FlapSide.ABOVE.sheet_side == Side.TOP


def test_labels_are_the_only_text_of_an_enum() -> None:
    assert label(Corner.TOP_LEFT) == "top left"
    assert parse(FlapSide, "left of") is FlapSide.LEFT_OF
    text: object = "top"
    assert text != Side.TOP  # members are never text


def test_a_wrong_label_from_a_file_is_refused() -> None:
    with pytest.raises(ValueError, match="sideways"):
        parse(SeamDirection, "sideways")
    with pytest.raises(ValueError, match="beside"):
        parse(FlapSide, "beside")
