from cadastral_mosaic.layout.files import layout_cell, roman, section_cell


def test_explicit_layout_cell() -> None:
    assert layout_cell({"cell": [1.5, 2]}) == (1.5, 2.0)


def test_section_layout_cell_with_shift() -> None:
    column, row = section_cell("XXVI 20 df")
    item = {"section": "XXVI 20 df", "shift": [0.5, -0.5]}
    assert layout_cell(item) == (column + 0.5, row - 0.5)


def test_roman_numerals() -> None:
    assert [roman(numeral) for numeral in ("IV", "XXVI", "XL")] == [4, 26, 40]
