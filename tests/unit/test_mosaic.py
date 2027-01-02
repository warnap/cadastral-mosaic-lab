"""Joining fragments by their ink, on synthetic fragments."""

import numpy as np
import pytest

from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.content import MapContent, VillageArea
from cadastral_mosaic.edge_report import EdgeReporter, MatchMethod, as_scanned
from cadastral_mosaic.fragment import MapFragment, ScaleMatcher
from cadastral_mosaic.frame.detection import FrameStatus
from cadastral_mosaic.geometry import Side
from cadastral_mosaic.layout.grid import ConnectionGrid
from cadastral_mosaic.layout.strips import StripPlacer
from cadastral_mosaic.matching import (
    EdgeMatcher,
    Seam,
    SeamDirection,
    SeamKind,
)
from cadastral_mosaic.warping import coons_grid

WIDTH, HEIGHT = 600, 480
MIN_CROSSINGS = DEFAULT.matching.min_crossings


def ink_map(
    seed: int = 1, height: int = HEIGHT, lines: int = 40
) -> np.ndarray:
    """Return the ink of a map two fragments wide: oblique lines."""
    generator = np.random.default_rng(seed)
    ink = np.zeros((height, 2 * WIDTH), dtype=np.float32)
    rows, columns = np.mgrid[:height, : 2 * WIDTH]
    for _ in range(lines):
        angle = generator.uniform(0.2, 1.3)
        offset = generator.uniform(-2 * WIDTH, 2 * WIDTH)
        distance = np.abs(
            np.cos(angle) * columns - np.sin(angle) * rows - offset
        )
        ink[distance < 1.5] = 1
    return ink


def fragment(number: int, ink: np.ndarray) -> MapFragment:
    """Return a straightened fragment made of a piece of the ink."""
    colour = np.dstack([1 - ink] * 3)
    return MapFragment(number, FrameStatus.OK, colour, ink).measured()


def test_crossings_line_up_two_neighbours() -> None:
    ink = ink_map()
    left = fragment(1, ink[:, :WIDTH].copy())
    right = fragment(2, ink[:, WIDTH:].copy())
    shift, matched = EdgeMatcher().refine_shift(
        left.edges[Side.RIGHT].crossings,
        right.edges[Side.LEFT].crossings,
        HEIGHT,
    )
    assert matched >= MIN_CROSSINGS
    assert abs(shift) <= 2


def test_neighbours_are_joined_side_by_side() -> None:
    ink = ink_map()
    grid = ConnectionGrid(
        [fragment(1, ink[:, :WIDTH]), fragment(2, ink[:, WIDTH:])]
    ).assemble()
    assert len(grid.seams) == 1
    seam = grid.seams[0]
    assert (seam.first, seam.second, seam.where) == (
        (1, 0),
        (2, 0),
        SeamDirection.RIGHT,
    )
    assert seam.crossings >= MIN_CROSSINGS
    assert grid.placed[(2, 0)][0] - grid.placed[(1, 0)][0] == WIDTH
    assert abs(grid.placed[(2, 0)][1] - grid.placed[(1, 0)][1]) <= 2


def test_a_sheet_scanned_upside_down_is_turned_back() -> None:
    ink = ink_map()
    upside_down = np.rot90(ink[:, WIDTH:], 2)
    grid = ConnectionGrid(
        [fragment(1, ink[:, :WIDTH]), fragment(2, upside_down)]
    ).assemble()
    assert set(grid.placed) in ({(1, 0), (2, 2)}, {(1, 2), (2, 0)})
    assert len(grid.seams) == 1


def test_a_sheet_whose_map_lies_off_its_frame_moves_where_it_fits() -> None:
    # Two sheets laid on the grid side by side, on a weak seam; the
    # right one's map lies half a frame higher: its crossings run on only
    # there, far beyond chance, so the pair moves apart by half a frame.
    tall = 1200
    ink = ink_map(height=2 * tall, lines=60)
    laid = {
        (1, 0): fragment(1, ink[tall // 2 : tall // 2 + tall, :WIDTH].copy()),
        (2, 0): fragment(2, ink[:tall, WIDTH:].copy()),
    }
    placed = {(1, 0): (0, 0), (2, 0): (WIDTH, 0)}
    weak = [Seam((1, 0), (2, 0), SeamDirection.RIGHT, 0, 0.3)]
    seams, moved = StripPlacer().reconsider(placed, weak, laid)
    (left_x, left_y), (right_x, right_y) = placed[(1, 0)], placed[(2, 0)]
    assert len(moved) == 1
    assert right_x - left_x == WIDTH
    assert abs(right_y - left_y + tall // 2) <= 2
    assert seams[0].kind == SeamKind.STRIP


def test_a_sheet_on_a_sure_seam_is_not_moved() -> None:
    ink = ink_map()
    laid = {
        (1, 0): fragment(1, ink[:, :WIDTH]),
        (2, 0): fragment(2, ink[:, WIDTH:]),
    }
    placed = {(1, 0): (0, 0), (2, 0): (WIDTH, 0)}
    seams = [Seam((1, 0), (2, 0), SeamDirection.RIGHT, 0, 0.9, chance=5.0)]
    _, moved = StripPlacer().reconsider(placed, seams, laid)
    assert not moved
    assert placed == {(1, 0): (0, 0), (2, 0): (WIDTH, 0)}


def test_a_declared_connection_is_kept_even_against_the_ink() -> None:
    ink = ink_map()
    grid = ConnectionGrid(
        [fragment(1, ink[:, :WIDTH]), fragment(2, ink[:, WIDTH:])]
    )
    grid.connect(
        2, 1, SeamDirection.RIGHT
    )  # by hand: 1 right of 2, not as drawn
    grid.assemble()
    assert grid.placed[(1, 0)][0] - grid.placed[(2, 0)][0] == WIDTH
    (seam,) = grid.seams
    assert seam.declared
    assert (seam.first, seam.second) == ((2, 0), (1, 0))


def test_connecting_a_strip_is_refused() -> None:
    ink = ink_map(3, height=HEIGHT + 120, lines=120)
    sheet = fragment(1, ink[:HEIGHT, :WIDTH].copy())
    strip = fragment(2, ink[HEIGHT:, :WIDTH].copy())
    grid = ConnectionGrid([sheet, strip])
    with pytest.raises(ValueError, match="not a full sheet"):
        grid.connect(1, 2, SeamDirection.BELOW)


def test_a_flap_scanned_sideways_is_turned_and_put_below() -> None:
    ink = ink_map(3, height=HEIGHT + 120, lines=120)
    above = fragment(1, ink[:HEIGHT, :WIDTH].copy())
    flap = ink[HEIGHT:, :WIDTH]  # 120 px high, the sheet's width
    sideways = fragment(2, np.ascontiguousarray(np.rot90(flap, 1)))
    grid = ConnectionGrid([above, sideways]).assemble()
    strip = next(key for key in grid.placed if key[0] == 2)
    assert grid.laid[strip].size == (WIDTH, 120)  # turned back to lie flat
    left, top = grid.placed[strip]
    assert top == grid.placed[(1, 0)][1] + HEIGHT
    assert abs(left - grid.placed[(1, 0)][0]) <= 2


def test_a_seam_without_matching_crossings_keeps_sections_aligned() -> None:
    first = np.array([100.0, 230.0, 380.0])
    second = np.array([160.0, 300.0])
    assert EdgeMatcher().refine_shift(first, second, HEIGHT) == (0, 0)


def test_a_sheet_drawn_only_above_a_grid_line_is_cut_there() -> None:
    ink = ink_map()[:, :WIDTH].copy()
    colour = np.dstack([1 - ink] * 3)
    colour[..., 1] = np.maximum(colour[..., 1] - 0.2, 0)  # green fields
    line = 3 * HEIGHT // 4
    ink[line + 1 :], colour[line + 1 :] = 0, 1  # blank paper below
    ink[line - 1 : line + 2] = 1  # the grid line ending the map
    cut = MapFragment(1, FrameStatus.OK, colour, ink).trimmed()
    assert abs(cut.cut[Side.BOTTOM] - (HEIGHT - line)) <= 3
    assert set(cut.cut) == {Side.BOTTOM}
    full = fragment(2, ink_map()[:, :WIDTH].copy()).trimmed()
    assert not full.cut


def test_only_the_map_is_kept_not_blank_paper_or_lettering() -> None:
    colour = np.ones((1200, 1500, 3), dtype=np.float32)
    colour[200:1000, 300:1200] = (0.6, 0.85, 0.6)  # a green field
    colour[500:700, 600:900] = 1  # a pale parcel inside it
    ink = np.zeros((1200, 1500), dtype=np.float32)
    ink[60:80, 50:500] = 1  # a name written on the blank paper
    colour[60:80, 50:500] = 0.2
    laid = {(1, 0): MapFragment(1, FrameStatus.OK, colour, ink)}
    mask = MapContent().mask({(1, 0): (0, 0)}, laid)
    assert mask[600, 750]  # the parcel inside the field stays
    assert mask[220, 320]
    assert not mask[70, 200]  # lettering on blank paper goes
    assert not mask[1150, 100]


def test_a_bowed_frame_is_straightened_along_its_sides() -> None:
    frame = np.array(
        [(10.0, 20.0), (210.0, 20.0), (210.0, 120.0), (10.0, 120.0)]
    )
    shares = np.linspace(0, 1, 21)
    top = np.column_stack(
        [10 + 200 * shares, 20 + 8 * 4 * shares * (1 - shares)]
    )
    grid = coons_grid(frame, {Side.TOP: top}, 100, 50)  # (row, column)
    assert np.allclose(grid[:, 0, 0], (20, 10))
    assert abs(grid[0, 0, 50] - 28) < 0.5  # the top row follows the sag
    assert abs(grid[0, 49, 50] - (120 - 100 / 50)) < 0.5  # the bottom: not


def village_area_of(
    centre: tuple[int, int], gap: np.ndarray, width: int = 10
) -> VillageArea:
    """Return the village area of a round village, its boundary broken."""
    rows, columns = np.mgrid[:1200, :1500]
    radius = np.hypot(rows - centre[0], columns - centre[1])
    colour = np.ones((1200, 1500, 3), dtype=np.float32)
    colour[radius < 400] = (0.6, 0.85, 0.6)  # the village's fields
    ring = (radius >= 400) & (radius < 400 + width) & ~gap
    colour[ring] = (0.95, 0.55, 0.6)  # the boundary, red, broken
    ink = np.zeros((1200, 1500), dtype=np.float32)
    laid = {(1, 0): MapFragment(1, FrameStatus.OK, colour, ink)}
    placed = {(1, 0): (0, 0)}
    content = MapContent()
    return content.village_area(placed, laid, content.mask(placed, laid))


def test_a_broken_boundary_is_closed_and_cut_on_its_red_line() -> None:
    rows, columns = np.mgrid[:1200, :1500]
    gap = (rows > 900) & (np.abs(columns - 750) < 30)  # 60 px missing
    area = village_area_of((600, 750), gap)
    assert area.bridges  # the gap was bridged
    assert area.closed
    assert area.inside[600, 750]
    assert not area.inside[600, 1155]  # on the red line: erased
    assert not area.inside[100, 100]


def test_a_boundary_stopping_short_of_the_mosaic_edge_closes() -> None:
    rows, _ = np.mgrid[:1200, :1500]
    area = village_area_of((900, 750), rows >= 1197)  # 3 px short
    assert area.closed
    assert area.inside[900, 750]
    assert not area.inside[100, 100]


def test_a_boundary_broken_into_pieces_a_little_apart_closes() -> None:
    # A thin line broken twice by 13 px: wider than the pieces' join,
    # closer than the spurs of one piece; both gaps are bridged.
    rows, columns = np.mgrid[:1200, :1500]
    gap = (np.abs(columns - 750) < 7) & (np.abs(rows - 600) > 300)
    area = village_area_of((600, 750), gap, width=3)
    assert len(area.bridges) == 2
    assert area.closed
    assert not area.inside[100, 100]


def test_a_sheet_scanned_at_another_size_is_scaled() -> None:
    sheet = fragment(1, ink_map()[:, :WIDTH].copy())
    sheet.cut = {Side.BOTTOM: 100}
    smaller = sheet.scaled(0.5)
    assert smaller.size == (WIDTH // 2, HEIGHT // 2)
    assert smaller.cut == {Side.BOTTOM: 50}


def test_a_seam_whose_content_is_off_is_mended_by_bending() -> None:
    ink = ink_map(lines=80)
    right = np.roll(ink[:, WIDTH:], 6, axis=0)  # its content 6 px lower
    grid = ConnectionGrid(
        [fragment(1, ink[:, :WIDTH].copy()), fragment(2, right)]
    )
    grid.placed = {(1, 0): (0, 0), (2, 0): (WIDTH, 0)}
    grid.laid = {fragment.key: fragment for fragment in grid.fragments}
    grid.seams = [
        Seam((1, 0), (2, 0), SeamDirection.RIGHT, 0, 0.5, crossings=10)
    ]
    grid.mend_seams()
    assert grid.seams[0].residual < 2
    (_, left_shift, _), (_, right_shift, _) = (
        grid.bends[(1, 0)] + grid.bends[(2, 0)]
    )
    assert abs(left_shift - 3) < 1.5  # each fragment takes half
    assert abs(right_shift + 3) < 1.5


def test_a_field_colour_running_on_across_a_seam_lines_it_up() -> None:
    colour = np.ones((HEIGHT, 2 * WIDTH, 3), dtype=np.float32)
    colour[100:220] = (0.55, 0.8, 0.55)  # a green field across the seam
    colour[300:380] = (0.95, 0.75, 0.6)  # a pink garden
    ink = np.zeros((HEIGHT, 2 * WIDTH), dtype=np.float32)
    left = MapFragment(
        1, FrameStatus.OK, colour[:, :WIDTH].copy(), ink[:, :WIDTH].copy()
    ).measured()
    right = MapFragment(
        2, FrameStatus.OK, colour[:, WIDTH:].copy(), ink[:, WIDTH:].copy()
    ).measured()
    shift, score, _ = EdgeMatcher().match_colours(
        left.edges[Side.RIGHT].colours, right.edges[Side.LEFT].colours
    )
    assert abs(shift) <= 2
    assert score > 0.5


def test_strips_are_scaled_to_the_scale_most_fragments_share() -> None:
    ink = ink_map()[:, :WIDTH].copy()

    def scaled_fragment(
        number: int, period: float, whole: bool
    ) -> MapFragment:
        found = fragment(number, ink)
        found.tick_period, found.whole_section = period, whole
        return found

    fragments = [
        scaled_fragment(1, 60.0, True),
        scaled_fragment(2, 60.5, True),
        scaled_fragment(3, 50.0, False),  # a strip scanned smaller
        scaled_fragment(4, 54.0, True),  # a whole section off: its frame
    ]
    matched, report = ScaleMatcher().match(fragments)
    assert report.rescaled == {3: pytest.approx(60.25 / 50)}
    assert report.mismatched == [4]
    strip = matched[2]
    assert strip.size == (round(WIDTH * 1.205), round(HEIGHT * 1.205))
    assert strip.tick_period == pytest.approx(60.25)
    assert matched[3] is fragments[3]  # reported, not scaled


def test_every_edge_finds_its_neighbour_and_noise_fits_nowhere() -> None:
    ink = ink_map(lines=80)
    noise = ink_map(seed=7, lines=15)[:, :WIDTH].copy()  # sparse, unrelated
    grid = ConnectionGrid(
        [
            fragment(1, ink[:, :WIDTH].copy()),
            fragment(2, ink[:, WIDTH:].copy()),
            fragment(3, np.rot90(noise, 2).copy()),
        ]
    )
    sides = EdgeReporter().side_matches(grid)
    found = sides[1][Side.RIGHT]
    assert (found.best.partner, found.best.partner_side) == (2, Side.LEFT)
    assert found.best.measure.convincing
    assert found.runner_up is not None and found.runner_up.partner == 3
    assert sides[2][Side.LEFT].best.partner == 1
    assert not any(side.best.measure.convincing for side in sides[3].values())


def test_a_strip_as_long_as_a_side_is_fit_flush_with_it() -> None:
    ink = ink_map(3, height=HEIGHT + 120, lines=120)
    sheet = fragment(1, ink[:HEIGHT, :WIDTH].copy())
    strip = fragment(2, ink[HEIGHT:, :WIDTH].copy())
    reporter = EdgeReporter()
    fits = reporter._flush(sheet.edges[Side.BOTTOM], strip.edges[Side.TOP])
    assert fits and fits[0].method is MatchMethod.FLUSH
    assert fits[0].convincing and abs(fits[0].shift) <= 2


def test_a_side_of_a_turned_fragment_is_named_as_scanned() -> None:
    assert as_scanned(Side.RIGHT, 1) == Side.TOP  # turned once clockwise
    assert as_scanned(Side.LEFT, 2) == Side.RIGHT
