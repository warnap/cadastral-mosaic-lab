import numpy as np

from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.paper import Levelling, PaperLeveller

INK = (60, 55, 50)
GREEN = (120, 170, 110)


def scan_of(darker_right: float = 0.0, field: bool = False) -> np.ndarray:
    """Return a small scan: black background, yellowed paper, ink lines.

    The paper darkens towards the right by ``darker_right`` (a share);
    ``field`` paints a green field in the middle.
    """
    height, width = 400, 600
    scan = np.full((height, width, 3), 10, dtype=np.uint8)
    columns = np.linspace(0, 1, width - 80)
    shade = 1 - darker_right * columns
    paper = np.array([215, 200, 165], dtype=float)
    scan[40:-40, 40:-40] = (paper * shade[None, :, None]).astype(np.uint8)
    scan[100:-100:40, 60:-60] = INK  # ruled lines across the sheet
    if field:
        scan[150:250, 250:350] = GREEN
    return scan


def levelled(scan: np.ndarray, levelling: Levelling) -> np.ndarray:
    """Return a scan (0-1) levelled by its own paper model."""
    leveller = PaperLeveller()
    model = leveller.model(scan)
    rows, columns = np.mgrid[0 : scan.shape[0], 0 : scan.shape[1]]
    grid = np.stack([rows, columns]).astype(float)
    return leveller.level(scan / 255, model.at(grid, levelling), model.colour)


def test_paper_darkening_across_a_sheet_is_levelled() -> None:
    scan = scan_of(darker_right=0.1)
    paper = (slice(70, 90), slice(60, -60))  # between the ruled lines
    before = (scan / 255)[paper].mean(axis=(0, 2))
    after = levelled(scan, Levelling.LOCAL)[paper].mean(axis=(0, 2))
    once = levelled(scan, Levelling.GLOBAL)[paper].mean(axis=(0, 2))
    assert np.ptp(before) > 0.06
    assert np.ptp(after) < 0.3 * np.ptp(before)  # evenly white ...
    assert np.ptp(once) > 0.5 * np.ptp(before)  # ... which one colour isn't
    assert after.mean() > DEFAULT.colour.paper_white - 0.05


def test_ink_and_a_field_keep_their_colour_on_the_paper() -> None:
    scan = scan_of(darker_right=0.25, field=True)
    result = levelled(scan, Levelling.LOCAL)
    ink = result[140, 100:500].mean(axis=0)
    field = result[180:220, 280:320].mean(axis=(0, 1))
    assert ink.max() < 0.45  # the lines stay dark
    assert field[1] > field[0] + 0.1 and field[1] > field[2] + 0.1  # green
    leveller = PaperLeveller()
    rgb, _ = leveller.preparer.work_copy(scan)
    sheet = leveller.preparer.sheet(rgb)
    mask = leveller.mask(
        rgb,
        leveller.preparer.inner(sheet),
        leveller.preparer.paper_colour(rgb, sheet),
    )
    assert not mask[150:250, 250:350].any()  # the field is no paper


def test_without_paper_nearby_the_scan_paper_colour_is_used() -> None:
    leveller = PaperLeveller()
    rgb = np.full((50, 80, 3), 0.4, dtype=np.float32)
    colour = np.array([0.8, 0.75, 0.6], dtype=np.float32)
    local = leveller.local(rgb, np.zeros((50, 80), dtype=bool), colour)
    assert np.allclose(local, colour)


def test_the_gain_stays_near_the_scan_white_balance() -> None:
    leveller = PaperLeveller()
    colour = np.full((2, 2, 3), 0.1, dtype=np.float32)
    paper = np.full((2, 2, 3), 0.01, dtype=np.float32)  # far too dark
    scan_paper = np.full(3, 0.8, dtype=np.float32)
    result = leveller.level(colour, paper, scan_paper)
    balance = DEFAULT.colour.paper_white / 0.8
    assert np.allclose(result, 0.1 * balance * DEFAULT.paper.max_gain)


def test_a_large_pale_field_is_no_paper_and_stays_coloured() -> None:
    scan = scan_of()
    # Pale green, wider than the paper around a pixel, more than the rest.
    scan[60:340, 150:450] = (190, 205, 170)
    leveller = PaperLeveller()
    rgb, _ = leveller.preparer.work_copy(scan)
    sheet = leveller.preparer.sheet(rgb)
    paper = leveller.preparer.paper_colour(rgb, sheet)
    mask = leveller.mask(rgb, leveller.preparer.inner(sheet), paper)
    assert mask[80:320, 170:430].mean() < 0.05
    field = levelled(scan, Levelling.LOCAL)[150:250, 250:350]
    red, green, _ = field.mean(axis=(0, 1))
    assert green > red + 0.05  # still green, not bleached to white


def test_a_neutral_wash_is_no_paper_and_keeps_its_shade() -> None:
    scan = scan_of()
    scan[100:300, 200:400] = (172, 160, 132)  # grey-brown woods
    field = levelled(scan, Levelling.LOCAL)[150:250, 250:350]
    assert field.mean() < 0.85  # not bleached towards white paper


def test_only_the_paper_inside_the_frame_counts() -> None:
    scan = scan_of()
    scan[40:-40, 40:-40] = (235, 225, 200)  # a cleaner, lighter margin
    scan[100:300, 140:460] = (200, 185, 150)  # the map's own paper
    # The frame line lies on the map's paper, a few px in from the margin.
    frame = np.array([(145, 105), (455, 105), (455, 295), (145, 295)], float)
    leveller = PaperLeveller()
    model = leveller.model(scan, frame)
    assert np.allclose(model.colour * 255, (200, 185, 150), atol=4)
    assert np.allclose(
        leveller.scan_paper(scan) * 255, (235, 225, 200), atol=4
    )


def test_woods_covering_more_than_the_paper_do_not_set_its_colour() -> None:
    scan = scan_of()
    scan[60:340, 120:480] = (150, 135, 110)  # grey-brown, most of the sheet
    leveller = PaperLeveller()
    assert np.allclose(
        leveller.scan_paper(scan) * 255, (215, 200, 165), atol=6
    )
