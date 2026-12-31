"""Frame detection on synthetic scans."""

import itertools
import math
from dataclasses import dataclass

import numpy as np
import pytest
from PIL import Image, ImageDraw

from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.frame.detection import (
    FrameDetector,
    FrameResult,
    FrameStatus,
    SideSource,
)
from cadastral_mosaic.geometry import Line, Side
from cadastral_mosaic.ink.extraction import InkExtractor
from cadastral_mosaic.plotting import FramePlots
from cadastral_mosaic.scan import ScanPreparer

PAPER = (205, 195, 172)
INK = (60, 60, 60)
GREEN = (150, 200, 160)


Point = tuple[float, float]


def place(
    points: list[Point],
    angle: float = 0.0,
    centre: Point = (0.0, 0.0),
    perspective: float = 0.0,
) -> list[Point]:
    """Rotate points about a centre; perspective narrows the top."""
    centre_x, centre_y = centre
    radians = math.radians(angle)
    placed = []
    for column, row in points:
        if perspective:
            share = 1 - perspective * (1 - (row - centre_y) / centre_y) / 2
            column = centre_x + (column - centre_x) * share
        across, down = column - centre_x, row - centre_y
        placed.append(
            (
                centre_x
                + across * math.cos(radians)
                - down * math.sin(radians),
                centre_y
                + across * math.sin(radians)
                + down * math.cos(radians),
            )
        )
    return placed


@dataclass(frozen=True)
class Drawing:
    """How a synthetic scan is drawn (see synthetic_scan).

    ``missing`` names sides without a line ("t" a flap's top);
    ``top_gap`` (share), ``dashed_top`` and ``bow`` (px) change the top
    line; ``open_corners`` (px) stops the lines short of the corners;
    ``tick_period`` draws a scale bar, ``overshoot`` parcel lines beyond
    the left side, ``lettering`` words above the frame.
    """

    width: int = 1600
    height: int = 1200
    angle: float = 0.0
    perspective: float = 0.0
    missing: str = ""
    lettering: bool = False
    top_gap: float = 0.0
    open_corners: float = 0.0
    dashed_top: bool = False
    bow: float = 0.0
    tick_period: float = 0.0
    overshoot: float = 0.0

    def outlines(self) -> tuple[list[Point], list[Point], list[Point]]:
        """Return the sheet, the frame and the green field, as placed."""
        width, height = self.width, self.height
        margin_x, margin_y = width * 0.06, height * 0.06
        frame_x, frame_y = width * 0.12, height * 0.12
        sheet = [
            (margin_x, margin_y),
            (width - margin_x, margin_y),
            (width - margin_x, height - margin_y),
            (margin_x, height - margin_y),
        ]
        frame = [
            (frame_x, frame_y),
            (width - frame_x, frame_y),
            (width - frame_x, height - frame_y),
            (frame_x, height - frame_y),
        ]
        if "t" in self.missing:  # a flap: its map runs to the paper's edge
            frame[0], frame[1] = (
                (frame_x, margin_y),
                (width - frame_x, margin_y),
            )
        field = [(0.3, 0.35), (0.7, 0.3), (0.65, 0.7), (0.35, 0.65)]
        field = [(width * across, height * down) for across, down in field]
        centre = (width / 2, height / 2)
        return (
            place(sheet, self.angle, centre, self.perspective),
            place(frame, self.angle, centre, self.perspective),
            place(field, self.angle, centre, self.perspective),
        )

    def pieces(
        self, side: str, start: np.ndarray, stop: np.ndarray
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return the pieces of one side's frame line."""
        length = np.linalg.norm(stop - start)
        step = (stop - start) / length
        if side == "t" and self.top_gap:  # a stretch without ink
            middle = (start + stop) / 2
            half = self.top_gap * length / 2
            return [
                (start, middle - half * step),
                (middle + half * step, stop),
            ]
        if side == "t" and self.dashed_top:  # dashes too short for Hough
            return [
                (start + along * step, start + min(along + 30, length) * step)
                for along in np.arange(0, length, 40)
            ]
        if side == "t" and self.bow:  # old paper: the top sags
            shares = np.linspace(0, 1, 60)
            curve = start + shares[:, None] * (stop - start)
            curve[:, 1] += self.bow * 4 * shares * (1 - shares)
            return list(itertools.pairwise(curve))
        return [(start, stop)]

    def draw_frame(
        self, draw: ImageDraw.ImageDraw, frame: list[Point]
    ) -> None:
        """Draw the frame's sides and, if asked, the scale bar's ticks."""
        sides = {"t": (0, 1), "r": (1, 2), "b": (2, 3), "l": (3, 0)}
        for side, (first, second) in sides.items():
            if side in self.missing:
                continue
            start, stop = np.array(frame[first]), np.array(frame[second])
            length = np.linalg.norm(stop - start)
            step = (stop - start) / length
            start = start + self.open_corners * step
            stop = stop - self.open_corners * step
            for piece_start, piece_stop in self.pieces(side, start, stop):
                draw.line(
                    [tuple(piece_start), tuple(piece_stop)], fill=INK, width=3
                )
            if self.tick_period:  # the scale bar: ticks just outside
                outwards = np.array([step[1], -step[0]])  # clockwise frame
                for along in np.arange(
                    self.tick_period, length, self.tick_period
                ):
                    base = start + along * step
                    tip = base + 12 * outwards
                    draw.line([tuple(base), tuple(tip)], fill=INK, width=2)

    def draw_beyond(self, draw: ImageDraw.ImageDraw) -> None:
        """Draw what lies beyond the frame: parcel lines, lettering."""
        frame_x, frame_y = self.width * 0.12, self.height * 0.12
        if self.overshoot:  # parcel lines drawn a little beyond the left
            beyond = frame_x - self.overshoot
            rows = np.arange(frame_y + 20, self.height - frame_y - 20, 9.0)
            for row in rows:
                draw.line([(beyond, row), (frame_x + 30, row - 60)], fill=INK)
            for row in (frame_y, self.height - frame_y):  # run on past
                draw.line(
                    [(beyond - 4, row), (frame_x, row)], fill=INK, width=3
                )
        if self.lettering:  # short words just outside the top
            for word_index in range(6):
                left = (
                    frame_x + 60 + word_index * (self.width - 2 * frame_x) / 7
                )
                draw.rectangle(
                    [(left, frame_y - 28), (left + 90, frame_y - 10)], fill=INK
                )


def synthetic_scan(
    drawing: Drawing | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Black scanner background, paper, a drawn frame with a green field.

    Return the image and the frame's corners (clockwise from top left).
    """
    drawing = drawing or Drawing()
    width, height = drawing.width, drawing.height
    image = Image.new("RGB", (width, height), (10, 10, 10))
    draw = ImageDraw.Draw(image)
    sheet, frame, field = drawing.outlines()
    draw.polygon(sheet, fill=PAPER)
    draw.polygon(field, fill=GREEN)
    drawing.draw_frame(draw, frame)
    drawing.draw_beyond(draw)
    noise = np.random.default_rng(0).integers(-4, 5, (height, width, 3))
    pixels = np.clip(np.asarray(image).astype(int) + noise, 0, 255)
    return pixels.astype(np.uint8), np.array(frame)


def detect(image: np.ndarray) -> FrameResult:
    """Run frame detection with the default configuration."""
    return FrameDetector().detect(image)


def corner_error(result: FrameResult, expected: np.ndarray) -> float:
    """Return the largest distance of a found corner from the drawn one."""
    found = np.asarray(result.frame)
    return float(np.max(np.linalg.norm(found - expected, axis=1)))


def test_an_upright_frame_is_found() -> None:
    image, frame = synthetic_scan()
    result = detect(image)
    assert result.status == FrameStatus.OK
    assert corner_error(result, frame) < 6


def test_a_frame_rotated_beyond_two_degrees_is_found() -> None:
    image, frame = synthetic_scan(Drawing(angle=6))
    result = detect(image)
    assert result.status == FrameStatus.OK
    assert corner_error(result, frame) < 8


def test_each_side_keeps_its_own_direction_under_perspective() -> None:
    image, frame = synthetic_scan(Drawing(perspective=0.06))
    result = detect(image)
    assert result.status == FrameStatus.OK
    assert corner_error(result, frame) < 8


def test_lettering_outside_the_frame_does_not_move_it() -> None:
    image, frame = synthetic_scan(Drawing(lettering=True))
    result = detect(image)
    assert result.status == FrameStatus.OK
    assert corner_error(result, frame) < 6


def test_a_flap_without_a_top_line_is_only_a_proposal() -> None:
    image, frame = synthetic_scan(Drawing(missing="t"))
    result = detect(image)
    assert result.status == FrameStatus.AMBIGUOUS
    assert result.how[Side.TOP] == SideSource.EDGE
    assert result.confidence == 0
    assert result.line_confidence is not None
    assert result.line_confidence > 0.5
    bottom = np.asarray(result.frame)[2:]
    assert np.max(np.linalg.norm(bottom - frame[2:], axis=1)) < 6


def test_a_narrow_strip_uses_lengths_of_its_own_size() -> None:
    image, frame = synthetic_scan(Drawing(width=1800, height=420))
    result = detect(image)
    assert result.status == FrameStatus.OK
    assert corner_error(result, frame) < 6


def test_a_rejected_frame_is_never_cut_out() -> None:
    image = np.full((900, 1200, 3), 10, dtype=np.uint8)
    image[60:840, 60:1140] = PAPER
    image[300:303, 200:400] = INK  # a short stroke, no frame
    result = detect(image)
    assert result.status == FrameStatus.NO_FRAME
    assert result.frame is None
    assert not result.shown[450, 600] or result.kept.sum() == 0


def test_a_white_page_is_skipped() -> None:
    image = np.full((900, 1200, 3), 250, dtype=np.uint8)
    image[100:140, 200:700] = 20  # lettering
    with pytest.raises(ValueError, match="white page"):
        detect(image)


def test_old_paper_on_black_is_not_a_white_page() -> None:
    image, _ = synthetic_scan()
    assert not ScanPreparer().is_white_page(image)


def test_a_side_with_a_long_stretch_without_ink_is_reported() -> None:
    image, _ = synthetic_scan(Drawing(top_gap=0.35))
    result = detect(image)
    assert result.status == FrameStatus.AMBIGUOUS
    assert "side top" in result.reason
    assert result.ink_check is not None
    assert result.ink_check.sides[Side.TOP].gap > DEFAULT.ink_check.max_gap


def test_corners_where_the_lines_do_not_meet_are_reported() -> None:
    image, _ = synthetic_scan(Drawing(open_corners=60))
    result = detect(image)
    assert result.status == FrameStatus.AMBIGUOUS
    assert "corner" in result.reason
    assert result.ink_check is not None
    assert max(result.ink_check.corners.values()) < (
        DEFAULT.ink_check.min_corner_ink
    )


def test_a_well_drawn_frame_passes_the_ink_check() -> None:
    image, _ = synthetic_scan()
    check = detect(image).ink_check
    assert check is not None
    assert not check.problems
    assert min(side.support for side in check.sides.values()) > 0.9
    assert min(check.corners.values()) > 0.9


def test_a_side_hough_misses_is_found_in_the_ink() -> None:
    image, frame = synthetic_scan(Drawing(dashed_top=True))
    result = detect(image)
    assert result.how[Side.TOP] == SideSource.INK
    assert result.status == FrameStatus.OK
    assert corner_error(result, frame) < 6


def test_a_flap_side_without_ink_stays_on_the_edge() -> None:
    image, _ = synthetic_scan(Drawing(missing="t"))
    assert detect(image).how[Side.TOP] == SideSource.EDGE


def test_every_stage_is_drawn_at_the_working_size() -> None:
    image, _ = synthetic_scan()
    steps = FramePlots().stages(image)
    assert len(steps) == 18
    assert {step[1].shape[:2] for step in steps} == {image.shape[:2]}
    images = {name: data for name, data, _ in steps}
    counted = images["ink f. counted as ink"]
    assert counted[int(0.12 * 1200), 800]  # the drawn frame's top line


def test_the_frame_line_is_the_dip_across_a_side_at_a_corner() -> None:
    image, frame = synthetic_scan()
    paper = np.array(PAPER, dtype=float)
    lightness = 1 - InkExtractor().darkness(image, paper)
    plots = FramePlots()
    for corner in range(4):
        for neighbour in ((corner - 1) % 4, (corner + 1) % 4):
            distance, values = plots.corner_profile(
                lightness, frame.astype(float), corner, neighbour
            )
            assert abs(distance[values.argmin()]) <= 2


def test_a_bowed_side_is_followed_along_its_length() -> None:
    image, frame = synthetic_scan(Drawing(bow=10))
    result = detect(image)
    assert result.edges is not None
    top = np.asarray(result.edges[Side.TOP])
    middle = top[len(top) // 2]
    assert abs(middle[1] - (frame[0][1] + 10)) < 2  # sags 10 px
    assert abs(top[0][1] - frame[0][1]) < 3  # the corners stay put
    assert abs(top[-1][1] - frame[1][1]) < 3


def test_the_scale_bar_period_is_measured_on_every_side() -> None:
    image, frame = synthetic_scan(Drawing(tick_period=60))
    result = detect(image)
    assert set(result.ticks) == set(Side)
    assert result.tick_period is not None
    assert abs(result.tick_period - 60) < 0.6
    width = np.linalg.norm(frame[1] - frame[0])
    assert abs(result.summary("scan").ticks_across - width / 60) < 0.2


def test_a_frame_without_a_scale_bar_has_no_period() -> None:
    image, _ = synthetic_scan()
    assert detect(image).tick_period is None


@pytest.mark.parametrize(("turn", "moves"), [(0.07, True), (0.7, False)])
def test_an_outer_line_must_stay_parallel_to_the_side(
    monkeypatch: pytest.MonkeyPatch, turn: float, moves: bool
) -> None:
    # Parcel lines ending 30 px beyond the left side make a line there; as
    # fitted on the scan it runs parallel (a frame: Wapienne scan 4) or
    # turns away (ragged line ends: Bartne scan 18).
    image, frame = synthetic_scan(Drawing(overshoot=30))
    detector = FrameDetector()
    lines = detector.verifier.lines
    refine = lines.refine_on_scan

    def turned(
        darkness: np.ndarray, line: Line, start: float, stop: float
    ) -> Line:
        fitted = refine(darkness, line, start, stop)
        cosine, sine = (
            math.cos(math.radians(turn)),
            math.sin(math.radians(turn)),
        )
        rotation = np.array([[cosine, -sine], [sine, cosine]])
        return Line(fitted.point, rotation @ fitted.direction)

    monkeypatch.setattr(lines, "refine_on_scan", turned)
    result = detector.detect(image)
    assert (Side.LEFT in result.moved) is moves
    if not moves:
        assert corner_error(result, frame) < 6
