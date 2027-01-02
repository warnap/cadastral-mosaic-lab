import numpy as np

from cadastral_mosaic.benchmark import (
    ArchiveScore,
    corner_errors,
    gap_between,
    table,
    totals,
)
from cadastral_mosaic.edge_report import why_unplaced
from cadastral_mosaic.frame.detection import FrameStatus, FrameSummary
from cadastral_mosaic.layout.files import Layout

FRAME = np.array([(10.0, 10.0), (110.0, 10.0), (110.0, 90.0), (10.0, 90.0)])


def test_neighbour_pairs_follow_the_sections() -> None:
    layout = Layout(
        "Village",
        "Village",
        [
            {"scan": 1, "cell": [0, 0]},
            {"scan": 2, "cell": [1, 0]},  # right of 1
            {"scan": 3, "cell": [0, 1]},  # below 1
            {"scan": 4, "cell": [1.5, 1.5]},  # touches none
        ],
    )
    assert layout.neighbour_pairs() == {frozenset({1, 2}), frozenset({1, 3})}


def test_corner_error_is_the_worst_corner() -> None:
    found = FRAME + np.array([(0, 0), (3, 4), (0, 0), (0, 0)])
    summaries = {
        1: FrameSummary("scan 1", frame=found),
        2: FrameSummary("scan 2", status=FrameStatus.NO_FRAME),
    }
    errors = corner_errors({1: FRAME, 2: FRAME, 3: FRAME}, summaries)
    assert errors == {1: 5.0, 2: None, 3: None}


def test_an_unplaced_scan_says_why() -> None:
    assert "no frame" in why_unplaced(
        FrameSummary("scan 7", status=FrameStatus.NO_FRAME, reason="no lines")
    )
    assert why_unplaced(None) == "not in the archive"


def test_scores_add_up_over_archives() -> None:
    scores = [
        ArchiveScore(
            "A",
            "a",
            10,
            {FrameStatus.OK: 2},
            2,
            2,
            1,
            1,
            joined_seams=1,
            corner_errors={1: 4.0},
        ),
        ArchiveScore(
            "B",
            "b",
            20,
            {FrameStatus.AMBIGUOUS: 1},
            3,
            2,
            2,
            1,
            joined_seams=1,
            wrong_seams=["grid 2-3 right: layout says +1.00, -0.50"],
            corner_errors={2: None},
        ),
    ]
    summed = totals(scores)
    assert summed["placed"] == "4/5"
    assert summed["neighbour pairs"] == "2/3"
    assert summed["seams agreeing"] == "2/3"
    assert summed["reference frames (measured/undetected)"] == "1/1"
    assert summed["frames"] == {"ok": 2, "ambiguous": 1}
    assert "B" in table(scores)


def test_the_gap_between_neighbours_is_measured_where_they_meet() -> None:
    left = ((0, 0), (1200, 1200))  # a strip 0.8 of a sheet wide
    assert gap_between(left, ((1200, 0), (1500, 1200)), 0) == 0
    assert gap_between(left, ((1500, 0), (1500, 1200)), 0) == 300
    assert gap_between(left, ((1100, 0), (1500, 1200)), 0) == -100
    assert gap_between(left, ((0, 1210), (1500, 1200)), 1) == 10
