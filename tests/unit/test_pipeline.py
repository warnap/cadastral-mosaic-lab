import pytest

from cadastral_mosaic.matching import SeamDirection
from cadastral_mosaic.pipeline import ArchivePipeline, ArchiveRun


def test_an_archive_without_maps_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="empty: no map frame"):
        ArchivePipeline().straighten(ArchiveRun("empty", [], []))


def test_boxes_side_by_side_meet_on_a_line_down() -> None:
    first, second = (0, 0, 100, 80), (102, 10, 200, 120)
    where = ArchivePipeline._touching(first, second, reach=5)
    assert where is SeamDirection.RIGHT
    start, stop = ArchivePipeline._meeting(first, second, where)
    assert start == (101, 10) and stop == (101, 80)


def test_boxes_one_below_the_other_meet_on_a_line_across() -> None:
    first, second = (0, 0, 100, 80), (20, 80, 150, 160)
    assert ArchivePipeline._touching(first, second, reach=5) is (
        SeamDirection.BELOW
    )
    assert ArchivePipeline._meeting(first, second, SeamDirection.BELOW) == (
        (20, 80),
        (100, 80),
    )


def test_boxes_apart_or_meeting_at_a_corner_do_not_touch() -> None:
    first = (0, 0, 100, 80)
    assert ArchivePipeline._touching(first, (120, 0, 200, 80), 5) is None
    assert ArchivePipeline._touching(first, (100, 80, 200, 160), 5) is None
