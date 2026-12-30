import pytest

from cadastral_mosaic.pipeline import ArchivePipeline, ArchiveRun


def test_an_archive_without_maps_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="empty: no map frame"):
        ArchivePipeline().straighten(ArchiveRun("empty", [], []))
