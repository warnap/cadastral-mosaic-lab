from pathlib import Path

from cadastral_mosaic.frame.batch import detect_file
from cadastral_mosaic.frame.detection import FrameStatus


def test_an_unreadable_scan_returns_its_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not a picture")
    summary = detect_file(str(path), "scan 1", figures=False)
    assert summary.status == FrameStatus.ERROR
    assert summary.error is not None
