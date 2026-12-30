import zipfile
from pathlib import Path

import pytest

from cadastral_mosaic import workdir


def test_unpacking_touches_no_other_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scans = tmp_path / "scans"
    monkeypatch.setattr(workdir, "WORKDIR", tmp_path)
    monkeypatch.setattr(workdir, "SCANS", scans)
    kept = scans / "abc.partial"
    kept.mkdir(parents=True)
    (kept / "kept.txt").write_text("kept")
    names = ["abc.1", "abc.2"]
    for name in names:
        with zipfile.ZipFile(tmp_path / f"{name}.zip", "w") as files:
            files.writestr("scan.jpg", name)
    for name in names:
        assert (workdir.unpack(name) / "scan.jpg").read_text() == name
    assert (kept / "kept.txt").read_text() == "kept"
    assert sorted(path.name for path in scans.iterdir()) == [
        "abc.1",
        "abc.2",
        "abc.partial",
    ]
