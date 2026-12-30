"""Local working directory: map archives in, unpacked scans and results out.

``workdir/`` at the repository root holds the ZIP archives of scans
(``workdir/<name>.zip``) and layout files (``workdir/layouts/``); each
archive is unpacked once into ``workdir/scans/<name>/`` and generated
files go to ``workdir/outputs/``. Set ``CADASTRAL_MOSAIC_WORKDIR`` to use
another folder. Nothing in it but its README is kept in Git.
"""

import os
import shutil
import tempfile
import zipfile
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
WORKDIR = Path(
    os.environ.get("CADASTRAL_MOSAIC_WORKDIR", PACKAGE.parents[1] / "workdir")
)
SCANS = WORKDIR / "scans"
LAYOUTS = WORKDIR / "layouts"
OUTPUTS = WORKDIR / "outputs"


def archives() -> list[str]:
    """Return the names of the ZIP archives in the working directory."""
    return sorted(path.stem for path in WORKDIR.glob("*.zip"))


def unpack(name: str) -> Path:
    """Unpack an archive; again when it is newer than its folder."""
    target, archive = SCANS / name, WORKDIR / f"{name}.zip"
    if not archive.is_file():
        if target.is_dir():
            return target
        raise FileNotFoundError(f"no archive {archive} and no {target}")
    stale = (
        target.is_dir() and archive.stat().st_mtime > target.stat().st_mtime
    )
    if not target.is_dir() or stale:
        # A fresh folder of its own, so no other archive's is touched.
        SCANS.mkdir(parents=True, exist_ok=True)
        partial = Path(tempfile.mkdtemp(prefix=f".{name}.", dir=SCANS))
        try:
            with zipfile.ZipFile(archive) as files:
                files.extractall(partial)
        except BaseException:
            shutil.rmtree(partial, ignore_errors=True)
            raise
        shutil.rmtree(target, ignore_errors=True)
        partial.rename(target)
    return target


def number(path: Path) -> int:
    """Return the scan number in an archival file name."""
    return int(path.stem.split("_")[-2])
