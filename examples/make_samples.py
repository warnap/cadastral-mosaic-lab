"""Cut the small sample images the example notebooks run on.

Needs the archive ``workdir/Bartne.zip`` (not in Git). Writes into
``examples/data/``:

- ``sheet.jpg``: scan 8 at half resolution (frame and line detection);
- ``corner.png``: scan 8 around its top left frame corner, full
  resolution (ink extraction);
- ``edge_left_*`` and ``edge_right_*``: the straightened colour and ink
  along the seam where scan 8 meets scan 6 on its right (matching);
- ``samples.yaml``: where each sample comes from and what it needs
  (paper colour, the scan's longer side).

Run: ``python examples/make_samples.py``
"""

from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from cadastral_mosaic import workdir
from cadastral_mosaic.fragment import MapFragment, median_frame_width
from cadastral_mosaic.frame.detection import FrameDetector
from cadastral_mosaic.workdir import number

DATA = Path(__file__).resolve().parent / "data"
ARCHIVE = "Bartne"
SHEET, NEIGHBOUR = 8, 6  # NEIGHBOUR lies left of SHEET
CORNER_HALF = 450  # px around the frame corner (full resolution)
BAND = 160  # px of a straightened fragment along the seam


def save_ink(ink: np.ndarray, path: Path) -> None:
    """Save an ink layer (0-1) as an 8-bit grey PNG."""
    Image.fromarray(np.round(ink * 255).astype(np.uint8)).save(path)


def save_colour(colour: np.ndarray, path: Path) -> None:
    """Save a colour image (0-1) as a JPEG."""
    pixels = np.round(np.clip(colour, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(pixels).save(path, quality=90)


def main() -> None:
    """Detect the two frames, straighten both sheets, cut the samples."""
    DATA.mkdir(exist_ok=True)
    paths = {
        number(path): path for path in workdir.unpack(ARCHIVE).glob("*.jpg")
    }
    detector = FrameDetector()
    scans, results = {}, {}
    for scan_number in (NEIGHBOUR, SHEET):
        with Image.open(paths[scan_number]) as opened:
            scans[scan_number] = np.asarray(opened.convert("RGB"))
        results[scan_number] = detector.detect(scans[scan_number])

    scan, result = scans[SHEET], results[SHEET]
    half = Image.fromarray(scan).reduce(2)
    half.save(DATA / "sheet.jpg", quality=88)
    column, row = (round(value) for value in result.frame[0])
    left, top = max(0, column - CORNER_HALF), max(0, row - CORNER_HALF)
    corner = scan[top : row + CORNER_HALF, left : column + CORNER_HALF]
    Image.fromarray(corner).save(DATA / "corner.png")

    frames = [results[scan_number].frame for scan_number in results]
    scale = 1500 / median_frame_width(frames)
    fragments = {
        scan_number: MapFragment.from_scan(
            scan_number,
            scans[scan_number],
            results[scan_number].frame,
            results[scan_number].edges,
            results[scan_number].paper,
            results[scan_number].status,
            scale,
        )
        for scan_number in results
    }
    left_fragment = fragments[NEIGHBOUR]
    right_fragment = fragments[SHEET]
    save_colour(left_fragment.colour[:, -BAND:], DATA / "edge_left_colour.jpg")
    save_ink(left_fragment.ink[:, -BAND:], DATA / "edge_left_ink.png")
    save_colour(
        right_fragment.colour[:, :BAND], DATA / "edge_right_colour.jpg"
    )
    save_ink(right_fragment.ink[:, :BAND], DATA / "edge_right_ink.png")

    samples = {
        "source": {
            "archive": ARCHIVE,
            "reference": paths[SHEET].name.rsplit("_", 2)[0],
        },
        "sheet": {
            "file": "sheet.jpg",
            "scan": SHEET,
            "reduced": 2,
            "frame": np.round(result.frame / 2, 1).tolist(),
        },
        "corner": {
            "file": "corner.png",
            "scan": SHEET,
            "origin": [left, top],
            "paper": np.round(result.paper, 2).tolist(),
            "scan_longer_side": int(max(scan.shape[:2])),
        },
        "seam": {
            "left": {"scan": NEIGHBOUR, "side": "r", "band": BAND},
            "right": {"scan": SHEET, "side": "l", "band": BAND},
            "files": {
                "left_colour": "edge_left_colour.jpg",
                "left_ink": "edge_left_ink.png",
                "right_colour": "edge_right_colour.jpg",
                "right_ink": "edge_right_ink.png",
            },
        },
    }
    with (DATA / "samples.yaml").open("w") as file:
        yaml.safe_dump(samples, file, sort_keys=False)
    for path in sorted(DATA.iterdir()):
        print(f"{path.name}: {path.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
