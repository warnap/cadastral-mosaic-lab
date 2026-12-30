"""Layout files: what the sheets' headers say about where they lie.

A layout file (JSON or YAML, kept locally in ``workdir/layouts/``) names
the village, the archive's directory and, per scan, its survey section
(``"XXVI 20 df"``: quadrat, row, column a-d running west, row e-i running
south), an optional label and a ``shift`` off the section (shares of a
section) or an explicit ``cell``. Flaps are listed apart: the sheet
(``flap_of``: its label) and the side they belong to, and the quarter
turns clockwise that set one scanned sideways upright.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import numpy as np
import yaml

from cadastral_mosaic import workdir
from cadastral_mosaic.labels import parse
from cadastral_mosaic.layout.grid import ConnectionGrid
from cadastral_mosaic.layout.strips import FlapSide

GRID_ORIGIN = (-110, 98)  # section cell of the grid's (0, 0)
SUFFIXES = (".json", ".yaml", ".yml")


def roman(numeral: str) -> int:
    """Return the integer value of a Roman numeral."""
    values = {"I": 1, "V": 5, "X": 10, "L": 50}
    digits = [values[character] for character in numeral.upper()]
    return sum(
        -digit
        if index + 1 < len(digits) and digit < digits[index + 1]
        else digit
        for index, digit in enumerate(digits)
    )


def section_cell(code: str) -> tuple[int, int]:
    """Return the grid cell (in sections) of a cadastral section code."""
    quadrat, row, letters = code.split()
    east = -(4 * roman(quadrat) + "abcd".index(letters[0]))
    south = 5 * int(row) + "efghi".index(letters[1])
    return east - GRID_ORIGIN[0], south - GRID_ORIGIN[1]


def layout_cell(item: Mapping[str, Any]) -> tuple[float, float]:
    """Return an entry's explicit cell or the one of its section."""
    if "cell" in item:
        column, row = item["cell"]
        return float(column), float(row)
    column, row = section_cell(str(item["section"]))
    across, down = item.get("shift", (0.0, 0.0))
    return column + float(across), row + float(down)


@dataclass(frozen=True)
class Layout:
    """One archive's layout file."""

    village: str
    directory: str
    sheets: list[dict[str, Any]]
    flaps: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Read a layout file."""
        with Path(path).open() as file:
            data = yaml.safe_load(file)
        return cls(
            data["village"],
            data["directory"],
            data["sheets"],
            data.get("flaps", []),
        )

    @classmethod
    def files(cls, folder: Path = workdir.LAYOUTS) -> list[Path]:
        """Return the layout files in a folder, by name."""
        return sorted(
            path for path in folder.glob("*") if path.suffix in SUFFIXES
        )

    @classmethod
    def for_directory(
        cls, directory: str, folder: Path = workdir.LAYOUTS
    ) -> Self | None:
        """Return the layout of an archive's directory, if there is one."""
        for path in cls.files(folder):
            layout = cls.load(path)
            if layout.directory == directory:
                return layout
        return None

    def reference_frames(self) -> dict[int, np.ndarray]:
        """Return the frames given in the file (scan px), by scan."""
        return {
            entry["scan"]: np.asarray(entry["frame"], dtype=float)
            for entry in self.sheets + self.flaps
            if "frame" in entry
        }

    def neighbour_pairs(self) -> set[frozenset[int]]:
        """Return the pairs of full sheets whose sections meet.

        Two sheets meet when their cells are one section apart across
        (within a quarter) and overlap along (less than three quarters
        apart), counting each sheet's shift off its section.
        """
        cells = self.cells()
        scans = sorted(entry["scan"] for entry in self.sheets)
        pairs = set()
        for index, first in enumerate(scans):
            for second in scans[index + 1 :]:
                (first_column, first_row) = cells[first]
                (second_column, second_row) = cells[second]
                across = abs(first_column - second_column)
                down = abs(first_row - second_row)
                side_by_side = abs(across - 1) <= 0.25 and down < 0.75
                stacked = abs(down - 1) <= 0.25 and across < 0.75
                if side_by_side or stacked:
                    pairs.add(frozenset((first, second)))
        return pairs

    def cells(self) -> dict[int, tuple[float, float]]:
        """Return each scan's grid cell (in sections)."""
        return {
            entry["scan"]: layout_cell(entry)
            for entry in self.sheets + self.flaps
        }

    def attach_flaps(self, grid: ConnectionGrid) -> None:
        """Declare each flap on the side of the sheet its header names."""
        labels = {
            entry["label"]: entry["scan"]
            for entry in self.sheets
            if "label" in entry
        }
        for flap in self.flaps:
            grid.attach(
                flap["scan"],
                labels[flap["flap_of"]],
                parse(FlapSide, flap["side"]),
                flap.get("turns", 0),
            )
