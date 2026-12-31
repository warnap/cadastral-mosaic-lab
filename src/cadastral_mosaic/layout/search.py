"""Search the layout of full sheets on the grid of survey sections.

Cells count half sections, so sheets side by side are 2 apart across
their seam and at most 1 along it. Every pair of full sheets, each
upright or upside down, is scored as neighbours (``matching``). A beam
search assigns sheets to cells so that the seams of all neighbours score
highest in sum (weak seams count against, blank edges for nothing; a
sheet laid upside down costs ``turn_cost``). Declared connections form
the layout it starts from and are kept. Pixel positions follow from the
cells: whole sections are straightened to one size, so they meet without
gaps.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field, replace

import numpy as np

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.fragment import Key, MapFragment
from cadastral_mosaic.matching import EdgeMatcher, Seam, SeamDirection

Cell = tuple[int, int]  # column and row in half sections
Position = tuple[int, int]  # px of the top left corner in the mosaic
SeamTable = dict[tuple[Key, Key, SeamDirection, int], Seam]
Form = frozenset[tuple[Key, int, int]]  # a layout wherever it lies
Scored = tuple[dict[Key, Cell], float]  # a layout and its score
# Cells beside a cell: a sheet's width (2 half sections) away, or a half.
NEIGHBOUR_STEPS = [
    (2 * sign, along) for sign in (1, -1) for along in (-1, 0, 1)
] + [(along, 2 * sign) for sign in (1, -1) for along in (-1, 0, 1)]


@dataclass(frozen=True)
class Connection:
    """A seam declared by hand between two full sheets."""

    first: Key
    second: Key
    where: SeamDirection
    offset: int = 0  # half sections along the seam


@dataclass
class LayoutReport:
    """How clearly the best layout beats the next best one."""

    score: float = 0.0
    runner_up: float | None = None
    margin: float | None = None
    relative_margin: float | None = None
    unstable: list[int] = field(default_factory=list)  # placed otherwise
    ambiguous: bool = False
    left_out: list[int] = field(default_factory=list)
    candidates: list[Seam] = field(default_factory=list)


@dataclass
class SearchResult:
    """The full sheets laid out: cells, sheets as laid, positions, seams."""

    cells: dict[Key, Cell]
    laid: dict[Key, MapFragment]
    placed: dict[Key, Position]
    seams: list[Seam]
    report: LayoutReport


def canonical(cells: dict[Key, Cell]) -> Form:
    """Return a layout independent of where on the grid it lies."""
    first_column = min(column for column, _ in cells.values())
    first_row = min(row for _, row in cells.values())
    return frozenset(
        (key, column - first_column, row - first_row)
        for key, (column, row) in cells.items()
    )


def variants(
    fragments: list[MapFragment], turns: tuple[int, ...]
) -> dict[Key, MapFragment]:
    """Return each fragment in each of the given turns, by key."""
    return {
        turned.key: turned
        for fragment in fragments
        for turned in (fragment.turned(quarter) for quarter in turns)
    }


class LayoutSearch:
    """Lay full sheets out on the grid by declared and found seams."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep the search parameters."""
        self.config = config
        self.settings = config.grid
        self.matcher = EdgeMatcher(config)

    def lay_out(
        self, full: list[MapFragment], connections: list[Connection]
    ) -> SearchResult:
        """Lay the full sheets out; declared connections are kept."""
        upright_or_upside_down = variants(full, (0, 2))
        candidates = self.candidate_seams(upright_or_upside_down)
        table = {
            (seam.first, seam.second, seam.where, seam.offset): seam
            for seam in candidates
        }
        start = self._declared_start(
            upright_or_upside_down, table, connections
        )
        numbers = sorted({fragment.number for fragment in full})
        cells, score, runner_up = self._search(
            numbers, table, candidates, start
        )
        report = self._report(cells, score, runner_up)
        report.candidates = candidates
        if not cells and full:  # no seams: one sheet anchors strips
            cells = {(full[0].number, 0): (0, 0)}
        laid = {key: upright_or_upside_down[key] for key in cells}
        placed, seams = self._positions(cells, laid, table)
        found = SearchResult(cells, laid, placed, seams, report)
        self._abstain(found, connections)
        return found

    def candidate_seams(self, sheets: dict[Key, MapFragment]) -> list[Seam]:
        """Return all candidate seams between full sheets, best first.

        Besides the seams on the grid, seams half a section off it
        (offset -1 or 1), only where their crossings are strong: at least
        ``min_crossings``, ``half_chance`` beyond chance and scoring above
        the seam on the grid (a sheet holding parts of two sections).
        """
        minimum = self.config.matching.min_crossings
        found = []
        for first in sheets.values():
            for second in sheets.values():
                if first.number == second.number:
                    continue
                for where in SeamDirection:
                    on_grid = self.matcher.seam_between(first, second, where)
                    found.append(on_grid)
                    for offset in (-1, 1):
                        half = self.matcher.seam_between(
                            first, second, where, offset
                        )
                        if (
                            half.crossings >= minimum
                            and half.chance >= self.settings.half_chance
                            and half.score > on_grid.score
                        ):
                            found.append(half)
        return sorted(found, key=lambda seam: -seam.score)

    def _declared_start(
        self,
        sheets: dict[Key, MapFragment],
        table: SeamTable,
        connections: list[Connection],
    ) -> tuple[dict[Key, Cell], float] | None:
        """Return the layout the declared connections make, and its score.

        Each declared seam is scored (and kept even if weak); the cells
        follow from the first declared sheet at (0, 0).
        """
        if not connections:
            return None
        cells: dict[Key, Cell] = {connections[0].first: (0, 0)}
        total = 0.0
        pending = list(connections)
        while pending:
            placed = [
                connection
                for connection in list(pending)
                if self._place_declared(connection, cells)
            ]
            if not placed:
                raise ValueError("declared connections do not form one group")
            for connection in placed:
                seam = self.matcher.seam_between(
                    sheets[connection.first],
                    sheets[connection.second],
                    connection.where,
                    connection.offset,
                )
                seam = replace(seam, declared=True)
                first, second = connection.first, connection.second
                table[(first, second, connection.where, connection.offset)] = (
                    seam
                )
                if seam.score > -1:
                    total += seam.score - self.settings.baseline
                pending.remove(connection)
        total -= self.settings.turn_cost * sum(bool(key[1]) for key in cells)
        return cells, total

    @staticmethod
    def _place_declared(
        connection: Connection, cells: dict[Key, Cell]
    ) -> bool:
        """Put the sheet a declared connection adds in its cell; in place.

        False while neither of its sheets has a cell yet.
        """
        first, second = connection.first, connection.second
        if first not in cells and second not in cells:
            return False
        step = (
            (2, connection.offset)
            if connection.where == SeamDirection.RIGHT
            else (connection.offset, 2)
        )
        if first in cells:
            column, row = cells[first]
            target, cell = second, (column + step[0], row + step[1])
        else:
            column, row = cells[second]
            target, cell = first, (column - step[0], row - step[1])
        if target in cells and cells[target] != cell:
            raise ValueError(f"declared connections disagree on {target}")
        cells[target] = cell
        return True

    def _neighbours(
        self, cell: Cell, cells: dict[Key, Cell], key: Key, table: SeamTable
    ) -> Iterator[Seam | None]:
        """Yield the seams a sheet in a cell has with sheets beside it.

        A seam half a section off without strong evidence (not in the
        table) yields None.
        """
        column, row = cell
        for other, (other_column, other_row) in cells.items():
            across, down = column - other_column, row - other_row
            if across == 2 and abs(down) <= 1:
                yield table.get((other, key, SeamDirection.RIGHT, down))
            elif across == -2 and abs(down) <= 1:
                yield table.get((key, other, SeamDirection.RIGHT, -down))
            elif down == 2 and abs(across) <= 1:
                yield table.get((other, key, SeamDirection.BELOW, across))
            elif down == -2 and abs(across) <= 1:
                yield table.get((key, other, SeamDirection.BELOW, -across))

    def _gain(
        self, key: Key, cell: Cell, cells: dict[Key, Cell], table: SeamTable
    ) -> float:
        """Return what putting a sheet in a cell adds by its seams.

        -inf where it would overlap a sheet or meet one half a section off
        without evidence for it.
        """
        column, row = cell
        if any(
            abs(column - other_column) < 2 and abs(row - other_row) < 2
            for other_column, other_row in cells.values()
        ):
            return -np.inf
        total = -self.settings.turn_cost if key[1] else 0.0
        for seam in self._neighbours(cell, cells, key, table):
            if seam is None:
                return -np.inf
            if seam.score > -1:
                total += seam.score - self.settings.baseline
        return total

    def _search(
        self,
        numbers: list[int],
        table: SeamTable,
        candidates: list[Seam],
        start: Scored | None,
    ) -> tuple[dict[Key, Cell], float, Scored | None]:
        """Assign sheets to grid cells by a beam search.

        Return the best layout, its score and the best different layout
        of as many sheets with its score (None if there is none).
        """
        beam = [start] if start is not None else self._starts(candidates)
        best = max(beam, key=lambda entry: entry[1]) if beam else ({}, 0.0)
        seen = {canonical(cells): (cells, total) for cells, total in beam}
        while beam:
            grown = self._grown(beam, numbers, table)
            beam = sorted(grown.values(), key=lambda entry: -entry[1])[
                : self.settings.beam
            ]
            for layout, total in beam:
                form = canonical(layout)
                if form not in seen or seen[form][1] < total:
                    seen[form] = (layout, total)
            if beam and beam[0][1] > best[1]:
                best = beam[0]
        return self._settled(best, list(seen.values()), table)

    def _starts(self, candidates: list[Seam]) -> list[Scored]:
        """Return layouts of two sheets to start from: convincing seams."""
        settings = self.settings
        starts = []
        convincing = [
            seam
            for seam in candidates
            if seam.score >= self.config.matching.min_score
        ]
        for seam in convincing[: settings.starts]:
            step = (
                (2, seam.offset)
                if seam.where == SeamDirection.RIGHT
                else (seam.offset, 2)
            )
            cost = settings.turn_cost * (
                (seam.first[1] != 0) + (seam.second[1] != 0)
            )
            layout = {seam.first: (0, 0), seam.second: step}
            starts.append((layout, seam.score - settings.baseline - cost))
        return starts

    def _grown(
        self, beam: list[Scored], numbers: list[int], table: SeamTable
    ) -> dict[Form, Scored]:
        """Return the layouts one sheet more than those of the beam.

        Each sheet not laid yet, upright or upside down, in each free cell
        beside a laid one where it gains; the best score of each form.
        """
        grown: dict[Form, Scored] = {}
        for cells, total in beam:
            taken = set(cells.values())
            laid = {key[0] for key in cells}
            free = {
                (column + across, row + down)
                for column, row in taken
                for across, down in NEIGHBOUR_STEPS
            }
            free -= taken
            for key in (
                (number, turns)
                for number in numbers
                if number not in laid
                for turns in (0, 2)
            ):
                for cell in free:
                    gain = self._gain(key, cell, cells, table)
                    if gain <= 0:
                        continue
                    layout = {**cells, key: cell}
                    form = canonical(layout)
                    if form not in grown or grown[form][1] < total + gain:
                        grown[form] = (layout, total + gain)
        return grown

    def _settled(
        self, best: Scored, seen: list[Scored], table: SeamTable
    ) -> tuple[dict[Key, Cell], float, Scored | None]:
        """Return the layout that wins a tie, its score and the runner-up.

        Layouts of as many sheets within ``tie`` of the best are a tie:
        the crossings decide (_evidence).
        """
        complete = [entry for entry in seen if len(entry[0]) >= len(best[0])]
        tied = [
            entry
            for entry in complete
            if best[1] - entry[1]
            <= self.settings.tie * max(abs(best[1]), 1e-9)
        ]
        if not tied:  # no seams to lay sheets out by
            return best[0], best[1], None
        best = max(
            tied, key=lambda entry: (self._evidence(entry[0], table), entry[1])
        )
        others = [
            entry
            for entry in complete
            if canonical(entry[0]) != canonical(best[0])
        ]
        runner_up = max(others, key=lambda entry: entry[1]) if others else None
        return best[0], best[1], runner_up

    def _evidence(
        self, cells: dict[Key, Cell], table: SeamTable
    ) -> tuple[float, int, int, int, int]:
        """Rank a layout by its seams' crossings (to settle a tie).

        The crossings matched beyond chance in sum, the strong seams, the
        crossings matched, fewer weak seams, fewer turns.
        """
        found = [
            seam
            for key, cell in cells.items()
            for seam in self._neighbours(cell, cells, key, table)
            if seam is not None and seam.first == key
        ]
        weak = self.matcher.is_weak
        return (
            round(sum(max(seam.chance, 0.0) for seam in found), 6),
            sum(not weak(seam) for seam in found),
            sum(seam.crossings for seam in found),
            -sum(weak(seam) for seam in found if seam.score > 0),
            -sum(bool(key[1]) for key in cells),
        )

    def _report(
        self,
        cells: dict[Key, Cell],
        score: float,
        runner_up: tuple[dict[Key, Cell], float] | None,
    ) -> LayoutReport:
        """Say how clearly the best layout beats the next best one."""
        report = LayoutReport(score=score)
        if runner_up is None:
            return report
        other, other_score = runner_up

        def by_number(layout: dict[Key, Cell]) -> dict[int, tuple[int, Cell]]:
            return {
                key[0]: (key[1], cell)
                for key, cell in self._shifted(layout).items()
            }

        mine, theirs = by_number(cells), by_number(other)
        report.runner_up = other_score
        report.margin = score - other_score
        report.unstable = sorted(
            number
            for number in set(mine) | set(theirs)
            if mine.get(number) != theirs.get(number)
        )
        report.relative_margin = report.margin / max(abs(score), 1e-9)
        report.ambiguous = report.relative_margin < self.settings.ambiguous
        return report

    @staticmethod
    def _shifted(cells: dict[Key, Cell]) -> dict[Key, Cell]:
        """Return the cells shifted so that the layout starts at 0, 0."""
        first_column = min(column for column, _ in cells.values())
        first_row = min(row for _, row in cells.values())
        return {
            key: (column - first_column, row - first_row)
            for key, (column, row) in cells.items()
        }

    def _positions(
        self,
        cells: dict[Key, Cell],
        laid: dict[Key, MapFragment],
        table: SeamTable,
    ) -> tuple[dict[Key, Position], list[Seam]]:
        """Return the px positions of the sheets and their seams.

        Each sheet sits at its cell (in half sections) times half the
        sheets' median size. The seams between neighbours with evidence
        (score above 0, or declared) are returned, each with its measured
        shift off the grid as the residual.
        """
        if not cells:
            return {}, []
        shifted = self._shifted(cells)
        width = np.median([laid[key].size[0] for key in cells])
        height = np.median([laid[key].size[1] for key in cells])
        placed = {
            key: (round(column * width / 2), round(row * height / 2))
            for key, (column, row) in shifted.items()
        }
        used = []
        for key, cell in cells.items():
            for seam in self._neighbours(cell, cells, key, table):
                if seam is None or seam.first != key:
                    continue
                if seam.score <= 0 and not seam.declared:
                    continue
                side = height if seam.where == SeamDirection.RIGHT else width
                off_grid = seam.shift - seam.offset * side / 2
                used.append(replace(seam, residual=float(abs(off_grid))))
        return placed, used

    def _abstain(
        self,
        found: "SearchResult",
        connections: list[Connection],
    ) -> None:
        """Leave out sheets placed on weak evidence in an ambiguous layout.

        A sheet whose seams are all weak is not placed when the layout is
        ambiguous and the next best one puts it elsewhere: no placement
        is better than a wrong one. Declared sheets always stay.
        """
        if not found.report.ambiguous:
            return
        declared = {
            key
            for connection in connections
            for key in (connection.first, connection.second)
        }
        doubtful = set()
        for key in found.placed:
            own = [
                seam
                for seam in found.seams
                if key in (seam.first, seam.second)
            ]
            if (
                key not in declared
                and key[0] in found.report.unstable
                and all(self.matcher.is_weak(seam) for seam in own)
            ):
                doubtful.add(key)
        found.report.left_out = sorted(key[0] for key in doubtful)
        found.placed = {
            key: position
            for key, position in found.placed.items()
            if key not in doubtful
        }
        found.seams = [
            seam
            for seam in found.seams
            if seam.first in found.placed and seam.second in found.placed
        ]
        found.laid = {key: found.laid[key] for key in found.placed}
