"""The connection grid: which fragment meets which, and where.

Full sheets lie on the grid of survey sections; cells count half
sections, so sheets side by side are 2 apart across their seam and at
most 1 along it. Connections can be declared by hand (``connect`` for
full sheets, ``attach`` for strips and flaps) and the rest is searched:

1. Every pair of full sheets, each upright or upside down, is scored as
   neighbours (``matching``). A beam search assigns sheets to cells so
   that the seams of all neighbours score highest in sum (weak seams
   count against, blank edges for nothing; a sheet laid upside down costs
   ``turn_cost``). Declared connections form the layout it starts from
   and are kept. Pixel positions follow from the cells: whole sections
   are straightened to one size, so they meet without gaps.
2. Strips are then added one by one, the most certain first: each in each
   of its turns, along each built side (edges of placed sheets on one
   line), where it overlaps none and its crossings match beyond chance by
   ``min_strip_score``. A strip as long as a sheet's side whose seam is
   mostly blank is fitted flush with it where at least
   ``min_fit_crossings`` crossings run on (kind "fit", to be checked).
3. Attached flaps the ink could not place go where they were declared (a
   side of one sheet), aligned with its frame (kind "layout").
4. Mending: the matched crossings of each seam give how far the content
   still disagrees along it; both fragments are bent by half of it near
   the seam, not in their middle.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from enum import Enum, auto

import numpy as np

from cadastral_mosaic.config import DEFAULT, Config
from cadastral_mosaic.fragment import Key, MapFragment, split_full
from cadastral_mosaic.geometry import Side
from cadastral_mosaic.labels import label
from cadastral_mosaic.matching import (
    EdgeMatcher,
    Seam,
    SeamDirection,
    SeamKind,
)
from cadastral_mosaic.warping import bend_image

Cell = tuple[int, int]  # column and row in half sections
Position = tuple[int, int]  # px of the top left corner in the mosaic
SeamTable = dict[
    tuple[Key, Key, SeamDirection, int], Seam
]  # first, second, where,
# offset
Form = frozenset[tuple[Key, int, int]]  # a layout wherever it lies


class FlapSide(Enum):
    """Where an attached strip lies from its sheet (as headers say)."""

    LEFT_OF = auto()
    RIGHT_OF = auto()
    ABOVE = auto()
    BELOW = auto()

    @property
    def sheet_side(self) -> Side:
        """Return the side of the sheet the strip lies along."""
        return {
            FlapSide.LEFT_OF: Side.LEFT,
            FlapSide.RIGHT_OF: Side.RIGHT,
            FlapSide.ABOVE: Side.TOP,
            FlapSide.BELOW: Side.BOTTOM,
        }[self]


class Verdict(Enum):
    """What known sections say about a seam."""

    AGREES = auto()
    DISAGREES = auto()
    NOT_IN_LAYOUT = auto()  # a fragment has no known cell


@dataclass(frozen=True)
class SeamCheck:
    """A seam checked against known cells (in sections).

    ``across`` and ``down`` are where the second fragment's cell lies from
    the first's, when the layout knows both.
    """

    verdict: Verdict
    across: float | None = None
    down: float | None = None

    def __str__(self) -> str:
        """Return the check as a short note."""
        if self.verdict is Verdict.DISAGREES:
            return f"layout says {self.across:+.2f}, {self.down:+.2f}"
        return label(self.verdict)


@dataclass(frozen=True)
class Placement:
    """Scan numbers by how the grid placed their fragments."""

    by_image: list[int]  # by matching seams
    from_metadata: list[int]  # only where an attachment declared them
    unplaced: list[int]


@dataclass(frozen=True)
class Connection:
    """A seam declared by hand between two full sheets."""

    first: Key
    second: Key
    where: SeamDirection
    offset: int = 0  # half sections along the seam


@dataclass(frozen=True)
class Attachment:
    """A strip or flap declared to lie on a side of a full sheet."""

    sheet: int  # scan number of the sheet
    side: FlapSide
    turns: int = 0  # quarter turns clockwise that set the strip upright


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
class BuiltSide:
    """Edges of placed fragments on one line: where a strip may be added.

    ``side`` is the fragments' side; a strip meets
    it with its opposite side. ``line`` is the coordinate of the edge (y
    for "t" and "b", x for "l" and "r"), ``start`` where the side begins
    along it; ``crossings`` the fragments' crossings along it from
    ``start``, ``members`` each fragment's key, start and end along it.
    """

    side: Side
    line: int
    start: int
    crossings: np.ndarray
    members: list[tuple[Key, int, int]]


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


class ConnectionGrid:
    """Fragments of one archive, laid out by declared and found seams."""

    def __init__(
        self, fragments: list[MapFragment], config: Config = DEFAULT
    ) -> None:
        """Split the fragments into full sheets and strips."""
        self.config = config
        self.settings = config.grid
        self.matcher = EdgeMatcher(config)
        self.fragments = list(fragments)
        self.full, self.strips = split_full(self.fragments, config)
        self.connections: list[Connection] = []
        self.attachments: dict[int, Attachment] = {}
        self.cells: dict[Key, Cell] = {}
        self.placed: dict[Key, Position] = {}
        self.laid: dict[Key, MapFragment] = {}
        self.seams: list[Seam] = []
        self.bends: dict[Key, list[tuple[Side, float, float]]] = {}
        self.report = LayoutReport()

    # Declaring the grid by hand.

    def connect(
        self,
        first: int | Key,
        second: int | Key,
        where: SeamDirection,
        offset: int = 0,
    ) -> None:
        """Declare full sheet ``second`` right of (or below) ``first``.

        Sheets are scan numbers or (number, turns) keys with turns 0 or 2
        (upside down); ``offset``: half sections along the seam.
        """
        full = {fragment.number for fragment in self.full}
        keys: list[Key] = []
        for sheet in (first, second):
            key = (
                (sheet, 0) if isinstance(sheet, int) else (sheet[0], sheet[1])
            )
            if key[0] not in full:
                raise ValueError(
                    f"scan {key[0]} is not a full sheet; attach strips"
                )
            if key[1] not in (0, 2):
                raise ValueError("full sheets turn by 0 or 2 quarters")
            keys.append(key)
        self.connections.append(Connection(keys[0], keys[1], where, offset))

    def attach(
        self, strip: int, sheet: int, side: FlapSide, turns: int = 0
    ) -> None:
        """Declare where a strip lies if the ink cannot place it.

        ``side``: where it lies from the full sheet ``sheet``; ``turns``:
        quarter turns clockwise that set it upright.
        """
        self.attachments[strip] = Attachment(sheet, side, turns)

    # Laying the grid out.

    def assemble(self) -> "ConnectionGrid":
        """Lay the fragments out: full sheets, strips, then attachments."""
        upright_or_upside_down = variants(self.full, (0, 2))
        candidates = self.candidate_seams(upright_or_upside_down)
        table = {
            (seam.first, seam.second, seam.where, seam.offset): seam
            for seam in candidates
        }
        start = self._declared_start(upright_or_upside_down, table)
        numbers = sorted({fragment.number for fragment in self.full})
        cells, score, runner_up = self._search(
            numbers, table, candidates, start
        )
        self.report = self._report(cells, score, runner_up)
        self.report.candidates = candidates
        if not cells and self.full:  # no seams: one sheet anchors strips
            cells = {(self.full[0].number, 0): (0, 0)}
        self.cells = cells
        self.laid = {key: upright_or_upside_down[key] for key in cells}
        self.placed, self.seams = self._positions(cells, table)
        self._abstain()
        for seam, strip, position in self._add_strips():
            self.placed[strip.key] = position
            self.laid[strip.key] = strip
            self.seams.append(seam)
        self.seams += self._place_attached()
        return self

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
        self, sheets: dict[Key, MapFragment], table: SeamTable
    ) -> tuple[dict[Key, Cell], float] | None:
        """Return the layout the declared connections make, and its score.

        Each declared seam is scored (and kept even if weak); the cells
        follow from the first declared sheet at (0, 0).
        """
        if not self.connections:
            return None
        cells: dict[Key, Cell] = {}
        total = 0.0
        pending = list(self.connections)
        cells[pending[0].first] = (0, 0)
        while pending:
            progress = False
            for connection in list(pending):
                first, second = connection.first, connection.second
                if first not in cells and second not in cells:
                    continue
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
                    raise ValueError(
                        f"declared connections disagree on {target}"
                    )
                cells[target] = cell
                seam = self.matcher.seam_between(
                    sheets[first],
                    sheets[second],
                    connection.where,
                    connection.offset,
                )
                seam = replace(seam, declared=True)
                table[(first, second, connection.where, connection.offset)] = (
                    seam
                )
                if seam.score > -1:
                    total += seam.score - self.settings.baseline
                pending.remove(connection)
                progress = True
            if not progress:
                raise ValueError("declared connections do not form one group")
        total -= self.settings.turn_cost * sum(bool(key[1]) for key in cells)
        return cells, total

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
        start: tuple[dict[Key, Cell], float] | None,
    ) -> tuple[dict[Key, Cell], float, tuple[dict[Key, Cell], float] | None]:
        """Assign sheets to grid cells by a beam search.

        Return the best layout, its score and the best different layout
        of as many sheets with its score (None if there is none).
        """
        settings = self.settings
        if start is not None:
            starts = [start]
        else:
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
        beam = starts
        best = max(beam, key=lambda entry: entry[1]) if beam else ({}, 0.0)
        seen = {canonical(cells): (cells, total) for cells, total in starts}
        steps = [(2 * sign, along) for sign in (1, -1) for along in (-1, 0, 1)]
        steps += [
            (along, 2 * sign) for sign in (1, -1) for along in (-1, 0, 1)
        ]
        while beam:
            grown: dict[Form, tuple[dict[Key, Cell], float]] = {}
            for cells, total in beam:
                taken = set(cells.values())
                laid = {key[0] for key in cells}
                free = {
                    (column + across, row + down)
                    for column, row in taken
                    for across, down in steps
                }
                free -= taken
                for number in numbers:
                    if number in laid:
                        continue
                    for key in ((number, 0), (number, 2)):
                        for cell in free:
                            gain = self._gain(key, cell, cells, table)
                            if gain <= 0:
                                continue
                            layout = {**cells, key: cell}
                            form = canonical(layout)
                            if (
                                form not in grown
                                or grown[form][1] < total + gain
                            ):
                                grown[form] = (layout, total + gain)
            beam = sorted(grown.values(), key=lambda entry: -entry[1])[
                : settings.beam
            ]
            for layout, total in beam:
                form = canonical(layout)
                if form not in seen or seen[form][1] < total:
                    seen[form] = (layout, total)
            if beam and beam[0][1] > best[1]:
                best = beam[0]
        # Layouts of as many sheets within ``tie`` of the best are a tie:
        # the crossings decide (_evidence).
        complete = [
            (layout, total)
            for layout, total in seen.values()
            if len(layout) >= len(best[0])
        ]
        tied = [
            entry
            for entry in complete
            if best[1] - entry[1] <= settings.tie * max(abs(best[1]), 1e-9)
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
        self, cells: dict[Key, Cell], table: SeamTable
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
        width = np.median([self.laid[key].size[0] for key in cells])
        height = np.median([self.laid[key].size[1] for key in cells])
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

    def _abstain(self) -> None:
        """Leave out sheets placed on weak evidence in an ambiguous layout.

        A sheet whose seams are all weak is not placed when the layout is
        ambiguous and the next best one puts it elsewhere: no placement
        is better than a wrong one. Declared sheets always stay.
        """
        if not self.report.ambiguous:
            return
        declared = {
            key
            for connection in self.connections
            for key in (connection.first, connection.second)
        }
        doubtful = set()
        for key in self.placed:
            own = [
                seam for seam in self.seams if key in (seam.first, seam.second)
            ]
            if (
                key not in declared
                and key[0] in self.report.unstable
                and all(self.matcher.is_weak(seam) for seam in own)
            ):
                doubtful.add(key)
        self.report.left_out = sorted(key[0] for key in doubtful)
        self.placed = {
            key: position
            for key, position in self.placed.items()
            if key not in doubtful
        }
        self.seams = [
            seam
            for seam in self.seams
            if seam.first in self.placed and seam.second in self.placed
        ]
        self.laid = {key: self.laid[key] for key in self.placed}

    # Strips.

    def built_sides(self) -> list[BuiltSide]:
        """Group the edges of the placed fragments by the line they lie on."""
        tolerance = self.config.matching.cross_match
        edges: dict[tuple[Side, int], list[tuple[Key, int, int]]] = {}
        for key, (left, top) in self.placed.items():
            width, height = self.laid[key].size
            for side, line, begin in (
                (Side.TOP, top, left),
                (Side.BOTTOM, top + height, left),
                (Side.LEFT, left, top),
                (Side.RIGHT, left + width, top),
            ):
                length = width if side.is_horizontal else height
                group = next(
                    (
                        members
                        for (other_side, at), members in edges.items()
                        if other_side == side and abs(at - line) <= tolerance
                    ),
                    None,
                )
                if group is None:
                    group = edges.setdefault((side, line), [])
                group.append((key, begin, begin + length))
        built = []
        for (side, line), members in edges.items():
            start = min(begin for _, begin, _ in members)
            crossings = [
                self.laid[key].edges[side].crossings
                + np.array([begin - start, 0.0])
                for key, begin, _ in members
            ]
            table = (
                np.concatenate(crossings) if crossings else np.zeros((0, 2))
            )
            table = table[np.argsort(table[:, 0])]
            built.append(BuiltSide(side, line, start, table, members))
        return built

    def _add_strips(self) -> Iterator[tuple[Seam, MapFragment, Position]]:
        """Add the strips one by one, the most certain first; yield each.

        A strip goes where its crossings match beyond chance
        (``min_strip_score``, kind "strip"). Failing that it is fitted
        flush with the start or end of a sheet on a built side, the
        crossings only refining it: the most matched crossings win, then
        the score, a turned strip less ``turn_cost`` (kind "fit").
        """
        turned = variants(self.strips, (0, 1, 2, 3))
        left = {strip.number for strip in self.strips}
        while left:
            sides = self.built_sides()
            strong = None
            fitted = None
            for strip in turned.values():
                if strip.number not in left:
                    continue
                for side in sides:
                    seam, position = self._slide_on(side, strip)
                    if (
                        seam is not None
                        and position is not None
                        and seam.score >= self.settings.min_strip_score
                        and (strong is None or seam.score > strong[0].score)
                        and not self.overlaps(strip, position)
                    ):
                        strong = (seam, strip, position)
                    if strong is not None:
                        continue
                    for seam, position in self._fits_on(side, strip):
                        if self.overlaps(strip, position):
                            continue
                        turn = self.settings.turn_cost if strip.turns else 0.0
                        rank = (seam.crossings, seam.score - turn)
                        if fitted is None or rank > fitted[0]:
                            fitted = (rank, (seam, strip, position))
            chosen = strong if strong is not None else (fitted and fitted[1])
            if not chosen:
                return
            seam, strip, position = chosen
            self.placed[strip.key] = position
            self.laid[strip.key] = strip
            left.discard(strip.number)
            yield seam, strip, position

    def _on_side(
        self, side: BuiltSide, strip: MapFragment, shift: int
    ) -> tuple[Seam, Position]:
        """Return the seam and position of a strip ``shift`` along a side.

        The seam is with the fragment the strip overlaps most along the
        side, with the windows' correlation of their profiles there.
        """
        strip_width, strip_height = strip.size
        along = side.start + shift
        position = {
            Side.BOTTOM: (along, side.line),
            Side.TOP: (along, side.line - strip_height),
            Side.RIGHT: (side.line, along),
            Side.LEFT: (side.line - strip_width, along),
        }[side.side]
        length = strip_width if side.side.is_horizontal else strip_height
        key, begin, _ = max(
            side.members,
            key=lambda member: (
                min(member[2], along + length) - max(member[1], along)
            ),
        )
        offset = along - begin  # the strip along that fragment
        sheet = self.laid[key]
        where = (
            SeamDirection.BELOW
            if side.side.is_horizontal
            else SeamDirection.RIGHT
        )
        if side.side.is_far:
            first, second, shift = sheet, strip, offset
        else:
            first, second, shift = strip, sheet, -offset
        mine, theirs = where.sides
        scores, windows = self.matcher.scores_at(
            first.edges[mine].profile,
            second.edges[theirs].profile,
            np.array([shift]),
        )
        correlation = float(scores[0])
        seam = Seam(
            first.key,
            second.key,
            where,
            shift,
            correlation,
            correlation,
            windows=int(windows[0]),
        )
        return seam, position

    def _slide_on(
        self, side: BuiltSide, strip: MapFragment
    ) -> tuple[Seam | None, Position | None]:
        """Slide a strip along a built side to where most crossings run on."""
        mine = strip.edges[side.side.opposite].crossings
        length = strip.length_of(side.side)
        span = max(end for _, _, end in side.members) - side.start
        least = round(self.settings.min_overlap * min(length, span))
        shift, matched = self.matcher.slide(
            side.crossings, mine, -(length - least), span - least
        )
        if matched == 0:
            return None, None
        seam, position = self._on_side(side, strip, shift)
        score = self.matcher.beyond_chance(
            side.crossings, mine, shift, matched
        )
        return replace(
            seam, score=score, crossings=matched, kind=SeamKind.STRIP
        ), position

    def _fits_on(
        self, side: BuiltSide, strip: MapFragment
    ) -> Iterator[tuple[Seam, Position]]:
        """Fit a strip flush with an end of each fragment on a built side.

        The strip is as long as the fragment's side (within ``fit_size``:
        at its start) or at least ``flush_share`` of the longer (at its
        start or end); the shift is refined on matched crossings, at
        least ``min_fit_crossings``. Yield the seams (kind "fit") and
        positions.
        """
        mine = strip.edges[side.side.opposite].crossings
        length = strip.length_of(side.side)
        for _, begin, end in side.members:
            other = end - begin
            longer = max(other, length)
            if abs(other - length) <= self.settings.fit_size * longer:
                flush = [begin]
            elif min(other, length) >= self.settings.flush_share * longer:
                flush = [begin, end - length]
            else:
                continue
            for along in flush:
                shift, matched = self.matcher.refine_shift(
                    side.crossings[:, 0],
                    mine[:, 0],
                    length,
                    along - side.start,
                )
                if matched < self.settings.min_fit_crossings:
                    continue
                seam, position = self._on_side(side, strip, shift)
                bonus = self.matcher.crossing_bonus(matched)
                score = max(seam.correlation, 0.0) + bonus
                yield (
                    replace(
                        seam, score=score, crossings=matched, kind=SeamKind.FIT
                    ),
                    position,
                )

    def overlaps(self, fragment: MapFragment, position: Position) -> bool:
        """Whether a fragment at a position overlaps a placed one too much."""
        left, top = position
        width, height = fragment.size
        for key, (other_left, other_top) in self.placed.items():
            other_width, other_height = self.laid[key].size
            across = min(left + width, other_left + other_width) - max(
                left, other_left
            )
            down = min(top + height, other_top + other_height) - max(
                top, other_top
            )
            limit = self.settings.max_overlap_area * min(
                width * height, other_width * other_height
            )
            if across > 0 and down > 0 and across * down > limit:
                return True
        return False

    # Attached flaps.

    def _place_attached(self) -> list[Seam]:
        """Put attached strips the ink could not place where declared.

        The strip goes on that side of its sheet, aligned with it, where
        it overlaps no placed fragment. A strip whose length along the
        seam is off the sheet's side by more than ``fit_size`` (at least
        ``flush_share`` of it) was scanned at another size: it is scaled
        to the side's length when more lines then run on across the seam.
        """
        used = []
        done = {key[0] for key in self.placed}
        for strip in self.strips:
            if strip.number in done or strip.number not in self.attachments:
                continue
            attachment = self.attachments[strip.number]
            key = (attachment.sheet, 0)
            if key not in self.placed:
                continue
            sheet, at = self.laid[key], self.placed[key]
            flap = strip.turned(attachment.turns)
            seam, position = self._attached_seam(
                sheet, flap, attachment.side, at
            )
            along = 0 if attachment.side.sheet_side.is_horizontal else 1
            ratio = sheet.size[along] / flap.size[along]
            if (
                abs(ratio - 1) > self.settings.fit_size
                and min(ratio, 1 / ratio) >= self.settings.flush_share
            ):
                resized = flap.scaled(ratio)
                fitted = self._attached_seam(
                    sheet, resized, attachment.side, at
                )
                if fitted[0].crossings > seam.crossings:
                    flap, (seam, position) = resized, fitted
            if not self.overlaps(flap, position):
                self.placed[flap.key] = position
                self.laid[flap.key] = flap
                used.append(seam)
        return used

    def _attached_seam(
        self,
        sheet: MapFragment,
        strip: MapFragment,
        side: FlapSide,
        at: Position,
    ) -> tuple[Seam, Position]:
        """Return the seam of a strip aligned with a sheet, and its position.

        Both are aligned on their frames before any cut: the strip's start
        on the sheet's, the strip beyond the sheet's frame line.
        """
        left, top = at
        width, height = sheet.size
        strip_width, strip_height = strip.size
        sheet_cut, strip_cut = sheet.cut, strip.cut
        mine = side.sheet_side
        theirs = mine.opposite
        if mine.is_horizontal:
            length = width
            centre = strip_cut.get(Side.LEFT, 0) - sheet_cut.get(Side.LEFT, 0)
        else:
            length = height
            centre = strip_cut.get(Side.TOP, 0) - sheet_cut.get(Side.TOP, 0)
        shift, matched = self.matcher.refine_shift(
            sheet.edges[mine].crossings,
            strip.edges[theirs].crossings,
            length,
            centre,
        )
        position = {
            FlapSide.LEFT_OF: (
                left
                - sheet_cut.get(Side.LEFT, 0)
                - strip_width
                - strip_cut.get(Side.RIGHT, 0),
                top + shift,
            ),
            FlapSide.RIGHT_OF: (
                left
                + width
                + sheet_cut.get(Side.RIGHT, 0)
                + strip_cut.get(Side.LEFT, 0),
                top + shift,
            ),
            FlapSide.ABOVE: (
                left + shift,
                top
                - sheet_cut.get(Side.TOP, 0)
                - strip_height
                - strip_cut.get(Side.BOTTOM, 0),
            ),
            FlapSide.BELOW: (
                left + shift,
                top
                + height
                + sheet_cut.get(Side.BOTTOM, 0)
                + strip_cut.get(Side.TOP, 0),
            ),
        }[side]
        first, second = sheet.key, strip.key
        where = (
            SeamDirection.BELOW if mine.is_horizontal else SeamDirection.RIGHT
        )
        if not mine.is_far:  # the strip lies before the sheet
            first, second, shift = second, first, -shift
        seam = Seam(
            first,
            second,
            where,
            shift,
            0.0,
            crossings=matched,
            kind=SeamKind.LAYOUT,
        )
        return seam, position

    # Mending and reporting.

    def mend_seams(self) -> "ConnectionGrid":
        """Line content up across each seam, bending the fragments.

        The matched crossings of a seam (within ``seam_reach``) give how
        far the content disagrees along it; a shift that may change
        linearly along the seam (by at most ``seam_tilt``) is fitted to
        them, without crossings further than ``seam_trim`` from the fit.
        Each fragment takes half of it, fading over ``seam_fade`` inwards,
        so the seam meets and the middle stays. Seams get their remaining
        disagreement as the residual (rms px); ``bends`` keeps the bends
        for the export.
        """
        bends: dict[Key, list[tuple[Side, float, float]]] = {
            key: [] for key in self.placed
        }
        mended = []
        for seam in self.seams:
            if seam.first not in self.placed or seam.second not in self.placed:
                mended.append(seam)
                continue
            found = self._seam_disagreement(seam)
            if found is None:
                mended.append(seam)
                continue
            shift, tilt, residual = found
            along = 1 if seam.where == SeamDirection.RIGHT else 0
            mine, theirs = seam.sides
            start_first = self.placed[seam.first][along]
            start_second = self.placed[seam.second][along]
            bends[seam.first].append(
                (mine, (shift + tilt * start_first) / 2, tilt / 2)
            )
            bends[seam.second].append(
                (theirs, -(shift + tilt * start_second) / 2, -tilt / 2)
            )
            mended.append(replace(seam, residual=residual))
        fade = self.settings.seam_fade * self.config.fragment.sheet_width
        self.laid = {
            key: replace(
                fragment,
                colour=bend_image(fragment.colour, bends[key], fade),
                ink=bend_image(fragment.ink, bends[key], fade),
            )
            if bends.get(key)
            else fragment
            for key, fragment in self.laid.items()
        }
        self.seams = mended
        self.bends = bends
        return self

    def _seam_disagreement(
        self, seam: Seam
    ) -> tuple[float, float, float] | None:
        """Fit how a seam's content disagrees along it; None without evidence.

        Return the shift at mosaic position 0 along the seam, its change
        per px (tilt) and the crossings' remaining rms disagreement.
        """
        settings = self.settings
        minimum = self.config.matching.min_crossings
        along = 1 if seam.where == SeamDirection.RIGHT else 0
        mine, theirs = seam.sides
        first = (
            self.laid[seam.first].edges[mine].positions
            + self.placed[seam.first][along]
        )
        second = (
            self.laid[seam.second].edges[theirs].positions
            + self.placed[seam.second][along]
        )
        if len(first) < minimum or len(second) < minimum:
            return None
        gaps = second[None, :] - first[:, None]
        nearest = np.abs(gaps).argmin(axis=1)
        differences = gaps[np.arange(len(first)), nearest]
        reach = settings.seam_reach * self.config.fragment.sheet_width
        close = np.abs(differences) <= reach
        if close.sum() < minimum:
            return None
        level = np.median(differences[close])
        keep = close & (np.abs(differences - level) <= 2 * settings.seam_trim)
        for _ in range(3):
            if keep.sum() < minimum:
                return None
            tilt, shift = np.polyfit(first[keep], differences[keep], 1)
            tilt = float(
                np.clip(tilt, -settings.seam_tilt, settings.seam_tilt)
            )
            shift = float(np.median(differences[keep] - tilt * first[keep]))
            misses = differences - (shift + tilt * first)
            keep = close & (np.abs(misses) <= settings.seam_trim)
        if keep.sum() < minimum:
            return None
        residual = float(np.sqrt(np.mean(misses[keep] ** 2)))
        return shift, tilt, residual

    def placement_report(self) -> "Placement":
        """Sort the fragments into joined by the image, from metadata or not.

        A fragment is placed from metadata when only a layout seam (a
        declared attachment) places it.
        """
        numbers = {fragment.number for fragment in self.fragments}
        by_image = {
            key[0]
            for seam in self.seams
            if seam.kind != SeamKind.LAYOUT
            for key in (seam.first, seam.second)
        }
        by_layout = {
            key[0]
            for seam in self.seams
            if seam.kind == SeamKind.LAYOUT
            for key in (seam.first, seam.second)
        }
        placed = {key[0] for key in self.placed}
        metadata = (by_layout - by_image) & placed
        return Placement(
            by_image=sorted(placed - metadata),
            from_metadata=sorted(metadata),
            unplaced=sorted(numbers - placed),
        )

    def check_against(
        self, cells: dict[int, tuple[float, float]]
    ) -> list[SeamCheck]:
        """Check each seam against known cells (in sections).

        The shift along a seam counts too (as a share of the first
        fragment's side): strips and sheets off their section by part of
        it are checked where they lie.
        """
        checks = []
        for seam in self.seams:
            first, second = seam.first[0], seam.second[0]
            if first not in cells or second not in cells:
                checks.append(SeamCheck(Verdict.NOT_IN_LAYOUT))
                continue
            across = cells[second][0] - cells[first][0]
            down = cells[second][1] - cells[first][1]
            along = 0.0
            if seam.first in self.laid:
                width, height = self.laid[seam.first].size
                along = seam.shift / (
                    height if seam.where == SeamDirection.RIGHT else width
                )
            want = (
                (1, along) if seam.where == SeamDirection.RIGHT else (along, 1)
            )
            agrees = (
                abs(across - want[0]) <= 0.25 and abs(down - want[1]) <= 0.25
            )
            verdict = Verdict.AGREES if agrees else Verdict.DISAGREES
            checks.append(SeamCheck(verdict, across, down))
        return checks
