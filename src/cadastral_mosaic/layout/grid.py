"""The connection grid: which fragment meets which, and where.

Connections can be declared by hand (``connect`` for full sheets,
``attach`` for strips and flaps) and the rest is searched: full sheets
on the grid of sections (``search``), then strips and declared flaps
(``strips``); seams are mended last (``mending``).
"""

from dataclasses import dataclass
from enum import Enum, auto

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.fragment import Key, MapFragment, split_full
from cadastral_mosaic.geometry import Side
from cadastral_mosaic.labels import label
from cadastral_mosaic.layout.mending import SeamMender
from cadastral_mosaic.layout.search import (
    Cell,
    Connection,
    LayoutReport,
    LayoutSearch,
    Position,
)
from cadastral_mosaic.layout.strips import (
    Attachment,
    FlapPlacer,
    FlapSide,
    StripPlacer,
)
from cadastral_mosaic.matching import Seam, SeamDirection, SeamKind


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


class ConnectionGrid:
    """Fragments of one archive, laid out by declared and found seams."""

    def __init__(
        self, fragments: list[MapFragment], config: Config = DEFAULT
    ) -> None:
        """Split the fragments into full sheets and strips."""
        self.config = config
        self.search = LayoutSearch(config)
        self.strip_placer = StripPlacer(config)
        self.flap_placer = FlapPlacer(config)
        self.mender = SeamMender(config)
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
        """Lay the fragments out: full sheets, strips, then attachments.

        Full sheets whose crossings run on clearly better off the grid
        move there first (StripPlacer.reconsider).
        """
        found = self.search.lay_out(self.full, self.connections)
        self.cells, self.report = found.cells, found.report
        self.placed, self.laid, self.seams = (
            found.placed,
            found.laid,
            found.seams,
        )
        self.seams, moved = self.strip_placer.reconsider(
            self.placed, self.seams, self.laid
        )
        for key in moved:  # off the grid now
            self.cells.pop(key, None)
        self.seams += self.strip_placer.add(
            self.strips, self.placed, self.laid
        )
        self.seams += self.flap_placer.place(
            self.strips, self.attachments, self.placed, self.laid
        )
        return self

    def mend_seams(self) -> "ConnectionGrid":
        """Line content up across each seam, bending the fragments."""
        self.laid, self.seams, self.bends = self.mender.mend(
            self.seams, self.placed, self.laid
        )
        return self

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
