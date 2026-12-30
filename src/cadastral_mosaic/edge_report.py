"""Report on every edge: how it matches the others, where each scan lies.

Every pair of fragments is compared before anything is joined: each
side of one with the meeting side of the other, the other in each of its
turns (full sheets upright or upside down, strips any quarter turn), by
the rules the grid uses:

- two full sheets meet near no shift: their seam is scored like a
  candidate seam; it convinces when it is not weak and its crossings lie
  ``edge_report.sheet_chance`` beyond chance or number at least
  ``edge_report.sheet_crossings`` (a weak-looking pair of edges often has
  a few chance crossings);
- a strip may lie anywhere along a side: slid to where most crossings
  run on, it convinces from ``strips.min_score`` beyond chance (sliding
  tries many shifts, so chance alone needs that margin);
- a strip about as long as the other side may also lie flush with one of
  its ends, the crossings only refining it, as the grid fits strips: it
  convinces from ``strips.min_fit_crossings`` matched crossings.

Each side gets its best partner (convincing first, then crossings beyond
chance, then correlation) and the next best with another scan, to show
the margin. A scan fits nowhere when none of its sides has a convincing
partner. The report also says where the grid put each scan, and why a
scan was left out.
"""

from dataclasses import dataclass, field
from enum import Enum, auto

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.fragment import FragmentEdge, Key, MapFragment
from cadastral_mosaic.frame.detection import FrameSummary
from cadastral_mosaic.geometry import SIDES, Side
from cadastral_mosaic.labels import label
from cadastral_mosaic.layout.grid import ConnectionGrid
from cadastral_mosaic.layout.search import variants
from cadastral_mosaic.matching import EdgeMatcher, SeamDirection
from cadastral_mosaic.pipeline import ArchiveRun
from cadastral_mosaic.workdir import number


class MatchMethod(Enum):
    """How two edges were compared."""

    SEAM = auto()  # two full sheets, near no shift
    SLIDE = auto()  # a strip slid along the side
    FLUSH = auto()  # a strip flush with an end of the side


@dataclass(frozen=True)
class Measure:
    """Two edges compared: where they meet and how well."""

    shift: int  # px the second lies along the first
    crossings: int
    chance: float  # matched crossings beyond chance (sd)
    correlation: float  # windowed correlation at that shift
    score: float  # seam or fit score; for a slide, the chance
    method: MatchMethod
    convincing: bool


@dataclass(frozen=True)
class EdgeMatch:
    """How one side of a fragment continues on a side of another.

    ``partner_turns``: quarter turns clockwise of the partner for the
    sides to meet; ``partner_side`` is its side as scanned.
    """

    side: Side
    partner: int
    partner_side: Side
    partner_turns: int
    measure: Measure


@dataclass(frozen=True)
class SideMatches:
    """A side's best partner and the next best with another scan."""

    best: EdgeMatch
    runner_up: EdgeMatch | None = None


@dataclass(frozen=True)
class ScanReport:
    """One scan: where the grid put it and its best matches per side."""

    number: int
    full: bool  # a full sheet (else a strip or flap)
    turns: int | None = None  # as laid; None if not placed
    cell: tuple[float, float] | None = None  # in sections (full sheets)
    position: tuple[int, int] | None = None  # px of its top left corner
    placed_by: list[str] = field(default_factory=list)  # seam kinds
    reason: str = ""  # why it was not placed
    sides: dict[Side, SideMatches] = field(default_factory=dict)
    fits: bool = True  # some side has a convincing partner


@dataclass(frozen=True)
class EdgeReport:
    """The edge report of one archive."""

    archive: str
    scans: list[ScanReport]

    @property
    def nowhere(self) -> list[int]:
        """Return the scans whose sides match nothing convincingly."""
        return [scan.number for scan in self.scans if not scan.fits]


def why_unplaced(summary: FrameSummary | None) -> str:
    """Return why a scan was not placed, as far as known."""
    if summary is None:
        return "not in the archive"
    if summary.error:
        return summary.error
    if summary.frame is None:
        return f"no frame: {summary.reason}"
    if not summary.holds_map:
        return f"frame holds no map colour ({label(summary.status)})"
    status = label(summary.status)
    return f"not placed by the grid ({status}: {summary.reason})"


def as_scanned(side: Side, turns: int) -> Side:
    """Return which side as scanned a side of a turned fragment was.

    Turning clockwise by a quarter moves each side one step clockwise.
    """
    return SIDES[(SIDES.index(side) - turns) % 4]


def rank(match: EdgeMatch) -> tuple[bool, float, float]:
    """Rank matches: convincing, crossings beyond chance, correlation."""
    measure = match.measure
    return measure.convincing, measure.chance, measure.correlation


class EdgeReporter:
    """Compare every edge with every other and report on each scan."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep the thresholds of a convincing match."""
        self.config = config
        self.settings = config.edge_report
        self.strips = config.strips
        self.matcher = EdgeMatcher(config)

    def report(self, run: ArchiveRun) -> EdgeReport:
        """Return the edge report of an archive's run."""
        grid = run.grid
        assert grid is not None
        matches = self.side_matches(grid)
        summaries = {
            number(path): summary
            for path, summary in zip(run.paths, run.summaries, strict=True)
        }
        full = {fragment.number for fragment in grid.full}
        scans = [
            self._scan(
                fragment,
                grid,
                fragment.number in full,
                matches.get(fragment.number, {}),
                summaries,
            )
            for fragment in sorted(
                grid.fragments, key=lambda item: item.number
            )
        ]
        return EdgeReport(run.name, scans)

    def side_matches(
        self, grid: ConnectionGrid
    ) -> dict[int, dict[Side, SideMatches]]:
        """Return each fragment's best and next best partner per side."""
        full = {fragment.number for fragment in grid.full}
        turned: dict[Key, MapFragment] = {}
        for fragment in grid.fragments:
            turns = (0, 2) if fragment.number in full else (0, 1, 2, 3)
            turned |= variants([fragment], turns)
        found: dict[int, dict[Side, list[EdgeMatch]]] = {}
        for first in grid.fragments:
            for key, second in turned.items():
                if key[0] == first.number:
                    continue
                both_full = first.number in full and second.number in full
                for where in SeamDirection:
                    for owner, match in self._compare(
                        first, second, where, both_full
                    ):
                        sides = found.setdefault(owner, {})
                        sides.setdefault(match.side, []).append(match)
        return {
            owner: {
                side: self._best_two(side_found)
                for side, side_found in sides.items()
            }
            for owner, sides in found.items()
        }

    @staticmethod
    def _best_two(matches: list[EdgeMatch]) -> SideMatches:
        """Return the best match and the best one with another scan."""
        ordered = sorted(matches, key=rank, reverse=True)
        best = ordered[0]
        runner_up = next(
            (match for match in ordered if match.partner != best.partner),
            None,
        )
        return SideMatches(best, runner_up)

    def _compare(
        self,
        first: MapFragment,
        second: MapFragment,
        where: SeamDirection,
        both_full: bool,
    ) -> list[tuple[int, EdgeMatch]]:
        """Compare first's side with second's meeting side.

        Return each way of meeting as seen from both fragments (its own
        side as scanned and its partner's).
        """
        mine, theirs = where.sides
        if both_full:
            measures = [self._seam(first, second, where)]
        else:
            first_edge, second_edge = first.edges[mine], second.edges[theirs]
            measures = [self._slide(first_edge, second_edge)]
            measures += self._flush(first_edge, second_edge)
        scanned = as_scanned(theirs, second.turns)
        back = (4 - second.turns) % 4
        seen = []
        for measure in measures:
            mirrored = Measure(
                -measure.shift,
                measure.crossings,
                measure.chance,
                measure.correlation,
                measure.score,
                measure.method,
                measure.convincing,
            )
            seen.append(
                (
                    first.number,
                    EdgeMatch(
                        mine, second.number, scanned, second.turns, measure
                    ),
                )
            )
            seen.append(
                (
                    second.number,
                    EdgeMatch(scanned, first.number, mine, back, mirrored),
                )
            )
        return seen

    def _seam(
        self, first: MapFragment, second: MapFragment, where: SeamDirection
    ) -> Measure:
        """Score two full sheets meeting near no shift."""
        seam = self.matcher.seam_between(first, second, where)
        convincing = not self.matcher.is_weak(seam) and (
            seam.chance >= self.settings.sheet_chance
            or seam.crossings >= self.settings.sheet_crossings
        )
        return Measure(
            seam.shift,
            seam.crossings,
            seam.chance,
            seam.correlation,
            seam.score,
            MatchMethod.SEAM,
            convincing,
        )

    def _slide(self, first: FragmentEdge, second: FragmentEdge) -> Measure:
        """Slide one edge along the other to where most crossings run on."""
        first_length, second_length = first.profile.size, second.profile.size
        least = round(
            self.strips.min_overlap * min(first_length, second_length)
        )
        shift, matched = self.matcher.slide(
            first.crossings,
            second.crossings,
            -(second_length - least),
            first_length - least,
        )
        chance = self.matcher.beyond_chance(
            first.crossings, second.crossings, shift, matched
        )
        correlation = self.matcher.correlation_at(first, second, shift)
        return Measure(
            shift,
            matched,
            chance,
            correlation,
            chance,
            MatchMethod.SLIDE,
            chance >= self.strips.min_score,
        )

    def _flush(
        self, first: FragmentEdge, second: FragmentEdge
    ) -> list[Measure]:
        """Fit one edge flush with an end of the other, as strips are fit.

        About as long (within ``fit_size``): at the start; at least
        ``flush_share`` of the longer: at either end. The crossings only
        refine the shift.
        """
        first_length, second_length = first.profile.size, second.profile.size
        longer = max(first_length, second_length)
        if abs(first_length - second_length) <= self.strips.fit_size * longer:
            centres = [0]
        elif (
            min(first_length, second_length)
            >= self.strips.flush_share * longer
        ):
            centres = [0, first_length - second_length]
        else:
            return []
        length = min(first_length, second_length)
        measures = []
        for centre in centres:
            shift, matched = self.matcher.refine_shift(
                first.positions, second.positions, length, centre
            )
            chance = self.matcher.beyond_chance(
                first.crossings, second.crossings, shift, matched
            )
            correlation = self.matcher.correlation_at(first, second, shift)
            score = max(correlation, 0.0) + self.matcher.crossing_bonus(
                matched
            )
            measures.append(
                Measure(
                    shift,
                    matched,
                    chance,
                    correlation,
                    score,
                    MatchMethod.FLUSH,
                    matched >= self.strips.min_fit_crossings,
                )
            )
        return measures

    def _scan(
        self,
        fragment: MapFragment,
        grid: ConnectionGrid,
        full: bool,
        sides: dict[Side, SideMatches],
        summaries: dict[int, FrameSummary],
    ) -> ScanReport:
        """Return one scan's report."""
        placed: Key | None = next(
            (key for key in grid.placed if key[0] == fragment.number), None
        )
        fits = any(found.best.measure.convincing for found in sides.values())
        ordered = {side: sides[side] for side in SIDES if side in sides}
        if placed is None:
            return ScanReport(
                fragment.number,
                full,
                reason=why_unplaced(summaries.get(fragment.number)),
                sides=ordered,
                fits=fits,
            )
        cell = grid.cells.get(placed)
        kinds = sorted(
            {
                label(seam.kind)
                for seam in grid.seams
                if placed in (seam.first, seam.second)
            }
        )
        return ScanReport(
            fragment.number,
            full,
            turns=placed[1],
            cell=None if cell is None else (cell[0] / 2, cell[1] / 2),
            position=grid.placed[placed],
            placed_by=kinds,
            sides=ordered,
            fits=fits,
        )

    def text(self, report: EdgeReport) -> str:
        """Return the report as plain text."""
        lines = [f"Edge report: {report.archive}", "", "Where each scan lies:"]
        for scan in report.scans:
            kind = "sheet" if scan.full else "strip"
            if scan.position is None:
                lines.append(
                    f"  scan {scan.number:2d} {kind}: not placed,"
                    f" {scan.reason}"
                )
                continue
            cell = (
                ""
                if scan.cell is None
                else f" cell {scan.cell[0]:+.1f}, {scan.cell[1]:+.1f}"
            )
            turned = f" turned {90 * scan.turns}°" if scan.turns else ""
            placed_by = ", ".join(scan.placed_by) or "alone"
            lines.append(
                f"  scan {scan.number:2d} {kind}:{cell} at {scan.position}"
                f"{turned} (by {placed_by})"
            )
        lines += [
            "",
            "Best partner per side, then the next best with another scan",
            "(seam: two sheets near no shift; slide: a strip slid along;"
            " flush: a strip fit to an end; weak: not convincing):",
        ]
        for scan in report.scans:
            for side, found in scan.sides.items():
                lines.append(
                    f"  scan {scan.number:2d} {label(side):6s} -> "
                    + self._describe(found.best)
                )
                if found.runner_up is not None:
                    lines.append(
                        "                 next "
                        + self._describe(found.runner_up)
                    )
        nowhere = report.nowhere
        listed = ", ".join(f"scan {scan}" for scan in nowhere) or "none"
        lines += ["", f"Fits nowhere: {listed}"]
        return "\n".join(lines)

    @staticmethod
    def _describe(match: EdgeMatch) -> str:
        """Return one match as a line: partner, method, evidence."""
        measure = match.measure
        turned = (
            f" turned {90 * match.partner_turns}°"
            if match.partner_turns
            else ""
        )
        mark = "" if measure.convincing else "  weak"
        return (
            f"scan {match.partner:2d} {label(match.partner_side):6s}{turned}:"
            f" {label(measure.method)} score {measure.score:5.2f},"
            f" {measure.crossings:2d} crossings ({measure.chance:4.1f} sd),"
            f" correlation {measure.correlation:5.2f},"
            f" shift {measure.shift:5d}{mark}"
        )
