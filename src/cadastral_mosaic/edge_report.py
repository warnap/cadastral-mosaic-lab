"""Report on every edge: how it matches the others, where each scan lies.

Every pair of fragments is compared before anything is joined: each
side of one with the meeting side of the other, the other in each of its
turns (full sheets upright or upside down, strips any quarter turn), by
the same rules the grid uses. Two full sheets meet near no shift: their
seam is scored like a candidate seam and is convincing unless weak (a
score below ``matching.min_score`` or fewer than ``min_crossings``). A
strip may lie anywhere along a side: it slides to where most crossings
run on and is convincing from ``strips.min_score`` beyond chance (sliding
tries many shifts, so chance alone needs that margin). A side's best
partner is a convincing one first, then the most crossings beyond
chance, then the highest correlation. A fragment fits nowhere when none
of its sides has a convincing partner. The report also says where the
grid put each scan, and why a scan was left out.
"""

from dataclasses import dataclass, field

from cadastral_mosaic.config import DEFAULT, Config
from cadastral_mosaic.fragment import Key, MapFragment
from cadastral_mosaic.frame.detection import FrameSummary
from cadastral_mosaic.geometry import SIDES, Side
from cadastral_mosaic.labels import label
from cadastral_mosaic.layout.grid import ConnectionGrid
from cadastral_mosaic.layout.search import variants
from cadastral_mosaic.matching import EdgeMatcher, SeamDirection
from cadastral_mosaic.pipeline import ArchiveRun
from cadastral_mosaic.workdir import number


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
    shift: int  # px the partner lies along the side
    crossings: int
    chance: float  # matched crossings beyond chance (sd)
    correlation: float  # windowed correlation at that shift
    score: float  # full sheets: the seam's score; strips: the chance
    slid: bool  # a strip slid along the side (else two full sheets)
    convincing: bool


@dataclass(frozen=True)
class ScanReport:
    """One scan: where the grid put it and its best match per side."""

    number: int
    full: bool  # a full sheet (else a strip or flap)
    turns: int | None = None  # as laid; None if not placed
    cell: tuple[float, float] | None = None  # in sections (full sheets)
    position: tuple[int, int] | None = None  # px of its top left corner
    placed_by: list[str] = field(default_factory=list)  # seam kinds
    reason: str = ""  # why it was not placed
    best: dict[Side, EdgeMatch] = field(default_factory=dict)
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


class EdgeReporter:
    """Compare every edge with every other and report on each scan."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep the thresholds of a convincing match."""
        self.config = config
        self.matcher = EdgeMatcher(config)
        self.least_chance = config.strips.min_score
        self.min_overlap = config.strips.min_overlap

    def report(self, run: ArchiveRun) -> EdgeReport:
        """Return the edge report of an archive's run."""
        grid = run.grid
        assert grid is not None
        best = self.best_matches(grid)
        summaries = {
            number(path): summary
            for path, summary in zip(run.paths, run.summaries, strict=True)
        }
        full = {fragment.number for fragment in grid.full}
        scans = [
            self._scan(
                fragment, grid, full, best.get(fragment.number, {}), summaries
            )
            for fragment in sorted(
                grid.fragments, key=lambda item: item.number
            )
        ]
        return EdgeReport(run.name, scans)

    def best_matches(
        self, grid: ConnectionGrid
    ) -> dict[int, dict[Side, EdgeMatch]]:
        """Return each fragment's best partner per side (as scanned)."""
        full = {fragment.number for fragment in grid.full}
        self._full = full
        turned: dict[Key, MapFragment] = {}
        for fragment in grid.fragments:
            turns = (0, 2) if fragment.number in full else (0, 1, 2, 3)
            turned |= variants([fragment], turns)
        best: dict[int, dict[Side, EdgeMatch]] = {}
        for first in grid.fragments:
            for key, second in turned.items():
                if key[0] == first.number:
                    continue
                for where in SeamDirection:
                    for match in self._compare(first, second, where):
                        mine = best.setdefault(match[0], {})
                        current = mine.get(match[1].side)
                        if current is None or self._rank(
                            match[1]
                        ) > self._rank(current):
                            mine[match[1].side] = match[1]
        return best

    def _compare(
        self, first: MapFragment, second: MapFragment, where: SeamDirection
    ) -> list[tuple[int, EdgeMatch]]:
        """Compare first's side with second's meeting side.

        Return the match as seen from each fragment (its own side as
        scanned and its partner's).
        """
        mine, theirs = where.sides
        first_edge, second_edge = first.edges[mine], second.edges[theirs]
        if first.number in self._full and second.number in self._full:
            seam = self.matcher.seam_between(first, second, where)
            shift, matched, chance = seam.shift, seam.crossings, seam.chance
            correlation, score = seam.correlation, seam.score
            slid, convincing = False, not self.matcher.is_weak(seam)
        else:
            first_length = first_edge.profile.size
            second_length = second_edge.profile.size
            least = round(self.min_overlap * min(first_length, second_length))
            shift, matched = self.matcher.slide(
                first_edge.crossings,
                second_edge.crossings,
                -(second_length - least),
                first_length - least,
            )
            chance = self.matcher.beyond_chance(
                first_edge.crossings, second_edge.crossings, shift, matched
            )
            correlation = self.matcher.correlation_at(
                first_edge, second_edge, shift
            )
            score, slid = chance, True
            convincing = chance >= self.least_chance
        scanned = as_scanned(theirs, second.turns)

        def seen(
            side: Side,
            partner: MapFragment,
            partner_side: Side,
            turns: int,
            along: int,
        ) -> EdgeMatch:
            return EdgeMatch(
                side,
                partner.number,
                partner_side,
                turns,
                along,
                matched,
                chance,
                correlation,
                score,
                slid,
                convincing,
            )

        return [
            (first.number, seen(mine, second, scanned, second.turns, shift)),
            (
                second.number,
                seen(scanned, first, mine, (4 - second.turns) % 4, -shift),
            ),
        ]

    @staticmethod
    def _rank(match: EdgeMatch) -> tuple[bool, float, float]:
        """Rank matches: convincing, crossings beyond chance, correlation."""
        return match.convincing, match.chance, match.correlation

    def _scan(
        self,
        fragment: MapFragment,
        grid: ConnectionGrid,
        full: set[int],
        best: dict[Side, EdgeMatch],
        summaries: dict[int, FrameSummary],
    ) -> ScanReport:
        """Return one scan's report."""
        placed: Key | None = next(
            (key for key in grid.placed if key[0] == fragment.number), None
        )
        fits = any(match.convincing for match in best.values())
        ordered = {side: best[side] for side in SIDES if side in best}
        is_full = fragment.number in full
        if placed is None:
            return ScanReport(
                fragment.number,
                is_full,
                reason=why_unplaced(summaries.get(fragment.number)),
                best=ordered,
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
            is_full,
            turns=placed[1],
            cell=None if cell is None else (cell[0] / 2, cell[1] / 2),
            position=grid.placed[placed],
            placed_by=kinds,
            best=ordered,
            fits=fits,
        )

    def text(self, report: EdgeReport) -> str:
        """Return the report as plain text tables."""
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
            turned = f" turned {90 * (scan.turns or 0)}°" if scan.turns else ""
            placed_by = ", ".join(scan.placed_by) or "alone"
            lines.append(
                f"  scan {scan.number:2d} {kind}:{cell} at {scan.position}"
                f"{turned} (by {placed_by})"
            )
        lines += [
            "",
            "Best match per side (sheets: seam score; strips: slid along, sd"
            " beyond chance; weak: not convincing):",
        ]
        for scan in report.scans:
            for side, match in scan.best.items():
                mark = "" if match.convincing else "  weak"
                turned = (
                    f" turned {90 * match.partner_turns}°"
                    if match.partner_turns
                    else ""
                )
                measure = (
                    f"slid {match.chance:4.1f} sd"
                    if match.slid
                    else f"score {match.score:5.2f}"
                )
                lines.append(
                    f"  scan {scan.number:2d} {label(side):6s} -> scan "
                    f"{match.partner:2d} {label(match.partner_side):6s}"
                    f"{turned}: {measure}, {match.crossings:2d} crossings"
                    f" ({match.chance:4.1f} sd), correlation"
                    f" {match.correlation:5.2f}, shift {match.shift:5d}{mark}"
                )
        nowhere = report.nowhere
        lines += [
            "",
            "Fits nowhere: "
            + (
                ", ".join(f"scan {scan}" for scan in nowhere)
                if nowhere
                else "none"
            ),
        ]
        return "\n".join(lines)


def as_scanned(side: Side, turns: int) -> Side:
    """Return which side as scanned a side of a turned fragment was.

    Turning clockwise by a quarter moves each side one step clockwise.
    """
    return SIDES[(SIDES.index(side) - turns) % 4]
