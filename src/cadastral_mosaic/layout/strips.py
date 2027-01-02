"""Add strips and declared flaps to the full sheets laid out on the grid.

Strips are added one by one, the most certain first: each in each of its
turns, along each built side (edges of placed fragments on one line),
where it overlaps none and its crossings match beyond chance by
``min_score``. Full sheets laid on the grid get the same chance first
(StripPlacer.reconsider): a sheet whose map lies off its frame's section
moves where its crossings run on clearly better. A strip as long as a
sheet's side whose seam is mostly blank is fitted flush with it where at
least ``min_fit_crossings`` crossings run on (kind "fit", to be
checked). Attached flaps the ink could not place go where they were
declared (a side of one sheet), aligned with its frame (kind "layout").
"""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from enum import Enum, auto

import numpy as np

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.fragment import Key, MapFragment
from cadastral_mosaic.geometry import Side
from cadastral_mosaic.layout.search import Position, variants
from cadastral_mosaic.matching import (
    EdgeMatcher,
    Seam,
    SeamDirection,
    SeamKind,
)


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


@dataclass(frozen=True)
class Attachment:
    """A strip or flap declared to lie on a side of a full sheet."""

    sheet: int  # scan number of the sheet
    side: FlapSide
    turns: int = 0  # quarter turns clockwise that set the strip upright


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


class Placer:
    """What strips and flaps share: the matcher and the overlap check."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep the strip parameters."""
        self.config = config
        self.settings = config.strips
        self.matcher = EdgeMatcher(config)

    def overlaps(
        self,
        fragment: MapFragment,
        position: Position,
        placed: dict[Key, Position],
        laid: dict[Key, MapFragment],
    ) -> bool:
        """Whether a fragment at a position overlaps a placed one too much."""
        left, top = position
        width, height = fragment.size
        for key, (other_left, other_top) in placed.items():
            other_width, other_height = laid[key].size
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


class StripPlacer(Placer):
    """Add strips where their crossings run on, or flush with an edge."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep the strip parameters and the cost of a turn."""
        super().__init__(config)
        self.turn_cost = config.grid.turn_cost

    def add(
        self,
        strips: list[MapFragment],
        placed: dict[Key, Position],
        laid: dict[Key, MapFragment],
    ) -> list[Seam]:
        """Add the strips to ``placed`` and ``laid``; return their seams."""
        return [seam for seam, _, _ in self._add(strips, placed, laid)]

    def built_sides(
        self, placed: dict[Key, Position], laid: dict[Key, MapFragment]
    ) -> list[BuiltSide]:
        """Group the edges of the placed fragments by the line they lie on."""
        tolerance = self.config.matching.cross_match
        edges: dict[tuple[Side, int], list[tuple[Key, int, int]]] = {}
        for key, (left, top) in placed.items():
            width, height = laid[key].size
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
                laid[key].edges[side].crossings
                + np.array([begin - start, 0.0])
                for key, begin, _ in members
            ]
            table = (
                np.concatenate(crossings) if crossings else np.zeros((0, 2))
            )
            table = table[np.argsort(table[:, 0])]
            built.append(BuiltSide(side, line, start, table, members))
        return built

    def _add(
        self,
        strips: list[MapFragment],
        placed: dict[Key, Position],
        laid: dict[Key, MapFragment],
    ) -> Iterator[tuple[Seam, MapFragment, Position]]:
        """Add the strips one by one, the most certain first; yield each.

        A strip goes where its crossings match beyond chance
        (``min_score``, kind "strip"). Failing that it is fitted
        flush with the start or end of a sheet on a built side, the
        crossings only refining it: the most matched crossings win, then
        the score, a turned strip less ``turn_cost`` (kind "fit").
        """
        turned = variants(strips, (0, 1, 2, 3))
        left = {strip.number for strip in strips}
        while left:
            sides = self.built_sides(placed, laid)
            candidates = [
                strip for strip in turned.values() if strip.number in left
            ]
            chosen = self._strong(candidates, sides, placed, laid)
            if chosen is None:
                chosen = self._fitted(candidates, sides, placed, laid)
            if chosen is None:
                return
            seam, strip, position = chosen
            placed[strip.key] = position
            laid[strip.key] = strip
            left.discard(strip.number)
            yield seam, strip, position

    def _strong(
        self,
        strips: list[MapFragment],
        sides: list[BuiltSide],
        placed: dict[Key, Position],
        laid: dict[Key, MapFragment],
    ) -> tuple[Seam, MapFragment, Position] | None:
        """Return the strip whose crossings match best beyond chance."""
        strong = None
        for strip in strips:
            found = self.best_slide(strip, sides, placed, laid)
            if found is None:
                continue
            seam, position = found
            if seam.score >= self.settings.min_score and (
                strong is None or seam.score > strong[0].score
            ):
                strong = (seam, strip, position)
        return strong

    def best_slide(
        self,
        fragment: MapFragment,
        sides: list[BuiltSide],
        placed: dict[Key, Position],
        laid: dict[Key, MapFragment],
    ) -> tuple[Seam, Position] | None:
        """Return where a fragment's crossings run on best along a side.

        Slid along each built side, where it overlaps no placed fragment;
        None if its crossings run on nowhere.
        """
        best = None
        for side in sides:
            seam, position = self._slide_on(side, fragment, laid)
            if (
                seam is not None
                and position is not None
                and (best is None or seam.score > best[0].score)
                and not self.overlaps(fragment, position, placed, laid)
            ):
                best = (seam, position)
        return best

    def reconsider(
        self,
        placed: dict[Key, Position],
        seams: list[Seam],
        laid: dict[Key, MapFragment],
    ) -> tuple[list[Seam], set[Key]]:
        """Move full sheets whose crossings run on clearly better elsewhere.

        A sheet's map may lie off its frame's section (a title sheet with
        part of the next section). Each sheet laid on the grid is slid
        along the sides of the others like a strip; it moves when its
        crossings there match beyond chance by ``min_score`` and beat the
        best of its grid seams (their ``chance``) by ``margin``. Declared
        sheets stay. Return the seams, the moved sheet's replaced by its
        strip seam, and the sheets moved; ``placed`` is changed in place.
        """
        moved: set[Key] = set()
        for key in list(placed):
            own = [seam for seam in seams if key in (seam.first, seam.second)]
            if any(seam.declared for seam in own):
                continue
            evidence = max((seam.chance for seam in own), default=-1.0)
            others = {
                other: at for other, at in placed.items() if other != key
            }
            sides = self.built_sides(others, laid)
            found = self.best_slide(laid[key], sides, others, laid)
            if found is None:
                continue
            seam, position = found
            distance = max(
                abs(new - old)
                for new, old in zip(position, placed[key], strict=True)
            )
            if (
                distance > self.config.matching.cross_match
                and seam.score >= self.settings.min_score
                and seam.score >= evidence + self.settings.margin
            ):
                placed[key] = position
                seams = [other for other in seams if other not in own]
                seams.append(seam)
                moved.add(key)
        return seams, moved

    def _fitted(
        self,
        strips: list[MapFragment],
        sides: list[BuiltSide],
        placed: dict[Key, Position],
        laid: dict[Key, MapFragment],
    ) -> tuple[Seam, MapFragment, Position] | None:
        """Return the strip that fits flush best: most crossings, score."""
        fitted = None
        for strip in strips:
            turn = self.turn_cost if strip.turns else 0.0
            for side in sides:
                for seam, position in self._fits_on(side, strip, laid):
                    if self.overlaps(strip, position, placed, laid):
                        continue
                    rank = (seam.crossings, seam.score - turn)
                    if fitted is None or rank > fitted[0]:
                        fitted = (rank, (seam, strip, position))
        return fitted[1] if fitted is not None else None

    def _on_side(
        self,
        side: BuiltSide,
        strip: MapFragment,
        shift: int,
        laid: dict[Key, MapFragment],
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
        sheet = laid[key]
        offset = along - begin  # the strip along that fragment
        if side.side.is_far:
            pair, shift = (sheet, strip), offset
        else:
            pair, shift = (strip, sheet), -offset
        return self._profile_seam(pair, side.side, shift), position

    def _profile_seam(
        self, pair: tuple[MapFragment, MapFragment], side: Side, shift: int
    ) -> Seam:
        """Return the seam of a pair by their profiles' correlation."""
        first, second = pair
        where = (
            SeamDirection.BELOW if side.is_horizontal else SeamDirection.RIGHT
        )
        mine, theirs = where.sides
        scores, windows = self.matcher.scores_at(
            first.edges[mine].profile,
            second.edges[theirs].profile,
            np.array([shift]),
        )
        correlation = float(scores[0])
        return Seam(
            first.key,
            second.key,
            where,
            shift,
            correlation,
            correlation,
            windows=int(windows[0]),
        )

    def _slide_on(
        self,
        side: BuiltSide,
        strip: MapFragment,
        laid: dict[Key, MapFragment],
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
        seam, position = self._on_side(side, strip, shift, laid)
        score = self.matcher.beyond_chance(
            side.crossings, mine, shift, matched
        )
        return replace(
            seam, score=score, crossings=matched, kind=SeamKind.STRIP
        ), position

    def _fits_on(
        self,
        side: BuiltSide,
        strip: MapFragment,
        laid: dict[Key, MapFragment],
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
                seam, position = self._on_side(side, strip, shift, laid)
                bonus = self.matcher.crossing_bonus(matched)
                score = max(seam.correlation, 0.0) + bonus
                yield (
                    replace(
                        seam, score=score, crossings=matched, kind=SeamKind.FIT
                    ),
                    position,
                )


class FlapPlacer(Placer):
    """Put declared flaps the ink could not place where declared."""

    def place(
        self,
        strips: list[MapFragment],
        attachments: dict[int, "Attachment"],
        placed: dict[Key, Position],
        laid: dict[Key, MapFragment],
    ) -> list[Seam]:
        """Put attached strips the ink could not place where declared.

        The strip goes on that side of its sheet, aligned with it, where
        it overlaps no placed fragment. A strip whose length along the
        seam is off the sheet's side by more than ``fit_size`` (at least
        ``flush_share`` of it) was scanned at another size: it is scaled
        to the side's length when more lines then run on across the seam.
        """
        used = []
        done = {key[0] for key in placed}
        for strip in strips:
            if strip.number in done or strip.number not in attachments:
                continue
            attachment = attachments[strip.number]
            key = (attachment.sheet, 0)
            if key not in placed:
                continue
            sheet, at = laid[key], placed[key]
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
            if not self.overlaps(flap, position, placed, laid):
                placed[flap.key] = position
                laid[flap.key] = flap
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
        mine = side.sheet_side
        before = Side.LEFT if mine.is_horizontal else Side.TOP
        length = sheet.size[0] if mine.is_horizontal else sheet.size[1]
        centre = strip.cut.get(before, 0) - sheet.cut.get(before, 0)
        shift, matched = self.matcher.refine_shift(
            sheet.edges[mine].crossings,
            strip.edges[mine.opposite].crossings,
            length,
            centre,
        )
        position = self._beside(sheet, strip, side, at, shift)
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

    @staticmethod
    def _beside(
        sheet: MapFragment,
        strip: MapFragment,
        side: FlapSide,
        at: Position,
        shift: int,
    ) -> Position:
        """Return where a strip lies beside a sheet at ``at``, ``shift`` along.

        Beyond the sheet's frame line, both aligned on their frames before
        any cut.
        """
        left, top = at
        width, height = sheet.size
        strip_width, strip_height = strip.size
        sheet_cut, strip_cut = sheet.cut, strip.cut
        return {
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
