"""Figures for inspecting each stage: frames, ink, mosaic, boundary."""

import itertools
import textwrap
from dataclasses import dataclass
from enum import Enum, auto
from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from mpl_toolkits.axes_grid1 import make_axes_locatable
from PIL import Image
from scipy import ndimage

from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT
from cadastral_mosaic.content import Laid, Placed, VillageArea, mosaic_images
from cadastral_mosaic.frame.detection import (
    FrameDetector,
    FrameResult,
    FrameStatus,
)
from cadastral_mosaic.frame.ink_check import InkCheck
from cadastral_mosaic.geometry import (
    CORNERS,
    SIDES,
    Corner,
    Side,
    outward_normal,
)
from cadastral_mosaic.labels import label
from cadastral_mosaic.layout.grid import Verdict
from cadastral_mosaic.matching import SeamDirection
from cadastral_mosaic.pipeline import SeamPlace
from cadastral_mosaic.scan import PixelClasses
from cadastral_mosaic.warping import rectify


class ImageStyle(Enum):
    """How an intermediate image is drawn."""

    RGB = auto()  # colour as it is
    GREY = auto()  # 0 to 1 in grey
    INK = auto()  # 0 to 1 dark on white, like a mask
    NEGATIVE = auto()  # 0 to 1 bright on black: faint ink stands out


@dataclass(frozen=True)
class ClassProfiles:
    """Per bar across a scan: shares of colour, ink and white paper.

    ``tint`` is the mean colour of the coloured pixels of each bar,
    ``transitions`` how often the first dark pixel seen from the sides
    falls in it, ``centres`` where the bars lie (px).
    """

    colour: np.ndarray
    ink: np.ndarray
    white: np.ndarray
    transitions: np.ndarray
    tint: np.ndarray
    centres: np.ndarray

    def lanes(self) -> list[tuple[str, np.ndarray, str | np.ndarray]]:
        """Return the charts to draw: title, values and bar colours."""
        return [
            ("colour", self.colour, self.tint),
            ("ink", self.ink, "0.2"),
            ("white", self.white, "0.75"),
            ("transitions", self.transitions, "#0891b2"),
        ]


class FramePlots:
    """Figures of one scan's frame detection."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Build the detector the figures explain."""
        self.config = config
        self.settings = config.plotting
        self.detector = FrameDetector(config)

    def _pixels(self, share: float, shape: tuple[int, ...]) -> int:
        return max(1, round(share * min(shape[:2])))

    def title(self, name: str, result: FrameResult) -> str:
        """Return a scan's figure title: status, reasons, frame, cover."""
        frame = result.frame
        corners = (
            None
            if frame is None
            else [(round(column), round(row)) for column, row in frame]
        )
        cover = " ".join(
            f"{label(side)}:{value:.2f}"
            for side, value in result.cover.items()
        )
        return (
            f"{name}: {label(result.status)} {result.reason}"
            f"\nframe {corners}  cover {cover}"
        )

    def render(
        self,
        scan: np.ndarray,
        result: FrameResult,
        name: str,
        folder: str | None = None,
    ) -> tuple[list[bytes], list[str]]:
        """Draw the overview and corner figures as JPEG thumbnails.

        With ``folder`` the full figures are saved there as PNG. Return
        the thumbnails and the files saved.
        """
        plt.switch_backend("Agg")
        drawn, files = [], []
        for part, figure in (
            ("overview", self.overview(result, self.title(name, result))),
            ("corners", self.corners(scan, result, f"{name}: corners")),
        ):
            if figure is None:
                continue
            buffer = BytesIO()
            figure.savefig(buffer, format="png", dpi=figure.dpi)
            plt.close(figure)
            if folder is not None:
                file = Path(folder) / f"{name.replace(' ', '_')}_{part}.png"
                file.write_bytes(buffer.getvalue())
                files.append(str(file))
            with Image.open(buffer) as full:
                small = full.convert("RGB")
                small.thumbnail(
                    (self.settings.thumbnail, self.settings.thumbnail * 4)
                )
                thumbnail = BytesIO()
                small.save(thumbnail, format="jpeg", quality=80)
            drawn.append(thumbnail.getvalue())
        return drawn, files

    def stages(
        self, scan: np.ndarray
    ) -> list[tuple[str, np.ndarray, ImageStyle]]:
        """Return every stage of the image editing on the working copy.

        Each stage: a title, the image and how to draw it. The ink is
        extracted from the working copy here (the analysis uses the scan
        itself; the stroke width follows the resolution).
        """
        preparer = self.detector.preparer
        rgb, _ = preparer.work_copy(scan)
        sheet = preparer.sheet(rgb)
        paper = preparer.paper_colour(rgb, sheet)
        shown = rgb.astype(np.float32) / 255
        shown[~sheet] = (1, 0, 1)
        balanced = preparer.colours.balance(rgb, paper)
        flat = preparer.flatten(balanced)
        sharp = preparer.sharpen(flat)
        inner = preparer.inner(sheet)
        dark = preparer.towards_black(sharp, inner)
        classes = preparer.pixel_classes(balanced, sheet, inner, dark)
        background = preparer.paper_background(balanced)
        return [
            ("scan (working copy)", rgb, ImageStyle.RGB),
            ("1. black background set aside (magenta)", shown, ImageStyle.RGB),
            ("2. white balance on the paper colour", balanced, ImageStyle.RGB),
            (
                "3. paper colour everywhere (max filter)",
                background,
                ImageStyle.RGB,
            ),
            ("4. flattened: divided by the paper", flat, ImageStyle.RGB),
            ("5. sharpened (unsharp mask)", sharp, ImageStyle.RGB),
            ("6. towards black: dark, no hue", dark, ImageStyle.INK),
            (
                "7. classes: colour, ink (black), white",
                self._classes_drawn(balanced, classes, sheet),
                ImageStyle.RGB,
            ),
            *self._ink_stages(rgb, paper, dark),
        ]

    @staticmethod
    def _classes_drawn(
        balanced: np.ndarray, classes: PixelClasses, sheet: np.ndarray
    ) -> np.ndarray:
        """Return the pixel classes: colour, ink black, white, magenta off."""
        drawn = np.ones_like(balanced) * 0.85
        drawn[classes.white] = 1
        drawn[classes.colour] = balanced[classes.colour]
        drawn[classes.ink] = 0
        drawn[~sheet] = (1, 0, 1)
        return drawn

    def _ink_stages(
        self, rgb: np.ndarray, paper: np.ndarray, dark: np.ndarray
    ) -> list[tuple[str, np.ndarray, ImageStyle]]:
        """Return the ink extraction step by step, and negatives."""
        inks = self.detector.inks
        ink = inks.steps(rgb, paper)
        counted = inks.counted(ink.ink)
        return [
            (
                "ink a. lightness of the balanced scan",
                ink.lightness,
                ImageStyle.GREY,
            ),
            (
                "ink b. closing: strokes filled in",
                ink.closing,
                ImageStyle.GREY,
            ),
            (
                "ink c. black top-hat: closing - lightness",
                ink.top_hat,
                ImageStyle.INK,
            ),
            ("ink d. own hue: not ink", ink.hued, ImageStyle.INK),
            (
                "ink e. ink layer (top-hat without hue)",
                ink.ink,
                ImageStyle.INK,
            ),
            ("ink f. counted as ink", counted, ImageStyle.INK),
            ("negative: towards black", dark, ImageStyle.NEGATIVE),
            ("negative: black top-hat", ink.top_hat, ImageStyle.NEGATIVE),
            ("negative: ink layer", ink.ink, ImageStyle.NEGATIVE),
            ("negative: counted as ink", counted, ImageStyle.NEGATIVE),
        ]

    def show_stages(self, scan: np.ndarray, title: str) -> None:
        """Draw every stage of the image editing of one scan."""
        steps = self.stages(scan)
        columns = 4
        rows = -(-len(steps) // columns)
        height, width = steps[0][1].shape[:2]
        size = 24 / columns
        figure, axes = plt.subplots(
            rows,
            columns,
            figsize=(24, rows * size * height / width + 0.6 * rows),
        )
        for axis in axes.flat:
            axis.axis("off")
        for axis, (name, image, style) in zip(axes.flat, steps, strict=False):
            draw_image(axis, image, style)
            axis.set_title(name, fontsize=10)
        figure.suptitle(title)
        figure.tight_layout()
        plt.show()
        plt.close(figure)

    def corner_profile(
        self,
        lightness: np.ndarray,
        frame: np.ndarray,
        corner: int,
        neighbour: int,
        short: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the lightness across a side next to a corner.

        Taken ``profile_from`` of the shorter side along the side from
        the corner, out to ``profile_reach`` either way; at each step the
        darkest of a band ``profile_band`` wide along the side, so a line
        slightly tilted still shows. Return the distances from the side
        (outside negative) and the lightness there.
        """
        settings = self.settings
        short = short or min(lightness.shape)
        point, other = frame[corner], frame[neighbour]
        along = (other - point) / np.linalg.norm(other - point)
        normal = np.array([-along[1], along[0]])
        if (frame.mean(axis=0) - point) @ normal < 0:
            normal = -normal  # pointing into the frame
        base = point + settings.profile_from * short * along
        reach = round(settings.profile_reach * short)
        distance = np.arange(-reach, reach + 1, dtype=float)
        band = np.arange(
            -settings.profile_band * short, settings.profile_band * short + 1
        )
        centre = base + distance[:, None] * normal
        columns = centre[:, 0:1] + band * along[0]
        rows = centre[:, 1:2] + band * along[1]
        values = ndimage.map_coordinates(
            lightness, [rows, columns], order=1, cval=0
        )
        return distance, values.min(axis=1)

    def corners(
        self, scan: np.ndarray, result: FrameResult, title: str
    ) -> Figure | None:
        """Draw each corner close up: the scan, its ink, around, lightness.

        Per corner a row: the scan around it with the corner marked, the
        same as an ink negative, a wider ink negative with the frame, and
        the lightness across both sides meeting there.
        """
        if result.frame is None:
            return None
        figure, axes = plt.subplots(4, 4, figsize=(20, 20))
        for index, row in enumerate(axes):
            self._corner_row(row, scan, result, index)
        figure.suptitle(title)
        figure.tight_layout()
        return figure

    def _corner_row(
        self,
        row: np.ndarray,
        scan: np.ndarray,
        result: FrameResult,
        index: int,
    ) -> None:
        """Draw one corner's row of close-ups (see corners)."""
        frame = np.asarray(result.frame, dtype=float)
        short = min(scan.shape[:2])
        near = round(self.settings.close_up * short)
        wide = round(self.settings.surrounding * short)
        ink, lightness, local = self._corner_layers(scan, result, index, wide)
        name = CORNERS[index]
        share = (result.ink_check.corners if result.ink_check else {}).get(
            name
        )
        inked = "" if share is None else f"  corner inked {share:.0%}"
        cut, (left, top) = window(scan, frame[index], near)
        row[0].imshow(cut)
        row[0].set_title(f"{label(name)}{inked}")
        cut, _ = window(ink, local[index], near)
        row[1].imshow(cut, cmap="magma", vmin=0, vmax=1)
        row[1].set_title("ink negative")
        for axis in row[:2]:
            axis.plot(
                frame[index][0] - left,
                frame[index][1] - top,
                "c+",
                ms=20,
                mew=2,
            )
        self._around(row[2], ink, local, index, wide)
        self._across(row[3], lightness, local, index, short)

    def _corner_layers(
        self, scan: np.ndarray, result: FrameResult, index: int, wide: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the ink and lightness around a corner, and the frame there.

        Only around the corner (fast); the frame in that window's px.
        """
        inks = self.detector.inks
        frame = np.asarray(result.frame, dtype=float)
        piece, origin = window(scan, frame[index], wide + wide // 4)
        ink = inks.steps(piece, result.paper, max(scan.shape[:2])).ink
        lightness = 1 - inks.darkness(piece, result.paper)
        return ink, lightness, frame - origin

    @staticmethod
    def _around(
        axis: Axes, ink: np.ndarray, local: np.ndarray, index: int, wide: int
    ) -> None:
        """Draw a wider ink negative around a corner, the frame cyan."""
        cut, (left, top) = window(ink, local[index], wide)
        axis.imshow(cut, cmap="magma", vmin=0, vmax=1)
        closed = np.vstack([local, local[:1]]) - (left, top)
        axis.plot(closed[:, 0], closed[:, 1], "c-", lw=1, alpha=0.6)
        axis.set_xlim(0, cut.shape[1])
        axis.set_ylim(cut.shape[0], 0)
        axis.set_title("around (frame cyan)")

    def _across(
        self,
        axis: Axes,
        lightness: np.ndarray,
        local: np.ndarray,
        index: int,
        short: int,
    ) -> None:
        """Draw the lightness across both sides meeting at a corner."""
        for neighbour in ((index - 1) % 4, (index + 1) % 4):
            side = next(
                side
                for side in SIDES
                if set(side.corners) == {index, neighbour}
            )
            distance, values = self.corner_profile(
                lightness, local, index, neighbour, short
            )
            axis.plot(
                distance, values, lw=1, label=f"across side {label(side)}"
            )
        axis.axvline(0, color="c", lw=1)
        axis.set_ylim(0, 1.05)
        axis.set_xlabel("px from the side (outside < 0)")
        axis.set_title("min lightness across")
        axis.legend(loc="lower right")

    def class_profiles(self, result: FrameResult, axis: int) -> ClassProfiles:
        """Per bar: shares of colour, ink, white paper; tint; transitions."""
        work = result.work
        sheet, balanced = work.sheet, work.balanced
        size = sheet.shape[1 - axis]
        bar = self._pixels(self.settings.bar, sheet.shape)
        usable = size // bar * bar

        def per_bar(values: np.ndarray) -> np.ndarray:
            return values[:usable].reshape(-1, bar).sum(axis=1)

        total = np.maximum(per_bar(sheet.sum(axis=axis)), 1)

        def share(mask: np.ndarray) -> np.ndarray:
            return per_bar(mask.sum(axis=axis)) / total

        colour = work.classes.colour
        count = np.maximum(per_bar(colour.sum(axis=axis)), 1)
        tint = np.stack(
            [
                per_bar(
                    np.where(colour, balanced[..., channel], 0).sum(axis=axis)
                )
                / count
                for channel in range(3)
            ],
            axis=1,
        ).clip(0, 1)
        sides, index = (
            ((Side.LEFT, Side.RIGHT), 0)
            if axis == 0
            else ((Side.TOP, Side.BOTTOM), 1)
        )
        positions = np.concatenate(
            [first_hits(work.dark, side)[:, index] for side in sides]
        )
        counts = per_bar(np.bincount(positions, minlength=size))
        return ClassProfiles(
            colour=share(colour),
            ink=share(work.classes.ink),
            white=share(work.classes.white),
            transitions=counts / max(counts.max(), 1),
            tint=tint,
            centres=np.arange(usable // bar) * bar + bar / 2,
        )

    def ink_view(self, axis: Axes, result: FrameResult) -> None:
        """Draw the extracted ink with the frame as the ink check saw it.

        Ink is dark on white. Sides: cyan inked, orange too little ink or
        a long gap, dotted along the sheet's edge (not checked). Corners:
        green inked on both arms, orange not. A dashed magenta line marks
        an inked parallel line found beyond a side.
        """
        display = self.settings.frame_display
        ink = result.ink_view
        height, width = ink.shape
        axis.imshow(
            255 - ink[::display, ::display],
            cmap="gray",
            vmin=0,
            vmax=255,
            extent=(0, width, height, 0),
        )
        corners, check = result.corners, result.ink_check
        if corners is None or check is None:
            proposal = result.found.proposal
            if proposal is not None:
                outline = np.vstack([proposal, proposal[:1]])
                axis.plot(outline[:, 0], outline[:, 1], "r--", lw=1.2)
            axis.set_title("ink (no frame checked)")
            axis.axis("off")
            return
        for side in SIDES:
            self._checked_side(axis, corners, check, side, result.work.scale)
        self._corner_rings(axis, corners, check.corners, 8)
        sides = " ".join(
            f"{label(side)}:{found.support:.0%}"
            for side, found in check.sides.items()
        )
        axis.set_title(f"ink  sides {sides}", fontsize=10)
        axis.set_xlim(0, width)
        axis.set_ylim(height, 0)
        axis.axis("off")

    def _checked_side(
        self,
        axis: Axes,
        corners: np.ndarray,
        check: InkCheck,
        side: Side,
        scale: float,
    ) -> None:
        """Draw a side as the ink check saw it, and a line beyond it."""
        first, second = side.corners
        found = check.sides.get(side)
        if found is None:
            colour, style = "c", ":"
        else:
            good = self.detector.verifier.side_is_inked(found)
            colour, style = ("c" if good else "orange"), "-"
        axis.plot(
            corners[[first, second], 0],
            corners[[first, second], 1],
            style,
            color=colour,
            lw=1.5,
        )
        distance = check.outer.get(side)
        if distance is not None:
            shift = outward_normal(corners, side) * distance * scale
            start, stop = corners[first] + shift, corners[second] + shift
            axis.plot(
                [start[0], stop[0]],
                [start[1], stop[1]],
                "--",
                color="m",
                lw=1.2,
            )

    def _corner_rings(
        self,
        axis: Axes,
        corners: np.ndarray,
        shares: dict[Corner, float],
        size: int,
    ) -> None:
        """Ring each corner checked: green inked on both arms, orange not."""
        for index, name in enumerate(CORNERS):
            share = shares.get(name)
            if share is not None:
                good = share >= self.config.ink_check.min_corner_ink
                axis.plot(
                    *corners[index],
                    "o",
                    ms=size,
                    mfc="none",
                    mec="lime" if good else "orange",
                    mew=2,
                )

    def overview(self, result: FrameResult, title: str) -> Figure:
        """Draw a scan's lines, frame, class charts and straightened map."""
        display = self.settings.frame_display
        height, width = result.work.sheet.shape
        figure, (image, ink_axis, crop) = plt.subplots(1, 3, figsize=(32, 10))
        self._class_charts(image, result)
        image.set_facecolor("magenta")
        shown = np.dstack([result.work.balanced, result.shown])
        image.imshow(shown[::display, ::display], extent=(0, width, height, 0))
        self._segments(image, result)
        self._frame_drawn(image, result)
        if result.kept.any():
            image.contour(
                result.kept[::display, ::display],
                [0.5],
                colors="m",
                extent=(0, width, 0, height),
                origin="upper",
            )
        image.set_xlim(0, width)
        image.set_ylim(height, 0)
        self.ink_view(ink_axis, result)
        self._straightened(crop, result)
        figure.suptitle(title)
        return figure

    def _class_charts(self, image: Axes, result: FrameResult) -> None:
        """Chart colour, ink and paper per column (above) and row (right).

        Lines mark the frame's sides.
        """
        divider = make_axes_locatable(image)
        corners = result.corners
        bar = self._pixels(self.settings.bar, result.work.sheet.shape)
        columns = self.class_profiles(result, 0)
        for name, values, colour in reversed(columns.lanes()):
            above = divider.append_axes(
                "top", size="9%", pad=0.04, sharex=image
            )
            above.bar(columns.centres, values, width=bar, color=colour)
            above.set_ylim(0, 1)
            above.set_ylabel(name, rotation=0, ha="right", fontsize=8)
            above.tick_params(labelbottom=False, labelleft=False)
            if corners is not None:
                for column in (corners[[0, 3], 0], corners[[1, 2], 0]):
                    above.axvline(column.mean(), color="c", lw=0.8)
        rows = self.class_profiles(result, 1)
        for name, values, colour in rows.lanes():
            beside = divider.append_axes(
                "right", size="6%", pad=0.04, sharey=image
            )
            beside.barh(rows.centres, values, height=bar, color=colour)
            beside.set_xlim(0, 1)
            beside.set_title(name, fontsize=8, rotation=90)
            beside.tick_params(labelleft=False, labelbottom=False)
            if corners is not None:
                for row in (corners[[0, 1], 1], corners[[2, 3], 1]):
                    beside.axhline(row.mean(), color="c", lw=0.8)

    @staticmethod
    def _segments(image: Axes, result: FrameResult) -> None:
        """Draw the line segments: chosen frame lines lime, the rest red.

        One collection per kind: thousands of segments stay cheap to draw.
        """
        candidates = [
            line for side in result.found.lines.values() for line in side
        ]
        for chosen, colour, line_width in (
            (False, "red", 0.5),
            (True, "lime", 1.5),
        ):
            groups = [
                line.segments for line in candidates if line.chosen == chosen
            ]
            if groups:
                pieces = list(np.vstack(groups).reshape(-1, 2, 2))
                image.add_collection(
                    LineCollection(
                        pieces, colors=colour, linewidths=line_width
                    )
                )

    def _frame_drawn(self, image: Axes, result: FrameResult) -> None:
        """Draw the frame (cyan, orange where the ink fails) and corners.

        A rejected proposal is drawn dashed red: shown, not cut out.
        """
        proposal = result.found.proposal
        if proposal is not None:
            outline = np.vstack([proposal, proposal[:1]])
            image.plot(outline[:, 0], outline[:, 1], "r--", lw=1.2)
        corners = result.corners
        if corners is None:
            return
        sides = result.ink_check.sides if result.ink_check else {}
        for side in SIDES:
            first, second = side.corners
            found = sides.get(side)
            good = found is None or self.detector.verifier.side_is_inked(found)
            image.plot(
                corners[[first, second], 0],
                corners[[first, second], 1],
                "-" if found is not None else ":",
                color="c" if good else "orange",
                lw=1.4,
            )
        shares = result.ink_check.corners if result.ink_check else {}
        self._corner_rings(image, corners, shares, 7)

    def _straightened(self, crop: Axes, result: FrameResult) -> None:
        """Draw the map inside the frame straightened, or why it is not."""
        display = self.settings.frame_display
        corners = result.corners
        balanced = result.work.balanced[::display, ::display]
        straight = (
            None if corners is None else rectify(balanced, corners / display)
        )
        if straight is None:
            note = f"no frame: {result.reason}"
            crop.text(0.5, 0.5, note, ha="center", transform=crop.transAxes)
        else:
            crop.imshow(straight)
        kept = result.kept.sum()
        crop.set_title(
            "inside the frame"
            + (f" (+{kept} px of colour kept outside)" if kept else "")
        )
        crop.axis("off")


class MosaicPlots:
    """Figures of the laid-out mosaic, the boundary and the finished map."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep the display scale."""
        self.display = config.plotting.mosaic_display

    def show(self, placed: Placed, laid: Laid) -> None:
        """Draw the colour and ink mosaics with the fragments' outlines."""
        display = self.display
        colour, ink = mosaic_images(placed, laid)
        left_edge = min(left for left, _ in placed.values())
        top_edge = min(top for _, top in placed.values())
        height, width = ink.shape
        figure, (left_axis, right_axis) = plt.subplots(1, 2, figsize=(26, 12))
        left_axis.set_facecolor("magenta")
        left_axis.imshow(
            colour[::display, ::display], extent=(0, width, height, 0)
        )
        right_axis.imshow(
            1 - ink[::display, ::display],
            cmap="gray",
            vmin=0,
            vmax=1,
            extent=(0, width, height, 0),
        )
        for axis in (left_axis, right_axis):
            for key, (left, top) in placed.items():
                fragment_width, fragment_height = laid[key].size
                box = np.array(
                    [
                        (left, top),
                        (left + fragment_width, top),
                        (left + fragment_width, top + fragment_height),
                        (left, top + fragment_height),
                        (left, top),
                    ]
                ) - (left_edge, top_edge)
                outline = (
                    "c" if laid[key].status == FrameStatus.OK else "orange"
                )
                axis.plot(box[:, 0], box[:, 1], "-", color=outline, lw=1)
                turned = f" ({90 * key[1]}°)" if key[1] else ""
                axis.text(
                    left - left_edge + 20,
                    top - top_edge + 60,
                    f"scan {key[0]}{turned}",
                    color=outline,
                    fontsize=11,
                    weight="bold",
                )
            axis.set_xlim(0, width)
            axis.set_ylim(height, 0)
            axis.axis("off")
        left_axis.set_title(
            "joined by ink (cyan: frame ok, orange: ambiguous)"
        )
        right_axis.set_title("the ink of the joined fragments")
        plt.show()
        plt.close(figure)

    def show_boundary(
        self, placed: Placed, laid: Laid, area: VillageArea
    ) -> None:
        """Draw the boundary (red), bridged gaps (yellow), the cut (cyan)."""
        colour, _ = mosaic_images(placed, laid)
        height, width = area.inside.shape
        step = self.display
        shown = colour[::step, ::step, :3].copy()
        shown[area.band[::step, ::step]] = (1, 0, 0)
        figure, axis = plt.subplots(figsize=(16, 16 * height / width))
        axis.imshow(shown, extent=(0, width, height, 0))
        inside = area.inside[::step, ::step]
        axis.contour(
            np.arange(inside.shape[1]) * step,
            np.arange(inside.shape[0]) * step,
            inside,
            levels=[0.5],
            colors="c",
            linewidths=1,
        )
        for (column_from, row_from), (column_to, row_to) in area.bridges:
            axis.plot(
                [column_from, column_to],
                [row_from, row_to],
                "-",
                color="yellow",
                lw=3,
            )
        drawn = len(area.bridges)
        if not area.closed:
            state = "not closed: cut on the red line and the map's edge"
        elif drawn:
            state = f"closed with {drawn} drawn lines (yellow)"
        else:
            state = "closed"
        axis.set_title(f"village boundary (red): {state}; cut (cyan)")
        axis.axis("off")
        plt.show()
        plt.close(figure)

    def show_map(self, placed: Placed, laid: Laid, mask: np.ndarray) -> None:
        """Draw the mosaic with everything but the map erased (magenta)."""
        colour, _ = mosaic_images(placed, laid)
        colour[..., 3] *= mask
        height, width = mask.shape
        figure, axis = plt.subplots(figsize=(16, 16 * height / width))
        axis.imshow(
            np.ones((1, 1, 3)) * (1, 0, 1), extent=(0, width, height, 0)
        )
        axis.imshow(
            colour[:: self.display, :: self.display],
            extent=(0, width, height, 0),
        )
        axis.set_title("the map alone (erased: magenta)")
        axis.axis("off")
        plt.show()
        plt.close(figure)


def draw_image(axis: Axes, image: np.ndarray, style: ImageStyle) -> None:
    """Draw an intermediate image in its style."""
    if style is ImageStyle.INK:
        axis.imshow(1 - image.astype(np.float32), cmap="gray", vmin=0, vmax=1)
    elif style is ImageStyle.NEGATIVE:
        axis.imshow(image.astype(np.float32), cmap="magma", vmin=0, vmax=1)
    elif style is ImageStyle.GREY:
        axis.imshow(image, cmap="gray", vmin=0, vmax=1)
    else:
        axis.imshow(image)


def window(
    image: np.ndarray, centre: np.ndarray, half: int
) -> tuple[np.ndarray, tuple[int, int]]:
    """Return a square cut of an image around a point and its origin."""
    column, row = (round(float(value)) for value in centre)
    left, top = max(0, column - half), max(0, row - half)
    return image[top : row + half, left : column + half], (left, top)


def first_hits(dark: np.ndarray, side: Side) -> np.ndarray:
    """Return points (x, y) of the first dark pixel of every row or column."""
    view = {
        Side.LEFT: dark,
        Side.RIGHT: dark[:, ::-1],
        Side.TOP: dark.T,
        Side.BOTTOM: dark.T[:, ::-1],
    }[side]
    lines = np.flatnonzero(view.any(axis=1))
    depth = view.argmax(axis=1)[lines]
    if side.is_far:
        depth = view.shape[1] - 1 - depth
    if not side.is_horizontal:
        return np.column_stack([depth, lines])
    return np.column_stack([lines, depth])


class SeamPlots:
    """The seams of the finished map: where they run, and close up."""

    def __init__(self, config: Config = DEFAULT) -> None:
        """Keep the size of the close-ups."""
        self.piece = config.plotting.seam_piece
        self.across = config.plotting.seam_across
        self.thumbnail = config.plotting.thumbnail

    @staticmethod
    def colour(place: SeamPlace) -> str:
        """Return a seam's colour: how much it is to be trusted."""
        if place.seam is None:
            return "grey"  # touching, no seam of its own
        if (
            place.check is not None
            and place.check.verdict is Verdict.DISAGREES
        ):
            return "red"
        return "orange" if place.weak else "lime"

    @staticmethod
    def describe(number: int, place: SeamPlace) -> str:
        """Return a seam's data in words."""

        def name(key: tuple[int, int]) -> str:
            turned = f" ({90 * key[1]}°)" if key[1] else ""
            return f"scan {key[0]}{turned}"

        where = "right of" if place.where is SeamDirection.RIGHT else "below"
        head = f"{number}. {name(place.second)} {where} {name(place.first)}"
        seam = place.seam
        if seam is None:
            return f"{head}: touching, joined through other seams (not scored)"
        parts = [
            f"placed by {label(seam.kind)}"
            + (" (declared)" if seam.declared else ""),
            f"score {seam.score:.2f}",
            f"{seam.crossings} lines crossing matched",
        ]
        if seam.chance >= 0:
            parts.append(f"{seam.chance:.1f} sd beyond chance")
        parts.append(f"moved {seam.shift * place.factor:.0f} px along")
        parts.append(
            f"{seam.residual * place.factor:.1f} px off after mending"
        )
        if place.check is not None:
            parts.append(f"layout: {place.check}")
        if place.weak:
            parts.append("WEAK: check by eye")
        return f"{head}: " + ", ".join(parts)

    def on_map(
        self, image: Image.Image, place: SeamPlace
    ) -> tuple[int, int] | None:
        """Return where along it a seam runs on the map (not transparent).

        The first and last pixel along the seam (rows of one running
        down, columns of one running across), or None outside the map.
        """
        (start_column, start_row), (stop_column, stop_row) = (
            place.start,
            place.stop,
        )
        if place.where is SeamDirection.RIGHT:
            column, first = round(start_column), round(start_row)
            line = (column, first, column + 1, round(stop_row))
        else:
            row, first = round(start_row), round(start_column)
            line = (first, row, round(stop_column), row + 1)
        alpha = np.asarray(image.crop(line).getchannel("A")).ravel()
        opaque = np.flatnonzero(alpha)
        if opaque.size == 0:
            return None
        return first + int(opaque[0]), first + int(opaque[-1]) + 1

    def show_overview(
        self, image: Image.Image, places: list[SeamPlace]
    ) -> None:
        """Draw the whole map with its seams, numbered and coloured."""
        width, height = image.size
        reduced = image.copy()
        reduced.thumbnail((self.thumbnail, self.thumbnail))
        figure, axis = plt.subplots(figsize=(14, 14 * height / width))
        axis.imshow(reduced, extent=(0, width, height, 0))
        for number, place in enumerate(places, start=1):
            span = self.on_map(image, place)
            if span is None:
                continue
            along = [float(value) for value in span]
            if place.where is SeamDirection.RIGHT:
                columns, rows = [place.start[0]] * 2, along
            else:
                columns, rows = along, [place.start[1]] * 2
            colour = self.colour(place)
            axis.plot(
                columns,
                rows,
                color=colour,
                lw=3,
                ls="-" if place.seam is not None else "--",
            )
            axis.text(
                sum(columns) / 2,
                sum(rows) / 2,
                str(number),
                color="black",
                fontsize=11,
                weight="bold",
                ha="center",
                va="center",
                bbox={"facecolor": colour, "edgecolor": "none", "pad": 2},
            )
        axis.set_axis_off()
        axis.set_title(
            "seams: green trusted, orange weak, red against the layout, "
            "grey touching without a seam of its own"
        )
        plt.show()
        plt.close(figure)

    def show(self, image: Image.Image, number: int, place: SeamPlace) -> None:
        """Draw one seam at full resolution, in pieces along it.

        Only where it runs on the map. A seam running down is cut into
        pieces of equal length, at most ``seam_piece``, set side by side;
        one running across into pieces set one below the other. Each
        piece is ``seam_across`` wide with the seam in its middle (marked
        by the triangles), one pixel of the map per pixel shown.
        """
        span = self.on_map(image, place)
        if span is None:
            return
        count = -(-(span[1] - span[0]) // self.piece)  # rounded up
        bounds = np.linspace(*span, count + 1).round().astype(int)
        down = place.where is SeamDirection.RIGHT
        canvas, step = self._pieces_canvas(image, place, bounds)
        # About 7 px per character of the title's font.
        title = textwrap.fill(self.describe(number, place), canvas.width // 7)
        margin = 22 * (title.count("\n") + 1) + 12
        dpi = 100
        figure = plt.figure(
            figsize=(canvas.width / dpi, (canvas.height + margin) / dpi),
            dpi=dpi,
        )
        axis = figure.add_axes(
            (0, 0, 1, canvas.height / (canvas.height + margin))
        )
        axis.imshow(canvas, interpolation="none")
        self._piece_marks(axis, place, bounds, step, down)
        axis.set_xlim(-0.5, canvas.width - 0.5)
        axis.set_ylim(canvas.height - 0.5, -0.5)
        axis.set_axis_off()
        figure.text(
            0.005,
            1 - 6 / (canvas.height + margin),
            title,
            va="top",
            fontsize=11,
        )
        plt.show()
        plt.close(figure)

    def _pieces_canvas(
        self, image: Image.Image, place: SeamPlace, bounds: np.ndarray
    ) -> tuple[Image.Image, int]:
        """Return the pieces of a seam set apart on one image, and the step.

        Transparent parts of the map are grey.
        """
        down = place.where is SeamDirection.RIGHT
        middle = round(place.start[0] if down else place.start[1])
        half = self.across // 2
        pieces = []
        for start, stop in itertools.pairwise(bounds):
            box = (
                (middle - half, start, middle + half, stop)
                if down
                else (start, middle - half, stop, middle + half)
            )
            piece = image.crop(box).convert("RGBA")
            background = Image.new("RGBA", piece.size, (225, 225, 225, 255))
            pieces.append(Image.alpha_composite(background, piece))
        gap = 24
        step = 2 * half + gap
        longest = max(piece.size[1 if down else 0] for piece in pieces)
        across = len(pieces) * step - gap
        size = (across, longest) if down else (longest, across)
        canvas = Image.new("RGBA", size, (255, 255, 255, 255))
        for index, piece in enumerate(pieces):
            canvas.paste(
                piece, (index * step, 0) if down else (0, index * step)
            )
        return canvas, step

    def _piece_marks(
        self,
        axis: Axes,
        place: SeamPlace,
        bounds: np.ndarray,
        step: int,
        down: bool,
    ) -> None:
        """Mark the seam on each piece by triangles; label its rows."""
        colour = self.colour(place)
        half = self.across // 2

        def mark(column: float, row: float, shape: str) -> None:
            axis.plot(column, row, shape, color=colour, ms=12, mec="black")

        for index, (start, stop) in enumerate(itertools.pairwise(bounds)):
            centre, length = index * step + half, stop - start
            if down:
                mark(centre, 0, "v")
                mark(centre, length - 1, "^")
                spot = (index * step + 4, 16)
            else:
                mark(0, centre, ">")
                mark(length - 1, centre, "<")
                spot = (4, index * step + 16)
            axis.text(
                *spot,
                f"{'rows' if down else 'columns'} {start}-{stop}",
                fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.7, "pad": 1},
            )
