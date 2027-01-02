"""The pipeline's parameters as data: one validated model per section.

Each section belongs to one stage of the pipeline (``config.yaml`` has
the values and what each means); ``Config`` holds them all. The models
check themselves: every key is required, unknown keys are refused and
values must have their declared type (strict: no "4" for an int, no
``true`` for a number; a whole number is accepted for a float, a list
for a tuple of floats). Loading them from YAML is ``loader``'s job.
"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, PositiveInt, Strict


class Section(BaseModel):
    """A frozen, strictly checked group of parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


# A tuple of floats given as a YAML list: the list is accepted, each
# number is still checked strictly.
Floats = Annotated[tuple[Annotated[float, Strict()], ...], Strict(False)]


class RuntimeConfig(Section):
    """Parallel processing."""

    workers: PositiveInt


class ScanConfig(Section):
    """Working copy, scanner background, paper and "towards black"."""

    work_size: int
    black: int
    background_opening: int
    white_page_paper: float
    histogram_levels: int
    brighter: float
    nearly_black: int
    white_fill: int
    white_spread: int
    near_paper: int
    paper_shrink: int
    paper_close_gaps: int
    background_scale: int
    background_filter: int
    sharpen_radius: float
    sharpen_amount: float
    dark: float
    edge: float


class ColourConfig(Section):
    """White balance and colour classes of paper, map colour and washes."""

    paper_white: float
    spread: float
    white_level: float
    neutral_spread: float


class InkConfig(Section):
    """Ink extraction: thin dark strokes without a hue of their own."""

    max_hue_change: float
    stroke: float
    contrast: float
    present: float
    step: int


class LineConfig(Section):
    """Line segments, grouping into lines and refinement on the scan."""

    hough_threshold: int
    hough_angle_step: float
    segment: float
    segment_gap: float
    line_width: float
    refine_bands: Floats
    max_tilt: float
    same_direction: float
    min_cover: float
    weak_cover: float
    full_reach: float
    along_step: int
    peak: float
    trim: float
    min_peaks: int
    trials: int
    max_slope: float


class FrameConfig(Section):
    """Frame checks and map colour in and outside the frame."""

    min_area: float
    max_angle_off: float
    min_map_colour: float
    max_colour_outside: float
    min_colour_area: float
    colour_margin: float


class InkCheckConfig(Section):
    """Checking a frame against the ink; outer and missing sides."""

    band: float
    arm: float
    corner_band: float
    min_side_ink: float
    max_gap: float
    min_corner_ink: float
    outer_from: int
    outer_step: int
    outer_rounds: int
    outer_turn: float
    missing_reach: float


class BowConfig(Section):
    """Following the bowed sides of old paper."""

    sample_step: float
    sample_trim: float
    corner_move: float
    degree: int
    min_samples: float


class ScaleBarConfig(Section):
    """Measuring the period of the frame's scale bar ticks."""

    near: float
    far: float
    detrend: float
    shortest: float
    longest: float
    step: float
    harmonics: int
    strength: float
    agree: float
    section: list[int]


class FaintConfig(Section):
    """A frame of faint lines, found by its scale bar (no line found)."""

    contrast: float
    cap: float
    bands: int
    max_turn: float
    turn_step: float
    inset: float
    zone: float
    keep: int
    apart: float
    shortlist: int
    min_sides: int
    tolerance: float
    square: float


class FragmentConfig(Section):
    """Straightened fragments, their trimming and edge measurements."""

    sheet_width: int
    full_sheet: float
    section_aspect: float
    aspect_match: float
    partial: float
    strip_from: float
    strip_to: float
    smooth: float
    profile_ends: float
    cross_depth: float
    max_drift: float
    inner_cover: float
    inner_band: int
    inner_from: float
    inner_to: float
    blank_colour: float
    blank_ink: float
    scale_agree: float

    @property
    def sheet_height(self) -> int:
        """Return the px height of a whole straightened section."""
        return round(self.sheet_width / self.section_aspect)


class MatchingConfig(Section):
    """Comparing two fragment edges: profiles and crossings."""

    max_shift: float
    min_signal: float
    window: float
    min_windows: int
    full_windows: int
    drift_match: float
    cross_match: int
    min_crossings: int
    cross_reach: float
    cross_bonus: float
    cross_cap: int
    min_score: float


class GridConfig(Section):
    """Searching the layout of full sheets on the grid of sections."""

    baseline: float
    turn_cost: float
    beam: int
    starts: int
    half_chance: float
    tie: float
    ambiguous: float


class StripsConfig(Section):
    """Adding strips and attached flaps to the laid-out sheets."""

    min_overlap: float
    min_score: float
    fit_size: float
    flush_share: float
    min_fit_crossings: int
    max_overlap_area: float
    margin: float


class MendingConfig(Section):
    """Mending seams: lining their content up by bending the fragments."""

    reach: float
    trim: float
    tilt: float
    fade: float


class EdgeReportConfig(Section):
    """When an edge's best partner is convincing in the edge report."""

    sheet_chance: float
    sheet_crossings: int


class ContentConfig(Section):
    """The map's content on the mosaic, not blank paper or notes."""

    stroke: int
    density: float
    around: float
    wash: float
    open: float
    close: float
    neck: float
    min_area: float
    min_share: float
    margin: float
    seam_gap: int


class BoundaryConfig(Section):
    """The village boundary: a red line, closed where it is broken."""

    red: float
    length: float
    fill: float
    join: float
    gap: float
    width: float
    agree: float


class ExportConfig(Section):
    """The exported map."""

    seam_band: float
    contact: float
    sharpen_radius: float
    sharpen_amount: float
    png_compression: int


class PaperConfig(Section):
    """Levelling the paper for the export, and measuring it on seams."""

    near: PositiveInt
    smooth: float
    reduce: PositiveInt
    min_cover: float
    max_gain: float
    seam_near: int
    seam_far: PositiveInt
    seam_window: PositiveInt
    seam_samples: PositiveInt


class GeoreferenceConfig(Section):
    """Orthophotos to place the finished map on the ground."""

    wms: str
    layer: str
    epsg: PositiveInt
    preview: PositiveInt
    timeout: PositiveInt


class PlottingConfig(Section):
    """Figures drawn for inspection."""

    thumbnail: int
    frame_display: int
    mosaic_display: int
    bar: float
    close_up: float
    surrounding: float
    profile_reach: float
    profile_from: float
    profile_band: float
    seam_piece: PositiveInt
    seam_across: PositiveInt


class Config(Section):
    """All parameters of the pipeline, one section per stage."""

    runtime: RuntimeConfig
    scan: ScanConfig
    colour: ColourConfig
    ink: InkConfig
    lines: LineConfig
    frame: FrameConfig
    ink_check: InkCheckConfig
    bow: BowConfig
    scale_bar: ScaleBarConfig
    faint: FaintConfig
    fragment: FragmentConfig
    matching: MatchingConfig
    grid: GridConfig
    strips: StripsConfig
    mending: MendingConfig
    edge_report: EdgeReportConfig
    content: ContentConfig
    boundary: BoundaryConfig
    export: ExportConfig
    paper: PaperConfig
    georeference: GeoreferenceConfig
    plotting: PlottingConfig
