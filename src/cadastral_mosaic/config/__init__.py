"""Pipeline parameters, read from YAML into frozen dataclasses.

The defaults live in ``config.yaml`` next to this module. ``Config.load``
reads them and, given a path, overrides any subset with the values of
another YAML file. Unknown or missing sections and keys, sections that
are not mappings and values of the wrong type are all ``ConfigError``s,
so a typo cannot silently fall back to a default or fail later on.
"""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Self, get_args, get_origin, get_type_hints

import yaml

DEFAULTS = Path(__file__).with_name("config.yaml")


class ConfigError(ValueError):
    """A configuration that does not match the parameters."""


@dataclass(frozen=True)
class RuntimeConfig:
    """Parallel processing."""

    workers: int


@dataclass(frozen=True)
class ScanConfig:
    """Working copy, scanner background, paper and "towards black"."""

    work_size: int
    black: int
    background_opening: int
    white_page_paper: float
    histogram_levels: int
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


@dataclass(frozen=True)
class ColourConfig:
    """White balance and colour classes of paper, map colour and washes."""

    paper_white: float
    spread: float
    white_level: float
    neutral_spread: float


@dataclass(frozen=True)
class InkConfig:
    """Ink extraction: thin dark strokes without a hue of their own."""

    max_hue_change: float
    stroke: float
    contrast: float
    present: float
    step: int


@dataclass(frozen=True)
class LineConfig:
    """Line segments, grouping into lines and refinement on the scan."""

    hough_threshold: int
    hough_angle_step: float
    segment: float
    segment_gap: float
    line_width: float
    refine_bands: tuple[float, ...]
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


@dataclass(frozen=True)
class FrameConfig:
    """Frame checks and map colour in and outside the frame."""

    min_area: float
    max_angle_off: float
    min_map_colour: float
    max_colour_outside: float
    min_colour_area: float
    colour_margin: float


@dataclass(frozen=True)
class InkCheckConfig:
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
    missing_reach: float


@dataclass(frozen=True)
class BowConfig:
    """Following the bowed sides of old paper."""

    sample_step: float
    sample_trim: float
    corner_move: float
    degree: int
    min_samples: float


@dataclass(frozen=True)
class ScaleBarConfig:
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


@dataclass(frozen=True)
class FragmentConfig:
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


@dataclass(frozen=True)
class MatchingConfig:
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


@dataclass(frozen=True)
class GridConfig:
    """Searching the layout of full sheets on the grid of sections."""

    baseline: float
    turn_cost: float
    beam: int
    starts: int
    half_chance: float
    tie: float
    ambiguous: float


@dataclass(frozen=True)
class StripsConfig:
    """Adding strips and attached flaps to the laid-out sheets."""

    min_overlap: float
    min_score: float
    fit_size: float
    flush_share: float
    min_fit_crossings: int
    max_overlap_area: float


@dataclass(frozen=True)
class MendingConfig:
    """Mending seams: lining their content up by bending the fragments."""

    reach: float
    trim: float
    tilt: float
    fade: float


@dataclass(frozen=True)
class EdgeReportConfig:
    """When an edge's best partner is convincing in the edge report."""

    sheet_chance: float
    sheet_crossings: int


@dataclass(frozen=True)
class ContentConfig:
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


@dataclass(frozen=True)
class BoundaryConfig:
    """The village boundary: a red line, closed where it is broken."""

    red: float
    length: float
    fill: float
    join: float
    gap: float
    edge: float
    around: float
    width: float
    agree: float


@dataclass(frozen=True)
class ExportConfig:
    """The exported map."""

    seam_band: float
    sharpen_radius: float
    sharpen_amount: float


@dataclass(frozen=True)
class PlottingConfig:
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


@dataclass(frozen=True)
class Config:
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
    fragment: FragmentConfig
    matching: MatchingConfig
    grid: GridConfig
    strips: StripsConfig
    mending: MendingConfig
    edge_report: EdgeReportConfig
    content: ContentConfig
    boundary: BoundaryConfig
    export: ExportConfig
    plotting: PlottingConfig

    @classmethod
    def load(cls, path: str | Path | None = None) -> Self:
        """Return the defaults, overridden by the YAML file at ``path``."""
        values = _read(DEFAULTS)
        if path is not None:
            for section, overrides in _read(Path(path)).items():
                if section not in values:
                    raise ConfigError(f"unknown config section: {section}")
                unknown = set(_mapping(section, overrides)) - set(
                    values[section]
                )
                if unknown:
                    raise ConfigError(
                        f"unknown keys in {section}: {sorted(unknown)}"
                    )
                values[section] = values[section] | overrides
        return cls.from_dict(values)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> Self:
        """Build the config from sections of plain values, checked."""
        types = get_type_hints(cls)
        unknown = set(values) - set(types)
        if unknown:
            raise ConfigError(f"unknown config sections: {sorted(unknown)}")
        sections = {}
        for section in fields(cls):
            section_type = types[section.name]
            given = _mapping(section.name, values.get(section.name))
            hints = get_type_hints(section_type)
            missing, extra = set(hints) - set(given), set(given) - set(hints)
            if missing or extra:
                raise ConfigError(
                    f"config section {section.name}: missing "
                    f"{sorted(missing)}, unknown {sorted(extra)}"
                )
            sections[section.name] = section_type(
                **{
                    key: _checked(f"{section.name}.{key}", value, hints[key])
                    for key, value in given.items()
                }
            )
        return cls(**sections)


def _mapping(section: str, given: Any) -> dict[str, Any]:
    """Return a section's parameters; a section must be a mapping."""
    if not isinstance(given, dict):
        raise ConfigError(
            f"config section {section} must be a mapping of parameters,"
            f" not {type(given).__name__}"
        )
    return given


def _is_number(value: Any) -> bool:
    """Whether a value is an int or float (bool is not a number here)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _checked(name: str, value: Any, kind: Any) -> Any:
    """Return a parameter's value if it has the declared type.

    An int parameter takes an int; a float takes an int or a float (kept
    as given); a tuple of floats takes a list of them.
    """
    if kind is int:
        valid = isinstance(value, int) and not isinstance(value, bool)
    elif kind is float:
        valid = _is_number(value)
    elif get_origin(kind) is tuple and get_args(kind)[0] is float:
        valid = isinstance(value, (list, tuple)) and all(
            _is_number(item) for item in value
        )
        value = tuple(value) if valid else value
    else:
        raise ConfigError(f"{name}: unsupported parameter type {kind}")
    if not valid:
        raise ConfigError(
            f"{name}: expected {getattr(kind, '__name__', kind)},"
            f" got {value!r}"
        )
    return value


def _read(path: Path) -> dict[str, Any]:
    """Return the sections of a YAML file."""
    with path.open() as file:
        loaded = yaml.safe_load(file) or {}
    if not isinstance(loaded, dict):
        raise ConfigError(f"{path}: expected sections of parameters")
    return loaded


DEFAULT = Config.load()
