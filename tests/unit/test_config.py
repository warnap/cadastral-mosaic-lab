from pathlib import Path

import pytest
import yaml

from cadastral_mosaic.config import (
    DEFAULT,
    DEFAULTS,
    ConfigError,
    config_from_dict,
    load_config,
)


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "override.yaml"
    path.write_text(text)
    return path


def test_the_defaults_load_every_section() -> None:
    assert DEFAULT.fragment.sheet_width == 1500
    assert DEFAULT.fragment.sheet_height == 1200
    assert DEFAULT.lines.refine_bands == (0.0025, 0.0015, 0.001)


def test_a_file_overrides_only_what_it_names(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, "matching:\n  min_crossings: 6\n"))
    assert config.matching.min_crossings == 6
    assert config.matching.cross_match == DEFAULT.matching.cross_match


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("matching:\n  min_crosings: 6\n", "min_crosings"),
        ("matchin:\n  min_crossings: 6\n", "matchin"),
        ("matching: []\n", "mapping"),
        ("matching:\n", "mapping"),
        ("runtime:\n  workers: '4'\n", "runtime.workers"),
        ("runtime:\n  workers: 2.5\n", "runtime.workers"),
        ("runtime:\n  workers: true\n", "runtime.workers"),
        ("lines:\n  max_tilt: '15'\n", "lines.max_tilt"),
        ("lines:\n  refine_bands: [0.1, x]\n", "lines.refine_bands"),
    ],
)
def test_a_wrong_file_is_refused_naming_the_problem(
    tmp_path: Path, text: str, names: str
) -> None:
    with pytest.raises(ConfigError, match=names):
        load_config(write(tmp_path, text))


def test_sections_given_directly_are_checked_too() -> None:
    values = yaml.safe_load(DEFAULTS.read_text())
    with pytest.raises(ConfigError, match="extra"):
        config_from_dict(values | {"extra": {}})
    with pytest.raises(ConfigError, match="runtime"):
        config_from_dict(values | {"runtime": None})


def test_a_float_parameter_takes_a_whole_number() -> None:
    values = yaml.safe_load(DEFAULTS.read_text())
    values["lines"]["peak"] = 1
    assert config_from_dict(values).lines.peak == 1
