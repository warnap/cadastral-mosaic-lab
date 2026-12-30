from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from cadastral_mosaic.config.loader import DEFAULTS, load_config
from cadastral_mosaic.config.models import Config
from cadastral_mosaic.config.settings import DEFAULT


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
        ("matching: []\n", "matching"),
        ("matching:\n", "matching"),
        ("runtime:\n  workers: '4'\n", "runtime.workers"),
        ("runtime:\n  workers: 2.5\n", "runtime.workers"),
        ("runtime:\n  workers: true\n", "runtime.workers"),
        ("runtime:\n  workers: 0\n", "runtime.workers"),
        ("lines:\n  max_tilt: '15'\n", "lines.max_tilt"),
        ("lines:\n  refine_bands: [0.1, x]\n", "lines.refine_bands"),
    ],
)
def test_a_wrong_file_is_refused_naming_the_problem(
    tmp_path: Path, text: str, names: str
) -> None:
    with pytest.raises(ValidationError, match=names):
        load_config(write(tmp_path, text))


def test_an_empty_file_keeps_the_defaults(tmp_path: Path) -> None:
    assert load_config(write(tmp_path, "")) == DEFAULT


@pytest.mark.parametrize("text", ["false\n", "0\n", "[]\n", "[1]\n"])
def test_a_file_that_is_not_sections_is_refused(
    tmp_path: Path, text: str
) -> None:
    with pytest.raises(ValidationError, match="valid dictionary"):
        load_config(write(tmp_path, text))


def test_sections_given_directly_are_checked_too() -> None:
    values = yaml.safe_load(DEFAULTS.read_text())
    with pytest.raises(ValidationError, match="extra"):
        Config.model_validate(values | {"extra": {}})
    with pytest.raises(ValidationError, match="runtime"):
        Config.model_validate(values | {"runtime": None})


def test_a_float_parameter_takes_a_whole_number() -> None:
    values = yaml.safe_load(DEFAULTS.read_text())
    values["lines"]["peak"] = 1
    assert Config.model_validate(values).lines.peak == 1
