from pathlib import Path

import pytest

from cadastral_mosaic.config import DEFAULT, Config


def test_the_defaults_load_every_section() -> None:
    assert DEFAULT.fragment.sheet_width == 1500
    assert DEFAULT.fragment.sheet_height == 1200
    assert DEFAULT.lines.refine_bands == (0.0025, 0.0015, 0.001)


def test_a_file_overrides_only_what_it_names(tmp_path: Path) -> None:
    override = tmp_path / "override.yaml"
    override.write_text("matching:\n  min_crossings: 6\n")
    config = Config.load(override)
    assert config.matching.min_crossings == 6
    assert config.matching.cross_match == DEFAULT.matching.cross_match


def test_an_unknown_key_is_an_error(tmp_path: Path) -> None:
    override = tmp_path / "typo.yaml"
    override.write_text("matching:\n  min_crosings: 6\n")
    with pytest.raises(KeyError, match="min_crosings"):
        Config.load(override)
