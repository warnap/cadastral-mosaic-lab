"""Load the pipeline's parameters from YAML and check them.

The defaults live in ``config.yaml`` next to this module. ``load_config``
reads them and, given a path, overrides any subset with the values of
another YAML file; the models (``models``) check every value. Unknown or
missing sections and keys, sections that are not mappings and values of
the wrong type are all ``ConfigError``s, naming the section and key, so
a typo cannot silently fall back to a default or fail later on.
"""

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from cadastral_mosaic.config.models import Config

DEFAULTS = Path(__file__).with_name("config.yaml")


class ConfigError(ValueError):
    """A configuration that does not match the parameters."""


def load_config(path: str | Path | None = None) -> Config:
    """Return the defaults, overridden by the YAML file at ``path``."""
    values = _read(DEFAULTS)
    if path is not None:
        for section, overrides in _read(Path(path)).items():
            given = _mapping(section, overrides)
            values[section] = values.get(section, {}) | given
    return config_from_dict(values)


def config_from_dict(values: dict[str, Any]) -> Config:
    """Build the config from sections of plain values, checked."""
    try:
        return Config.model_validate(values)
    except ValidationError as error:
        raise ConfigError(str(error)) from error


def _mapping(section: str, given: Any) -> dict[str, Any]:
    """Return a section's overrides; a section must be a mapping."""
    if not isinstance(given, dict):
        raise ConfigError(
            f"config section {section} must be a mapping of parameters,"
            f" not {type(given).__name__}"
        )
    return given


def _read(path: Path) -> dict[str, Any]:
    """Return the sections of a YAML file."""
    with path.open() as file:
        loaded = yaml.safe_load(file) or {}
    if not isinstance(loaded, dict):
        raise ConfigError(f"{path}: expected sections of parameters")
    return loaded
