"""Load the pipeline's parameters from YAML.

The defaults live in ``config.yaml`` next to this module. ``load_config``
reads them and, given a path, overrides any subset with the sections of
another YAML file; the models (``models``) then check every value.
A file that is not a mapping of sections, unknown or missing sections
and keys, sections that are not mappings and values of the wrong type
raise pydantic's ``ValidationError`` (a ``ValueError``) naming the
section and key, so a typo cannot silently fall back to a default or
fail later on.
"""

from pathlib import Path
from typing import Any

import yaml
from pydantic import TypeAdapter

from cadastral_mosaic.config.models import Config

DEFAULTS = Path(__file__).with_name("config.yaml")
SECTIONS = TypeAdapter(dict[str, Any])


def load_config(path: str | Path | None = None) -> Config:
    """Return the defaults, overridden by the YAML file at ``path``.

    A section given as a mapping is merged into the defaults; anything
    else replaces the section, for the models to refuse.
    """
    values = _read(DEFAULTS)
    if path is not None:
        for section, given in _read(Path(path)).items():
            current = values.get(section)
            if isinstance(current, dict) and isinstance(given, dict):
                given = current | given
            values[section] = given
    return Config.model_validate(values)


def _read(path: Path) -> dict[str, Any]:
    """Return the sections of a YAML file; an empty file has none."""
    with path.open() as file:
        loaded = yaml.safe_load(file)
    if loaded is None:
        return {}
    return SECTIONS.validate_python(loaded, strict=True)
