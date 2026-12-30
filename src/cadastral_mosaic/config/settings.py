"""Read the pipeline's parameters from YAML and check them.

The defaults live in ``config.yaml`` next to this module. ``load_config``
reads them and, given a path, overrides any subset with the values of
another YAML file. Unknown or missing sections and keys, sections that
are not mappings and values of the wrong type are all ``ConfigError``s,
so a typo cannot silently fall back to a default or fail later on.
"""

from dataclasses import fields
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import yaml

from cadastral_mosaic.config.models import Config

DEFAULTS = Path(__file__).with_name("config.yaml")


class ConfigError(ValueError):
    """A configuration that does not match the parameters."""


def load_config(path: str | Path | None = None) -> Config:
    """Return the defaults, overridden by the YAML file at ``path``."""
    values = _read(DEFAULTS)
    if path is not None:
        for section, overrides in _read(Path(path)).items():
            if section not in values:
                raise ConfigError(f"unknown config section: {section}")
            unknown = set(_mapping(section, overrides)) - set(values[section])
            if unknown:
                raise ConfigError(
                    f"unknown keys in {section}: {sorted(unknown)}"
                )
            values[section] = values[section] | overrides
    return config_from_dict(values)


def config_from_dict(values: dict[str, Any]) -> Config:
    """Build the config from sections of plain values, checked."""
    types = get_type_hints(Config)
    unknown = set(values) - set(types)
    if unknown:
        raise ConfigError(f"unknown config sections: {sorted(unknown)}")
    sections = {}
    for section in fields(Config):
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
    return Config(**sections)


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


DEFAULT = load_config()
