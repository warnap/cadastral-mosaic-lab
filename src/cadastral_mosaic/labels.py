"""Text for enum members, only where values enter or leave the program.

Enums carry no text of their own. A member's label is its name in lower
case with spaces (``Corner.TOP_LEFT`` is "top left"); reports and JSON
write labels (``plain``), and layout files are parsed from them.
"""

from enum import Enum
from typing import Any

import numpy as np


def label[Member: Enum](member: Member) -> str:
    """Return a member's name as plain words."""
    return member.name.lower().replace("_", " ")


def parse[Member: Enum](kind: type[Member], text: str) -> Member:
    """Return the member of ``kind`` whose label is ``text``."""
    for member in kind:
        if label(member) == text:
            return member
    names = ", ".join(label(member) for member in kind)
    raise ValueError(f"{text!r} is not a {kind.__name__} ({names})")


def plain(value: Any) -> Any:
    """Return a value with arrays, numbers and enums made JSON-friendly."""
    if isinstance(value, Enum):
        return label(value)
    if isinstance(value, np.ndarray):
        return np.round(value, 2).tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(plain(key)): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [plain(item) for item in value]
    return value
