"""The algorithms never depend on the figures.

Imports are absolute (ruff refuses relative ones), so names suffice.
"""

import ast
from collections.abc import Iterator
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "cadastral_mosaic"
FIGURES = ("matplotlib", "mpl_toolkits", "cadastral_mosaic.plotting")
# The figures themselves, and the worker processes that draw them.
ALLOWED = {"plotting.py", "frame/batch.py"}


def imported(path: Path) -> Iterator[str]:
    """Yield every module a file imports, also inside functions."""
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module
            yield from (f"{node.module}.{alias.name}" for alias in node.names)


def test_only_the_figures_import_plotting_libraries() -> None:
    offending = []
    for path in sorted(PACKAGE.rglob("*.py")):
        module = path.relative_to(PACKAGE).as_posix()
        if module in ALLOWED:
            continue
        for name in imported(path):
            if name.startswith(FIGURES):
                offending.append(f"{module}: {name}")
    assert not offending
