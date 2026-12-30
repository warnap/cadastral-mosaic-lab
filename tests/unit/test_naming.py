"""The code names things in words: no single-letter names."""

import ast
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKED = [ROOT / "src", ROOT / "tests"]


def bound_names(tree: ast.AST) -> Iterator[tuple[int, str]]:
    """Yield (line, name) of every name the code binds."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            yield node.lineno, node.id
        elif isinstance(node, ast.arg):
            yield node.lineno, node.arg
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            yield node.lineno, node.name
        elif isinstance(node, ast.alias) and node.asname:
            yield node.lineno, node.asname


def test_no_single_letter_names() -> None:
    found = [
        f"{path.relative_to(ROOT)}:{line}: {name}"
        for folder in CHECKED
        for path in sorted(folder.rglob("*.py"))
        for line, name in bound_names(ast.parse(path.read_text()))
        if len(name) == 1 and name != "_"
    ]
    assert not found, "single-letter names:\n" + "\n".join(found)
