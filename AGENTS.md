# Agent rules

## Principles

- KISS: choose the simplest solution that works; no clever tricks.
- Before writing a function, check the project, standard library and
  existing dependencies. Reuse a suitable implementation if available.
- YAGNI: build only what the task needs now; no speculative options,
  layers, parameters or abstractions.

## Code

- Names are words: no single-letter names (a test enforces it).
- Fixed sets of values are `Enum`s with `auto()` values: never bare
  strings, `StrEnum` or text values. Text exists only at the boundary:
  parse it where it enters (files) and write labels where it leaves
  (reports, JSON).
- Helpers that serve a class are its methods; one module per stage.
- Functions stay short: about 40 lines; ruff caps them at 25 statements,
  10 branches, 15 locals, 8 parameters (5 positional; more go by
  keyword or in a dataclass). Fix the code, never silence the rule.
- `__init__.py` holds only a docstring: import names from the module
  that defines them. Data models live apart from the code that reads or
  uses them.
- Parameters live in the YAML configuration, not in module constants.
- Check with `ruff`, `mypy` (strict) and `pytest` before committing.

## Data

- No data in Git: scans, layout files and outputs stay in the ignored
  working directory; only small sample crops for the examples.
- Never download scans from the archive portal automatically.

## Changes

- A refactor must leave results identical: compare a benchmark run with
  a saved one (frames, seams, placements) and the exported map.
- Measure behaviour changes with the benchmark before and after.

## Git

- Commit as the configured user; no `Co-authored-by` or "Generated with"
  lines.
- Move or rename tracked files with `git mv`.
