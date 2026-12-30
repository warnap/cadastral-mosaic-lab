# Architecture

The package `cadastral_mosaic` is a pipeline of stages. Each stage is a
class built from one `Config` (see `config.yaml`), so a run is fully
described by its parameters, and each returns plain data the next stage
takes.

```mermaid
flowchart LR
    scan[scan image] --> prep[ScanPreparer<br/>working copy, paper]
    prep --> lines[LineDetector<br/>segments, lines]
    scan --> ink[InkExtractor<br/>ink layer]
    lines --> frame[FrameDetector<br/>FrameResult]
    ink --> frame
    frame --> frag[MapFragment<br/>straightened, edges]
    frag --> match[EdgeMatcher<br/>Seam]
    match --> grid[ConnectionGrid<br/>cells, positions]
    grid --> content[MapContent<br/>map mask, boundary]
    content --> export[MapExporter<br/>PNG]
```

## Modules

| Module | Main types | Role |
| --- | --- | --- |
| `config` | `Config` and one frozen dataclass per section | Reads `config.yaml`, overrides from another file, rejects unknown keys. |
| `geometry` | `Line`, `Side`, `Corner` | Lines (meet, project, fit), sides and corners with their neighbours, outward normals, polygon masks. |
| `warping` | functions | Coons-patch straightening of bowed frames, sampling, bending near edges. |
| `colour` | `ColourClassifier` | White balance; map colour, washes, white paper, red lines. |
| `scan` | `ScanPreparer` → `WorkCopy` | Working copy, scanner background, paper colour and area, dark pixels. |
| `ink_extraction` | `InkExtractor` → `InkSteps` | The ink layer (black top-hat without hue); checks if a line is inked. |
| `line_detection` | `LineDetector`, `LineCandidate` | Hough segments, grouping per side, choice, refinement on the scan. |
| `frame_detection` | `FrameDetector` → `FrameResult`, `FrameSummary` | The frame: found, refined, moved out, bowed, verified; parallel runs. |
| `fragment` | `MapFragment`, `FragmentEdge` | A straightened sheet or strip; turned, scaled, trimmed at inner edges; edge profiles and crossings. |
| `matching` | `EdgeMatcher` → `Seam` | Windowed profile correlation, crossing matches, beyond-chance score. |
| `grid` | `ConnectionGrid` | Declared connections, beam search on the section grid, strips, attached flaps, seam mending, reports. |
| `content` | `MapContent` → `VillageArea` | The map's content on the mosaic; the village boundary closed. |
| `export` | `MapExporter` | The map re-straightened from the scans at full size, seams painted over, cut on the boundary. |
| `plotting` | `FramePlots`, `MosaicPlots` | All figures; no other module imports matplotlib. |
| `labels` | `label`, `parse` | Text for enum members, only where values enter or leave. |
| `layouts` | `Layout` | Layout files: section of each scan, flaps; cells for checking. |
| `pipeline` | `ArchivePipeline` → `ArchiveRun` | The stages in order for one archive. |
| `workdir` | paths, `unpack` | Local data folder (not in Git). |
| `benchmark` | `ArchiveScore`, CLI | Runs every archive with a layout file and scores it against the layout: frames, corner error, placement, neighbour pairs, wrong seams. |

## Declaring the grid by hand

`ConnectionGrid` searches the layout, but known connections can be
declared first; they are kept and only scored:

```python
grid = ConnectionGrid(fragments, config)
grid.connect(6, 8, SeamDirection.RIGHT)  # full sheets: 8 right of 6
grid.connect(8, 12, SeamDirection.BELOW, offset=1)  # half a section off
grid.attach(7, sheet=8, side=FlapSide.ABOVE)  # a flap the ink cannot place
grid.assemble().mend_seams()
```

## Named values

Everything that used to be a magic string is an `Enum` with `auto()`
values: members carry no text and never compare equal to it, so a
misspelt or stray string cannot slip through. Text exists only at the
boundary (`labels`): `parse` reads a member from its label where text
enters (layout files) and `label` writes one where values leave (reports,
benchmark JSON). A label is the member's name in plain words, e.g.
`Corner.TOP_LEFT` is "top left" and `FlapSide.LEFT_OF` is "left of".

| Enum | Module | Members | Properties |
| --- | --- | --- | --- |
| `Side` | `geometry` | top, right, bottom, left | `opposite`, `outward`, `corners`, `is_horizontal`, `is_far` |
| `Corner` | `geometry` | top left, top right, bottom right, bottom left | `sides` |
| `FrameStatus` | `frame_detection` | ok, ambiguous, no frame, error | |
| `SideSource` | `frame_detection` | line, edge, ink | |
| `SeamDirection` | `matching` | right, below | `sides`, `along` |
| `SeamKind` | `matching` | grid, strip, fit, layout | |
| `FlapSide` | `grid` | left of, right of, above, below | `sheet_side` |

## Conventions

- Points are (x, y) in pixels; images are indexed [row, column].
- Lengths in the configuration are shares of an image's shorter side
  (or of the straightened sheet width), so they hold at any resolution.
- Names are words: a test fails on any single-letter name.
- Checks: `ruff` (lint and format) and file hygiene run on every commit
  (`pre-commit`); `uv run mypy src` (strict) and `uv run pytest` before
  pushing.
