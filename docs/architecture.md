# Architecture

The package `cadastral_mosaic` is a pipeline of stages. Each stage is a
class built from one `Config` (see `config.yaml`, one section per
class), so a run is fully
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
| `config.models` | `Config`, one pydantic model per section | The parameters as data, one section per stage; frozen, strictly typed, unknown keys refused. |
| `config.loader` | `load_config` | Loads `config/config.yaml` and merges overrides from another file; the models refuse unknown keys, non-mapping sections and wrong types (pydantic's `ValidationError`). |
| `config.settings` | `DEFAULT` | The default parameters, loaded once. |
| `geometry` | `Line`, `Side`, `Corner` | Lines (meet, project, fit), sides and corners with their neighbours, outward normals, polygon masks. |
| `warping` | functions | Coons-patch straightening of bowed frames, sampling, bending near edges. |
| `colour` | `ColourClassifier` | White balance; map colour, washes, white paper, red lines. |
| `labels` | `label`, `parse`, `plain` | Text for enum members, only where values enter or leave; values made JSON-friendly. |
| `scan` | `ScanPreparer` → `WorkCopy` | Working copy, scanner background, paper colour and area, dark pixels. |
| `ink.extraction` | `InkExtractor` → `InkSteps` | The ink layer (black top-hat without hue); checks if a line is inked. |
| `frame.detection` | `FrameDetector` → `FrameResult`, `FrameSummary` | Coordinates the frame stages: found on the working copy, refined on the scan. |
| `frame.batch` | `detect_files` | Frame detection on scan files in parallel worker processes, which also draw the figures. |
| `frame.lines` | `LineDetector`, `LineCandidate` | Hough segments, grouping per side, choice, refinement on the scan. |
| `frame.ink_check` | `InkVerifier` → `InkCheck` | Sides and corners checked in the ink; outer lines taken, missing sides found. |
| `frame.bowed_sides` | `SideFollower` | Each side followed along the paper's bow; corners where the curves meet. |
| `frame.scale_bar` | `ScaleBar` → `TickPeriod` | The period of the frame's scale bar ticks per side and per scan. |
| `fragment` | `MapFragment`, `FragmentEdge`, `ScaleMatcher` | A straightened sheet or strip; turned, scaled, trimmed at inner edges; edge profiles and crossings; strips brought to the scale most fragments share, by the scale bar. |
| `matching` | `EdgeMatcher` → `Seam` | Windowed profile correlation (ink, map area, colour), crossing matches, beyond-chance score. |
| `layout.files` | `Layout` | Layout files: section of each scan, flaps; cells and neighbour pairs for checking. |
| `layout.grid` | `ConnectionGrid` | Declared connections and the stages below in order; placement report, check against a layout. |
| `layout.search` | `LayoutSearch` → `SearchResult` | Full sheets laid out on the section grid by a beam search. |
| `layout.strips` | `StripPlacer`, `FlapPlacer` | Strips added where their crossings run on or flush with an edge; declared flaps. |
| `layout.mending` | `SeamMender` | Seams mended by bending the fragments near them. |
| `content` | `MapContent` → `VillageArea` | The map's content on the mosaic; the village boundary closed. |
| `export` | `MapExporter` | The map re-straightened from the scans at full size, the frame line along edges replaced by paper, gaps painted over, cut on the boundary; one image per levelling of the paper. |
| `paper` | `PaperLeveller` → `PaperModel`, `SeamColourMeter`, `Levelling` | Each scan's paper colour modelled on its paper alone and divided out for the export; the paper's step across seams measured. |
| `georeference` | `Georeferencer` → `WorldTransform` | The finished map on the ground: an affine fit to pairs of points, residuals, a world file; orthophotos from a WMS and the map warped onto them. |
| `plotting` | `FramePlots`, `MosaicPlots`, `SeamPlots` | All figures. Only `plotting` imports matplotlib and only `frame.batch` imports `plotting` (a test checks it), so no algorithm depends on the figures. |
| `pipeline` | `ArchivePipeline` → `ArchiveRun`, `SeamPlace` | The stages in order for one archive; the finished map exported as a PNG and where its seams run on it. |
| `benchmark` | `ArchiveScore`, CLI | Runs every archive with a layout file and scores it against the layout; `--edges` adds the edge report. |
| `edge_report` | `EdgeReporter` → `EdgeReport` | Every edge against every other before joining (by the grid's rules), where each scan lies, the scans that fit nowhere. |
| `diagnose` | CLI | The edge report of one archive, printed and written to JSON. |
| `workdir` | paths, `unpack` | Local data folder (not in Git). |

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
| `FrameStatus` | `frame.detection` | ok, ambiguous, no frame, error | |
| `SideSource` | `frame.detection` | line, edge, ink | |
| `SeamDirection` | `matching` | right, below | `sides`, `along` |
| `SeamKind` | `matching` | grid, strip, fit, layout | |
| `FlapSide` | `layout.strips` | left of, right of, above, below | `sheet_side` |
| `Levelling` | `paper` | none, global, local | |

## Conventions

- Points are (x, y) in pixels; images are indexed [row, column].
- Lengths in the configuration are shares of an image's shorter side
  (or of the straightened sheet width), so they hold at any resolution.
- Names are words: a test fails on any single-letter name.
- Checks: `ruff` (lint and format) and file hygiene run on every commit
  (`pre-commit`); `uv run mypy src tests` (strict) and `uv run pytest`
  before pushing. GitHub Actions runs all three on every push to `main`
  and every pull request.
