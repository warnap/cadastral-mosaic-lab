# Cadastral Mosaic Lab

[![CI](https://github.com/warnap/cadastral-mosaic-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/warnap/cadastral-mosaic-lab/actions/workflows/ci.yml)

Computer vision for 19th-century cadastral maps: find the map frame on
every scanned sheet, extract the ink, and join the sheets of a village
into one seamless map by matching the lines that run across their edges.

The scans are of the Austrian (Franciscan) cadastre of Galicia, c. 1850:
hand-drawn, hand-coloured sheets of one survey section each, plus flaps
and strips for parcels that ran over the edge. Paper is yellowed, bowed
and torn, sheets are scanned at different sizes and sometimes upside
down, and the archive gives no positions. Only the drawing itself says
how the sheets fit together.

## Approach

| Stage | What it does | Example |
| --- | --- | --- |
| Ink extraction | A black top-hat on the white-balanced scan keeps thin dark strokes and drops washes, stains and coloured lines. | [01_ink_extraction](examples/01_ink_extraction.ipynb) |
| Line and frame detection | Hough segments are grouped into lines per side, the frame lines are refitted on the full-resolution scan (RANSAC-like), followed along the paper's bow and verified against the ink. | [02_line_detection](examples/02_line_detection.ipynb) |
| Fragment matching | Straightened sheets are compared edge to edge: windowed correlation of ink profiles, and lines crossing both edges matched in position and direction, scored against chance. A short fragment slides along an edge to where it belongs. | [03_fragment_matching](examples/03_fragment_matching.ipynb) |
| Connection grid | A beam search lays the sheets out on the grid of survey sections; strips are added where their crossings match well beyond chance; connections can also be declared by hand. Seams are mended by bending the sheets near their edges. | [04_finished_map](examples/04_finished_map.ipynb) |
| The finished map | The map is separated from blank paper and notes, the village boundary (a red line) is closed and the map cut on it, then exported at the scans' resolution; shown as a whole, then every place where two sheets were joined at full resolution, with each seam's data (what placed it, score, matched crossings, residual after mending, the layout's verdict). | [04_finished_map](examples/04_finished_map.ipynb) |
| Paper levelling | An experiment: each scan's paper colour is modelled on its paper alone (inside the frame; no ink, map colour, washes or stains) and divided out before sharpening; variants come from one export, pixel for pixel alike, and the paper's step across every seam is measured (ΔL*, ΔE). On Bartne it evens some seams and harms others. | [05_paper_levelling](examples/05_paper_levelling.ipynb) |
| Georeference | The finished map placed on the ground: an affine transform fitted to pairs of points read on the map and on GUGiK's orthophoto (Geoportal WMS, EPSG:2180), checked by residuals and an overlay, saved as a world file for QGIS. | [06_georeference](examples/06_georeference.ipynb) |
| Village sketch | An experiment, set aside: the cover's sketch of the village is white-balanced, its ink taken out and its yellow wash found inside the neighbours' pink boundaries; the grid of sections sets its scale and the best overlap with the map places it on the mosaic, to check the village area found on the sheets. The sketch is found on the cover automatically; each grid cell and each whole sheet are described by their map in 4 × 4 blocks, and the sketch alone puts 20 of 23 whole sheets in their cell (Bartne, Małastów, Przegonina). It also points at a missing sheet and a kept title cartouche, but its boundary is drawn too simply to decide details along the red line. | [07_village_sketch](examples/07_village_sketch.ipynb) |

Notebooks 01–03 run on small samples in `examples/data`; notebook 04 runs
the whole pipeline on an archive of scans kept locally (see below), saves
the finished map and shows its seams, notebook 05 tries levelling the
paper, notebook 06 places the map on the ground and notebook 07 records
an idea set aside: the cover's sketch of the village laid on the map.
[docs/architecture.md](docs/architecture.md) describes the modules and
how data flows between them.

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pre-commit install   # ruff, formatting and hygiene checks on commit
uv run pytest
```

## Configuration

Every parameter lives in
[`src/cadastral_mosaic/config.yaml`](src/cadastral_mosaic/config.yaml),
one section per stage, each value commented. Override any subset with
your own YAML file:

```python
from cadastral_mosaic.config.loader import load_config
from cadastral_mosaic.pipeline import ArchivePipeline

config = load_config("my_parameters.yaml")  # unknown keys are errors
run = ArchivePipeline(config).run("Bartne")
```

## Data

Scans are not part of the repository. Download them by hand from the
State Archives' portal as described in
[docs/downloading_scans.md](docs/downloading_scans.md) (no automated
downloading). Put ZIP archives of scans in
`workdir/` (e.g. `workdir/Bartne.zip`) and, optionally, layout files with
the survey section of each scan in `workdir/layouts/`; see
[workdir/README.md](workdir/README.md). Archives are unpacked into
`workdir/scans/`, results go to `workdir/outputs/`.

To benchmark the pipeline on every archive that has a layout file
(frame statuses, corner error against the reference frames, sheets
placed, neighbour pairs joined, wrong seams, residuals):

```bash
uv run python -m cadastral_mosaic.benchmark [layout names]
```

Results, with every frame and seam, go to `workdir/outputs/benchmark/`
so that runs with different parameters can be compared; `--edges` adds
the edge report to each archive.

To see, for one archive, how every edge matches every other before
joining, where each scan lies and which scans fit nowhere:

```bash
uv run python -m cadastral_mosaic.diagnose Bartne
```

The sample images in `examples/data` are small crops of scans from the
State Archive in Przemyśl; see
[examples/data/README.md](examples/data/README.md).

## License

[Apache 2.0](LICENSE)
