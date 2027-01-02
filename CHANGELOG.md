# Changelog

## [Unreleased]

### Changed

- The package is split into one module per stage (`scan`,
  `ink_extraction`, `line_detection`, `frame_detection`, `fragment`,
  `matching`, `grid`, `content`, `export`, `plotting`), each a class built
  from one configuration; results are dataclasses instead of dicts.
  Output on a full archive is identical to the previous code.
- All parameters moved from module constants to `config.yaml`; another
  YAML file can override any of them.
- Map fragments are `MapFragment` objects with their four `FragmentEdge`s;
  the layout is a `ConnectionGrid`.
- Smaller responsibilities: frame detection delegates to `InkVerifier`,
  `SideFollower` and `ScaleBar`; the connection grid to `LayoutSearch`,
  `StripPlacer`, `FlapPlacer` and `SeamMender`. Each reads its own
  configuration section (`ink_check`, `bow`, `scale_bar`, `grid`,
  `strips`, `mending`).
- Layout files moved out of the package into the local `workdir/layouts/`.
- Frame detection on files in worker processes moved to `frame.batch`,
  so `frame.detection` no longer knows the figures; a test checks that
  no algorithm imports `plotting` or matplotlib. Workers load matplotlib
  only when they draw figures; relative imports are refused (ruff).
- The configuration models are pydantic models (frozen, strict types,
  unknown keys refused), so they validate themselves; the loader only
  reads and merges YAML, and errors are pydantic's `ValidationError` (a
  `ValueError`; the custom `ConfigError` and `config_from_dict` are gone).
  A whole number given for a float parameter now becomes a float
  (15 -> 15.0).
- The configuration is split into its data models (`config.models`), its
  loading (`config.loader`: `load_config`) and the settings themselves
  (`config.settings`: `DEFAULT`); `__init__.py` files hold only a
  docstring and names are imported from the module that defines them.
- Packages along stable domain boundaries: `config` (with its YAML),
  `ink`, `frame` (detection, lines, ink checks, bowed sides, scale bar)
  and `layout` (layout files, grid, search, strips, mending); tests
  follow the same packages.
- Sides, corners, frame statuses, side sources, seam directions, seam
  kinds and flap sides are enums with `auto()` values instead of bare
  strings, and seam checks against the layout are `SeamCheck`s with a
  `Verdict`. Text exists only at the boundary: labels in reports and
  JSON (now "top" instead of "t", "side top inked" in frame reasons) and
  parsed from layout files, which are unchanged.
- `pipeline.ArchivePipeline` runs the stages for one archive; the archive
  notebook and the benchmark use it.
- Long functions split into short ones; ruff now caps their size and
  complexity (statements, branches, locals, parameters). Results are
  identical: benchmark, exported map, figures and samples.
- Standard operations left to the libraries: filters over all colour
  channels at once (`axes`), the cut on the boundary grown by a masked
  dilation, block means (`downscale_local_mean`), small strokes
  dropped by `remove_small_objects` and the boundary's red pieces
  measured by `regionprops`; results unchanged.
- One bilinear sampler, `warping.map_channels`, serves straightening,
  bending and georeferencing; results unchanged.
- Prefix sums by `np.cumulative_sum`, pieces' mean positions by
  `ndimage.mean`, sheet pairs by `itertools.combinations`; both tick
  period votes share `largest_agreeing`; fewer copies of sampled
  images. Results unchanged.
- The georeferenced preview is warped by `ndimage.affine_transform`
  without a grid of coordinates: about a quarter faster and lighter;
  a value differs by at most 1 in a few pixels.
- The scale bar's autocorrelation by `signal.correlate` (FFT): the
  benchmark runs about a fifth faster; tick strengths move by under
  1e-14 and every frame, period, seam and placement is unchanged.
- Sheets are straightened in parallel processes (`runtime.workers`), as
  frames are detected, and the exported PNG is compressed fast
  (`export.png_compression`): on Bartne straightening takes 22 s instead
  of 48 s and the export 110 s instead of 145 s, with identical results.
- The archive notebook gave way to notebook 04, the finished map: it
  runs the pipeline on an archive, saves the map and shows every seam.
- `validate_mosaics` became `benchmark`: it scores every archive against
  its layout file (neighbour pairs joined, wrong seams, sheets placed)
  and writes every frame and seam to JSON for comparing runs.

### Added

- The benchmark measures gaps: neighbour sheets (both placed) laid
  further apart, or over each other, than `export.contact` where their
  sections meet. Seams are checked on cells only, so a seam could agree
  and leave a gap (Pstrążne I, 300 px, before the strip threshold fix).
  No gaps on the seven archives now.
- Notebook 07: the village sketch from an archive's cover as a mask,
  scaled by its grid of sections and laid on the mosaic (an experiment,
  set aside).
- Connections between full sheets can be declared by hand
  (`ConnectionGrid.connect`); strips and flaps can be attached
  (`ConnectionGrid.attach`).
- Example notebooks on small samples: ink extraction, line detection,
  fragment matching; and on a local archive: the finished map
  (`ArchivePipeline.export`) with every seam at full resolution and its
  data (`ArchivePipeline.seam_places`, `SeamPlots`).
- Paper levelling (`paper`, notebook 05), an experiment: each scan's
  paper colour is modelled on its paper alone and divided out before
  sharpening; the export saves several levellings from one pass, pixel
  for pixel alike, and the paper's step across every seam is measured.
  On Bartne it evens some seams and harms others, so the finished map
  keeps the scans' own colours.
- Georeferencing (`georeference`, notebook 05): the finished map fitted
  to pairs of points on GUGiK's orthophoto (EPSG:2180), checked by
  residuals and an overlay, saved as a world file.
- A guide to downloading scans by hand from the archive portal.
- An edge report (`diagnose`, `benchmark --edges`): every edge of every
  fragment against every other before joining, by the grid's own rules
  (full sheets near no shift, strips slid along); each side's best
  partner, where the grid puts each scan and the scans that fit
  nowhere.
- `pre-commit` with ruff (lint and format) and hygiene checks.
- CI on GitHub Actions: the pre-commit hooks, mypy (the code and the
  tests) and pytest on every push to `main` and every pull request.
- A test rejecting single-letter names.
- Corner error: detected frames against the reference frames of the
  layout files.
- Fragments keep their scale bar period; strips and flaps scanned at
  another resolution are scaled to the scale most fragments share, and
  whole sections off it are reported (a suspect frame). On the seven
  archives two strips are rescaled (Dragaszów 4 x1.065, Pstrążne 3
  x1.129): their seams now meet at a shift of 0 and -1 px instead of -6
  and -133 px; pairs, placements and verdicts are unchanged.
- Seams are also scored by which map colour runs on across them (a
  chromaticity profile per edge). On the seven archives no pair or seam
  verdict changes, correct seams score higher, and one tied layout
  (Przegonina) is now decided.

### Fixed

- A frame holds a map when its map colour or washes (grey woods, waste
  land, no ink) are enough (`FrameDetector._holds_map`, as a fragment's
  `map_area`): Przegonina 12, all woods, is a map now. It is not placed
  (one crossing on its edges), and the layout search marks Przegonina
  ambiguous over where it might go; the other sheets lie as before.
- A fragment is a strip when its size is off a full sheet's by more than
  a tenth (`fragment.partial`, was a fifth): strips 20 ticks across are
  off by exactly a fifth and, a pixel wider at a slightly other scale,
  passed for full sheets laid on the grid's cells, 300 px from their
  neighbour (Pstrążne I since the paper colour change; the benchmark
  checks cells, not the gap). Full sheets are off by 0.02 at most.
- A frame a whole section's ticks one way but whole ticks more the other
  (a title sheet's signature rule taken for its bottom) moves that side
  in to the inked line those ticks inside (`InkVerifier.inner_line`;
  `scale_bar.section`, moved from `faint`). Dragaszów I now holds its
  section (25 x 20 ticks, was 25 x 21); its seam with II agrees more
  surely.
- A strip is fitted flush with a sheet only on seven matched crossings
  (`strips.min_fit_crossings`, was five): Małastów I no longer sits half
  a section off on five (every right fit has seven or more); it stays
  unplaced. Seams agreeing 49/49, sheets placed 49/53.
- A full sheet whose map lies off its frame's section gets a second
  chance after the grid: slid along the sides of the others like a
  strip (`StripPlacer.reconsider`, sharing `best_slide` with the
  strips), it moves where its crossings run on beyond chance by
  `strips.min_score` and beat its grid seams' by `strips.margin`.
  Małastów IV (a title sheet with the top of the next section) moves up
  598 px: neighbour pairs 43/54 (42), seams agreeing 49/50 (48/50); no
  other sheet moves.
- A frame of faint dotted lines, where no line is found, is looked for
  by the local contrast summed along the sheet (slightly turned lines
  too) and taken when the ticks of three sides or more agree and it
  holds a whole section, each side within half a tick of it and every
  corner square within `faint.square` (`faint`, module `frame.faint`;
  the contrast is summed once per direction). Małastów I now
  has its frame (4 px from the one measured by eye) and all 23 reference
  frames are detected; covers still have none. Małastów I is placed,
  but on a weak fit half a section off (its map is off its frame, as on
  sheet IV): 50/53 sheets placed, seams agreeing 48/50.
- Frame detection takes the paper colour from the brighter share of
  the pixels that can be paper, as the paper levelling did
  (`scan.brighter`, moved from `paper`): woods covering most of a sheet
  no longer pass for its paper (Dragaszów IV now has a frame and is
  placed). A side moves out to an outer line when the inked neighbouring
  sides reach it; a missing one (a strip's torn edge) no longer refuses
  the move. Benchmark: 49/53 sheets placed (48 before), 35 frames ok
  (30), worst corner error 548 px (587); neighbour pairs stay 42/54.
- The village boundary closes on five of the seven archives instead of
  one (Bartne; now also Pętna, Przegonina, Pstrążne, Wapienne), so
  their maps are cut on the red line instead of the map's edge: no more
  holes inside the village, title blocks and strips of paper beyond the
  line. It leaked where the red line stopped just short of the mosaic's
  edge (the rim is now `boundary.join` wide), where it broke inside the
  map (every end of its pieces is bridged now; `boundary.edge` and
  `boundary.around` are gone) and where two pieces stood a little apart
  at a seam (ends of different pieces pair however close; only the
  spurs of one piece do not). Małastów (a misplaced sheet) and
  Dragaszów (half its sheets) still do not close.
- Unpacking an archive uses a fresh temporary folder, so archives such
  as `abc.1` and `abc.2` no longer share one and a folder named
  `abc.partial` is no longer deleted.
- The export takes more than 255 fragments.
- An archive with no map frame is refused by name (`ValueError`) and
  skipped by the benchmark, instead of a NumPy error stopping the run.
- A configuration file that is not a mapping of sections, or zero
  workers, is refused when loading.
- Benchmark runs started in the same minute no longer share a folder.
- Seams of the exported map no longer show a dark band with a bright
  halo: the frame line left along a fragment's edges is replaced by the
  paper next to it before sharpening, and only gaps are painted over.
- A scan that cannot be read (e.g. a broken JPEG) returns its error
  instead of stopping the detection of every other scan.
- A frame side no longer moves out to the ragged ends of parcel lines
  drawn a little beyond it: an outer line must stay parallel to the side
  when fitted (`ink_check.outer_turn`). Bartne scan 18 was cut 21 px
  outside its left side.

### Removed

- The legacy experiments, the dependencies only they used (affine,
  pandas, pyproj, rasterio, shapely) and the duplicate `requirements/`
  files.

## [0.1.0]

Initial research code for detecting cadastral sheet frames and assembling
scans into village mosaics.
