# TODOS

Open work, by process and subpackage. Each folder's `_readme.md` links to its
section here.

## Suggested order

Clean up the processing half before building color (Wonderdraft) extraction:

1. **Class config cleanup** ([config](#config)): simplify the registry and
   run scheme; terrain-specific logic rebuilt later or moved.
2. **Invalid geometry** ([vectorize](#vectorize)): vectors only now; try
   polygonizing the raster (`rasterio.features.shapes`) against the tests.
3. **Tuning into config** ([extract](#extract)).

## cli

- Expected failures (a missing setting, an unknown world, a missing input)
  print Typer's full traceback panel. Catch the package's own errors in the
  entry point and print just the message (keep the traceback with `-v`).

## log

- Buffer records logged before `configure()` (config resolution, choosing
  the world) and replay them into the console and the run log once logging
  is up. Until then those messages are dropped; `PipelineConfig.build` logs
  the files read and the resolved config at DEBUG afterwards.
- Add DEBUG detail to the modules that still have little: `edits/`,
  `environ/files_config.py` (each fetchable's candidates and the winner's
  rank), `world/` decisions during a normal run.

## config

- More definitions in `config/world_template/definitions/`: palettes, terrain
  types, climate types.
- **Class config cleanup.** `models.py` carries the registry, run scheme,
  resolver and their builders with overlapping helpers. Simplify: one place
  to look up a class (by schema and name or id), the run scheme as "region ->
  class" per schema. Role and terrain-specific helpers (`get_roles`, `role`,
  `strength`, `smooth_px`) are rebuilt with terrain, or defined there.
- **`sketch.ADD_PARITY`.** With rasters made from the mask, it only switches
  the vectors' `parity` column between even/odd and "none". Probably remove.
- The run scheme's `none` entries are ignored by the builder (only `even` and
  `odd` are read); drop them from the template or give them a meaning.

## world

- `initialize` doesn't add new directory entries to an existing world:
  `dirs.<section>` is a list, and lists are not merged. Merge `dirs` lists by
  entry `name` (append missing entries, keep the world's), the same way the
  config parser merges them.
- Report dropped defaults apart from keys a world added: `initialize` could
  keep a record of which keys came from the defaults, so a key the repo later
  removes is called out as removable while the world's own keys stay quiet.
- A key copied in at the very top of a world file gets no blank line after it.

## extract

- **Tuning into config.** The tracing values now sit in one place,
  `preprocess.TRACE_SETTINGS` (manual threshold 112, dilate sizes, bridge
  radius, ...), but `trace_centerline_from_file` still has different defaults
  for the same values. Move them to the `sketch:` section of `tuning.yml`
  (or a `trace:` subsection), read through `ExtractConfig`; this is also what
  the tuner will edit.
- **A clean outline as the input.** Hard-edged line art (pure black lines on
  white) passes the black-and-white check and is read as a land mask, so the
  paper comes out as land. Add `sketch.SOURCE: auto | drawing | outline | land_mask`
  (and a flag): `outline` reads the input with `read_outline` and skips
  tracing; `auto` could tell an outline from a filled mask by how much of
  the image is line (an outline is a few percent).
- **Deliverables bookkeeping.** Outputs are named by the stage's
  deliverables, but the workflow doesn't call `produced()` on them, so
  `p.transfers.deliverables.resolved_items()` stays empty. A run report
  (see ideas) could list what was produced from there.
- `preprocess.remove_small_objects_bool` counts neighbours differently by
  backend: scikit-image (when installed) uses 4-connectivity, the OpenCV
  fallback 8, so a diagonal stroke can be one speck or two. Pick one (8 suits
  1px pen strokes) and pass it to both. scikit-image isn't a declared
  dependency either; declare it or drop it here.
- Extraction should also write empty edit layers on the world grid, ready to
  draw into.
- **color:** build color extraction (see `extract/color/color_readme.md`).
  Painted maps give one color per class, not alternating rings, so the
  even/odd parity model won't carry over as is.

- **Land mask edge cases.** A coastline that runs off the image edge makes
  that land touch the border, so it reads as open water. Rivers drawn as
  double lines are water only where their lines close; how open river ends
  meet the coast is untested on real sketches.

## vectorize

- **Invalid geometry** (vector outputs only; rasters come from the mask). On
  Ettrial, 44 of 155 contour rings self-intersect on their own: land
  touching itself through a 1px neck or corner, traced through the pinch
  point. `buffer(0)` repairs them silently and can change the shape. Try
  polygonizing the mask with `rasterio.features.shapes` (valid polygons with
  holes, no contour tree), checked against `tests/test_extract.py`.

## edits

- Rebuild `paint` and `recolor` on edit layers: they change the raster in
  place today, the opposite of the edit-layer model.
- Tri-state area edits and QGIS line edits (`edit_cliff`, `edit_river`), tied
  to the world grid (see `edits/edits_readme.md`).

## terrain

- Build the steps in `terrain/terrain_readme.md`; each step saves its layer so
  it can take an edit layer.

## apps

- **tuner:** build the tuning app (see `apps/tuner/tuner_readme.md`).

## tests

- Covered: preprocessing on a synthetic drawing (`test_preprocess.py`);
  rasters and polygon sets on synthetic masks (`test_extract.py`); the
  output layout end to end (`test_world.py`). Not yet: preprocessing on a
  real scanned sketch (blur, contrast, closing, spur pruning paths).

## ideas

Not tasks yet; worth keeping in mind.

- **A shared report class.** `InitReport` (what initialize did) works well. A
  generic `DataReport` base could give every stage the same shape: what went
  in, what was made, counts kept and dropped, problems, and `lines()` for the
  console and the log. `InitReport`, an `ExtractReport` and others would build
  on it.
