# TODOS

Open work, by process and subpackage. Each folder's `_readme.md` links to its
section here.

## Suggested order

Clean up the processing half before building color (Wonderdraft) extraction:

1. **Tests on synthetic masks** ([tests](#tests)): island, island with a
   lake, island in a lake in an island, two islands touching at a pixel.
2. **Invalid geometry** ([vectorize](#vectorize)): try polygonizing the
   raster (`rasterio.features.shapes`) against those tests.
3. **Dead and duplicate code** ([extract](#extract), [vectorize](#vectorize),
   [geo](#geo)), including private helpers made public.
4. **Tuning into config** ([extract](#extract)).
5. **Split the shared back half** ([extract](#extract)): source-specific
   front (image to masks), shared back (masks to labeled vectors to rasters).
6. **Color extraction** on top of that seam.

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
- `ClassConfig` in `models.py` prints its defines with `print()`; use the log
  or drop it.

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

- **Tuning into config.** `preprocess.process_image` holds about 20 tuning
  values as function defaults (manual threshold 112, dilate sizes, bridge
  radius, ...), and `trace_centerline_from_file` has different defaults for
  the same values. Move them to a `preprocess:` section in `tuning.yml`, read
  through `ExtractConfig`; this is also what the tuner will edit.
- **Split the shared back half.** Only image to land mask is sketch-specific.
  Move masks to polygons, labels and rasters into a shared module that color
  extraction can reuse.
- **One input type per function.** `extract_rasters` takes a Path, a
  GeoDataFrame or a dict and branches on type; `extract_vectors` takes a Path
  or an array. Split into one function per input.
- **Stale docs.** `workflow.py`'s module docstring describes an older design
  (ocean by flood fill, inland water split off); the code is parity-based.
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

## vectorize

- **Invalid geometry.** On Ettrial, 30 of 99 land shells (and 15 of 59
  water shells) were invalid and needed `buffer(0)`. Find out why (likely
  self-touching rings from the 1px outline or `CHAIN_APPROX_NONE` contours),
  fix it at the source, and log what the repair changed.
- `polygonize.py` imports `contours._cnt_coords`; make it public.

## geo

- Two affine builders: `transform.pixel_affine` and
  `rasters._transform_from_extent`. Keep one.
- `rasters._hex_to_rgb` is used by `edits/reclass.py`; make it public.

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

- Only preprocessing has a first test (`test_preprocess.py`). Start with small synthetic masks: an
  island, an island with a lake, an island in a lake in an island. They cover
  parity, holes and rasterization in seconds.

## ideas

Not tasks yet; worth keeping in mind.

- **A shared report class.** `InitReport` (what initialize did) works well. A
  generic `DataReport` base could give every stage the same shape: what went
  in, what was made, counts kept and dropped, problems, and `lines()` for the
  console and the log. `InitReport`, an `ExtractReport` and others would build
  on it.
