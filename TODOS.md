# TODOS

Open work, by process and subpackage. Each folder's `_readme.md` links to its
section here.

## config

- More definitions in `config/global/`: palettes, terrain types, climate types.
- `ClassConfig` in `models.py` prints its defines with `print()`; use the log
  or drop it.

## world

- Report dropped defaults apart from keys a world added: `initialize` could
  keep a record of which keys came from the defaults, so a key the repo later
  removes is called out as removable while the world's own keys stay quiet.
- A key copied in at the very top of a world file gets no blank line after it.

## extract

- Extraction should also write empty edit layers on the world grid, ready to
  draw into.
- **sketch:** the workflow names its own output files; they should become
  deliverables in `stages/extract_sketch.yml`.
- **sketch:** `preprocess.show_step` opens OpenCV windows when verbose, so a
  verbose run stalls without a display. It saves step images only when given
  an `out_dir`, which no caller passes yet. Save instead of show by default.
- **color:** build color extraction (see `extract/color/color_readme.md`).

## vectorize

- `polygonize.py` imports `contours._cnt_coords`; make it public.

## geo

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

- No tests yet for the pipeline stages (sketch, vectorize, rasters).
