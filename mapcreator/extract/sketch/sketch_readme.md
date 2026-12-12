# extract/sketch

Hand-drawn input: an outline drawing becomes a land mask, then polygons and
class rasters.

## What's here

| File             | Purpose |
|------------------|---------|
| `preprocess.py`  | image cleanup and centerline tracing: threshold, close gaps, skeletonize to a 1px outline, bridge endpoints, flood-fill land from the borders. Entry: `process_image(src_path, out_path, ...)` |
| `image_utils.py` | small image helpers: flood fill, invert, binary checks, bool/uint8 conversion, `write_image`, `detect_dimensions` |
| `workflow.py`    | the end-to-end sketch flow behind the `extract-*` commands |

## The workflow

`workflow.py` runs, in order:

1. `extract_image`: preprocess the drawing into a binary land mask.
2. `extract_vectors`: mask to polygons through `vectorize/`, split by contour
   depth parity (even = land, odd = water inside land), plus an extent polygon
   for the ocean.
3. `label_and_merge_by_section`: attach class metadata per schema (base,
   terrain, climate) using the class registry and run scheme.
4. `extract_rasters`: one colormapped class raster per schema, through `geo/`.

`extract_all` runs all four and writes GeoJSONs and rasters to `out_dir`
(the world's `generated/` folder when run from the CLI). Without an
`out_dir`, nothing is written.

## Tuning

Preprocessing is driven by parameters (threshold mode and offset, blur, close
kernel, minimum stroke size, endpoint bridging radius). The module docstring in
`preprocess.py` lists each one and what it does.

## What to know before jumping in

- Parity naming (odd/even) leaks into configs and the run scheme. It is the
  sketch flow's way of telling land from water by nesting depth.
- `-v` gives DEBUG logging: each preprocessing step's settings and a
  one-line summary, polygon counts kept and dropped, the class mappings.
  Nothing opens a window. To see what the tuning produced, pass
  `--save-steps` (one run) or set `sketch.SAVE_STEPS: true` in the world's
  `tuning.yml` (every run): each preprocessing
  step is written as a PNG to `generated/extract-sketch/steps/<image>/`
  (`00_source.png`, `01_grayscale.png`, ...). The tuner app will replace this.
- `python -m mapcreator.extract.sketch.preprocess <image>` prints an image's
  most common colors, a quick probe for writing color rules.
- This flow predates the rebuild; the newer stages (color extraction, edits,
  terrain) won't route through it.

Open work: [TODOS.md, extract](../../../TODOS.md#extract).
