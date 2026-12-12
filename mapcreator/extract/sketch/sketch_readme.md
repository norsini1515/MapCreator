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

A black-and-white sketch holds two regions, inside and outside its outlines
(land and water, plug and hole, even and odd). Everything is built from that
one land mask:

```
sketch --land_mask--> mask --class_rasters--> a class raster per schema
                            \--polygon_sets--> even/odd polygons --labeled_vectors--> per schema
```

1. `land_mask(image, cfg)`: preprocess the sketch into a boolean mask (True: land).
2. `class_rasters(mask, cfg)`: per schema (base, terrain, climate), land gets
   the run scheme's even class and water its odd class. A lookup on the mask,
   so the rasters match it pixel for pixel; no polygons involved.
3. `polygon_sets(mask, cfg)`: the mask as polygons through `vectorize/`,
   split by nesting depth (even: land with lakes as holes; odd: water, plus an
   extent polygon for the open water).
4. `labeled_vectors(even, odd, cfg)`: the polygons with each schema's classes
   attached.

Computing and writing are separate (`write_class_rasters`,
`write_polygon_sets`, `write_labeled_vectors`), and `extract_all(image, cfg,
vectors=False)` runs them: the mask and the rasters, plus the polygons with
`vectors=True` (`mapc extract-all --vectors`).

`extract_all` runs all four. Every output path comes from the stage's
deliverables in `config/stages/extract_sketch.yml`, carried as
`ExtractConfig.outputs` (a `SketchOutputs`); the code writes nowhere else.
With `outputs=None`, nothing is written. Each run overwrites the last; rename
a file to keep a version.

```
generated/extract-sketch/
  masks/     <sketch>_outline.png, <sketch>_land.png
  vectors/   even.geojson, odd.geojson
             labeled/<schema>.geojson
  rasters/   <schema>_class.tif
  steps/     <sketch>/00_source.png, 01_grayscale.png, ...   (--save-steps)
```

The commands write subsets: `extract-image` the masks; `extract-raster` the
masks and rasters; `extract-vector` the masks and even/odd vectors (labeled
ones too with `--build-labels`); `extract-all` the masks and rasters, and all
vectors with `--vectors`.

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
