# extract/sketch

Hand-drawn input: an outline drawing becomes a land mask, then polygons and
class rasters.

## What's here

| File             | Purpose |
|------------------|---------|
| `preprocess.py`  | image cleanup and centerline tracing: threshold, close gaps, skeletonize to a 1px outline, bridge endpoints, then land by region parity. Entry: `process_image(src_path, out_path, ...)` |
| `regions.py`     | land and water from the lines (region parity), and `find_leaks`: where a gap lets the open water in |
| `image_utils.py` | small image helpers: binary checks, bool/uint8 conversion, `write_image`, `detect_dimensions` |
| `workflow.py`    | the end-to-end sketch flow behind the `extract-*` commands |

## From lines to land

The lines cut the paper into regions. The regions touching the image border
are open water; each line crossed from there flips water and land:

```
depth 0  open water      depth 2  lake
depth 1  land            depth 3  islet in a lake
```

So lakes stay water, islets in lakes are land, and a closed double-lined
river is a water channel. Line pixels go to the nearest region.

**One gap in a coastline floods the land.** The open water gets in, the
whole continent reads as water, and only closed rings (islands, lakes) read
as land. Signs: the log warns that very little of the image is land.
To find the gap, give a pixel you know is land:

```
mapc extract-image --land-point 1100,900 --save-steps
```

If it comes out as water, the log names each gap's position (and saves a
close-up, `steps/<sketch>/leak_1_x.._y...png`). Ink it closed, or raise the
bridging radius, and run again. Set `sketch.LAND_POINT: [1100, 900]` in the
world's `tuning.yml` to check on every run. `steps/<sketch>/10b_regions_by_depth.png`
shows how the regions were read (lighter is deeper).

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
