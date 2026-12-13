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
close-up, `steps/<sketch>/leak_1_x.._y...png`). Close it and run again, one of
three ways:

- **Edit the outline** (quickest): `mapc edit-outline` traces the sketch and copies that
  outline to `edits/outlines/<sketch>_outline.png`. Close the gap there with
  a pencil (GIMP or any editor, same size; white lines on black or black on
  white both work). Every later run fills that outline instead of tracing the
  sketch, and says so in the log. `--trace` ignores it for one run;
  `sketch.USE_EDITED_OUTLINE: false` turns it off. If the sketch changes after
  your edit, runs warn; `mapc edit-outline --overwrite` starts a fresh edit
  from the new tracing.
- **Ink the sketch** and scan it again.
- **Raise the bridging radius** (closes small gaps everywhere, and can make
  new ones). Set `sketch.LAND_POINT: [1100, 900]` in the
world's `tuning.yml` to check on every run. `steps/<sketch>/10b_regions_by_depth.png`
shows how the regions were read (lighter is deeper).

**A ravine whose mouth is pinched shut reads as a lake.** Where a ravine or
fjord meets the sea, its two sides often run into the coast at one point, so
the drawing has no opening and the ravine comes out as an enclosed lake. Set
`sketch.JOIN_CHANNELS: true` in the world's `tuning.yml` to join these to the
open water: any water region inside land no wider than `CHANNEL_MAX_WIDTH`
(px), at least `CHANNEL_MIN_LENGTH_RATIO` times as long as it is wide, whose end reaches the open water along at most `CHANNEL_MAX_GAP` px of
line is joined, and a channel is cut through that line. Each join is logged
with its position (`Joined a channel (16px wide) to the open water at
x=1243, y=375 ...`); check those spots. A narrow lake near the coast can be
joined by mistake: lower the limits or raise the length ratio, or leave the setting off and open the
mouths in the drawing. Regions under 4px wide are slivers between doubled pen
lines and are never joined.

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
`write_polygon_sets`, `write_labeled_vectors`). Every output path comes from the stage's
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

Each command runs the chain as far as it needs and writes only its own
products (one `workflow.extract_*` function each):

| Command | Writes |
|---|---|
| `extract-outline` | the outline |
| `extract-image` | the outline and land mask (nothing geographic) |
| `extract-vector` | the land mask, even/odd and labeled vectors |
| `extract-raster` | the land mask and class rasters |
| `extract-all` | the outline, land mask and class rasters; the vectors too with `--vectors` or `sketch.WRITE_VECTORS: true` |
| `edit-outline` | a fresh tracing, copied to `edits/outlines/` for you to fix |

The land mask comes with every command that fills land: it's the image to
check a run by. "The outline" is the sketch traced, or your edited outline
passed through unchanged: an edited outline is just another input, so
outlining it gives it back.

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
  (`00_source.png`, `01_grayscale.png`, ...). Each run clears the last run's
  step images from that folder first, so what's there is always one run.
  The tuner app will replace this.
- `python -m mapcreator.extract.sketch.preprocess <image>` prints an image's
  most common colors, a quick probe for writing color rules.
- This flow predates the rebuild; the newer stages (color extraction, edits,
  terrain) won't route through it.

Open work: [TODOS.md, extract](../../../TODOS.md#extract).
