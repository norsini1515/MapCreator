# extract/sketch

Hand-drawn input: an outline drawing becomes a land mask, then polygons and
class rasters.

## What's here

| File             | Purpose |
|------------------|---------|
| `preprocess.py`  | image cleanup and centerline tracing: threshold, close gaps, skeletonize to a 1px outline, bridge endpoints, then land by region parity. Entries: `outline_image` (trace, or read your outline), `process_image` (outline, then fill) |
| `regions.py`     | land and water from the lines (region parity), and `find_leaks`: where a gap lets the open water in |
| `image_utils.py` | small image helpers: binary checks, bool/uint8 conversion, `write_image`, `detect_dimensions` |
| `workflow.py`    | the end-to-end sketch flow behind the `extract-*` commands |

## Using it

Everything runs on the current world (`mapc use <world>`, `MAPC_WORLD`, or
`-w <world>` per run) and reads that world's settings: `config/settings/`
`world.yml` (where the sketch is, the grid) and `tuning.yml` (`sketch:`
section). A setting the template has and your world lacks is copied in, with
a warning, on the next run.

### Inputs

Put the image in `sources/sketches/` with a name matching
`sources.SKETCH_GLOB` (template: `sketch_*.png`; newest match wins). What
happens next depends on what the image is:

| Input | Read as | Outline | Fill, gap report, channels |
|---|---|---|---|
| A drawing (scan or photo, with greys) | lines to trace | traced | yes |
| An outline (line art), with `--outline` or `sketch.INPUT_IS_OUTLINE: true` | its lines (tracing skipped) | the input, passed through | yes |
| Either of those plus your edited outline in `edits/outlines/<sketch>_outline.png` | your outline (tracing skipped) | yours, passed through | yes |
| A filled black-and-white land mask (white land, black water) | the land mask itself | none | no: used as is |

**Line art has to be marked.** An outline with hard edges (pure black lines
on white, no greys) looks black and white, so without `--outline` it's read
as a land mask and the paper comes out as land. Either line color works with
the flag (black on white or white on black). An edited outline still wins
over the input's lines: it's your hand fix, and the log says which was used.

### Commands

Each command runs sketch, outline, land mask, then rasters or vectors, only
as far as it needs, and writes only its own products to
`generated/extract-sketch/`:

| Command | Writes |
|---|---|
| `extract-outline` | the outline |
| `extract-image` | the outline and land mask (nothing geographic) |
| `extract-vector` | the land mask, even/odd and labeled vectors |
| `extract-raster` | the land mask and class rasters |
| `extract-all` | everything: the outline, land mask, class rasters and vectors |
| `edit-outline` | a fresh tracing (or, with `--outline`, the input's lines), copied to `edits/outlines/` for you to fix |

The land mask comes with every command that fills land: it's the image to
check a run by. "The outline" is the sketch traced (the skeleton, gaps
bridged), or an outline you gave it (your edit, or line art with
`--outline`) passed through unchanged: outlining an outline gives it back.

### Flags

| Flag | On | Setting | Does |
|---|---|---|---|
| `-w`, `--world` | all | `MAPC_WORLD`, `mapc use` | which world |
| `--save-steps` | all extract commands, `edit-outline` | `sketch.SAVE_STEPS` | write each step's image to `steps/<sketch>/` (cleared each run) |
| `--land-point x,y` | all but `extract-outline` | `sketch.LAND_POINT` | a pixel that should be land; if it isn't, the gaps are reported |
| `--trace` | all extract commands | `sketch.USE_EDITED_OUTLINE: false` | trace the sketch even if you have an edited outline |
| `--outline` | all extract commands, `edit-outline` | `sketch.INPUT_IS_OUTLINE` | the input is line art: read its lines instead of tracing |
| `--overwrite` | `edit-outline` | | replace your edited outline with a fresh tracing |
| `--dry-run` | `extract-all` | | resolve and log the run, write nothing |
| `-v`, `--verbose` | all | `run.VERBOSE` | DEBUG logging |
| `-i`, `--inputs` | all | | a different stage file (default `stages/extract_sketch.yml`) |

A flag applies to one run. It turns a setting on (`--land-point` replaces the
point); it never turns off one set in the world's settings, except `--trace`.

### Settings (`tuning.yml`, `sketch:`)

| Setting | Default | Does |
|---|---|---|
| `SAVE_STEPS` | false | step images on every run |
| `INPUT_IS_OUTLINE` | false | the input is line art (an outline) |
| `LAND_POINT` | null | `[x, y]` checked on every run |
| `JOIN_CHANNELS` | false | join pinched-shut ravines to the sea |
| `CHANNEL_MAX_WIDTH` | 30 | px; wider water is a lake |
| `CHANNEL_MAX_GAP` | 40 | px of line between a channel's end and the sea |
| `CHANNEL_MIN_LENGTH_RATIO` | 4 | length/width; rounder water is a lake |
| `USE_EDITED_OUTLINE` | true | use `edits/outlines/` when it exists |
| `COMPUTE_EXTENT_POLYGONS` | true | add the open-water polygon to the vectors |
| `ADD_PARITY` | true | tag polygons even/odd |

`vectorize:` (`MIN_AREA`, `MIN_POINTS`) drops tiny polygons. The grid
(`world.yml` `grid:`) sets the map's extent and CRS for rasters and vectors.
Tracing settings (threshold, blur, bridging) live in code for now
(`preprocess.TRACE_SETTINGS`); see [Tuning](#tuning).

### To do X

| To | Run |
|---|---|
| Look at a new sketch | `mapc extract-image --save-steps`, then open `masks/<sketch>_land.png` |
| Find why the land came out tiny | `mapc extract-image --land-point x,y` (a pixel inside your land) |
| Close a gap by hand | `mapc edit-outline`, fix `edits/outlines/<sketch>_outline.png` in GIMP, then any extract command |
| Compare your edit with the raw tracing | add `--trace` (your edit is untouched) |
| Start the edit over after redrawing | `mapc edit-outline --overwrite` |
| Open ravines that read as lakes | `JOIN_CHANNELS: true`, then check the logged joins |
| Get the class rasters | `mapc extract-raster` |
| Get the GeoJSON | `mapc extract-vector` |
| Use line art you drew digitally | add `--outline` (or `INPUT_IS_OUTLINE: true`) |
| Get everything | `mapc extract-all` |
| See what a run would use | `mapc extract-all --dry-run` |
| Work on another world | add `-w <world>`, or `mapc use <world>` |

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
  new ones).

Set `sketch.LAND_POINT: [1100, 900]` in the world's `tuning.yml` to check on
every run. `steps/<sketch>/10b_regions_by_depth.png` shows how the regions
were read (lighter is deeper).

**A ravine whose mouth is pinched shut reads as a lake.** Where a ravine or
fjord meets the sea, its two sides often run into the coast at one point, so
the drawing has no opening and the ravine comes out as an enclosed lake. Set
`sketch.JOIN_CHANNELS: true` in the world's `tuning.yml` to join these to the
open water: any water region inside land no wider than `CHANNEL_MAX_WIDTH`
(px), at least `CHANNEL_MIN_LENGTH_RATIO` times as long as it is wide, whose
end reaches the open water along at most `CHANNEL_MAX_GAP` px of line is
joined, and a channel is cut through that line. Each join is logged with its
position (`Joined a channel (16px wide, 5 piece(s)) to the open water at
x=1243, y=375 ...`); check those spots. A narrow lake near the coast can be
joined by mistake: lower the limits or raise the length ratio, or leave the
setting off and open the mouths in the drawing. Regions under 4px wide are slivers between doubled pen
lines and are never joined.

## The workflow

`workflow.py` runs, in order:

A black-and-white sketch holds two regions, inside and outside its outlines
(land and water, plug and hole, even and odd). Everything is built from that
one land mask:

```
sketch --outline--> lines --land_mask--> mask --class_rasters--> a class raster per schema
                                              \--polygon_sets--> even/odd polygons --labeled_vectors--> per schema
```

0. `outline(image, cfg)`: the sketch traced to 1px lines, or your edited
   outline (an edited outline is just another input).
1. `land_mask(image, cfg)`: fill the outline into a boolean mask (True: land).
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

What each command writes: see [Commands](#commands) above.

## Tuning

Tracing is driven by parameters (threshold mode and offset, blur, close
kernel, minimum stroke size, endpoint bridging radius), set in
`preprocess.TRACE_SETTINGS`. The module docstring in `preprocess.py` lists
each one and what it does. They aren't in `tuning.yml` yet (see TODOS.md).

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
