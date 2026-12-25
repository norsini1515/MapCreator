# config

What every world starts from, which worlds exist, what each command reads,
and the models that turn settings into dataclasses. Reading YAML (includes,
`${...}` references, typed access) is `mapcreator/environ`'s job; worlds and
copying settings into them are `mapcreator/world`'s.

## What's here

```
config/
├── models.py                  dataclasses for the class system and a sketch run, and their builders
├── worlds.yml                 the known worlds, MAP_DATA and the default world
├── stages/                    one inputs file per command group; lists the world files it uses
│   ├── initialize.yml         initialize (every world file)
│   ├── extract_sketch.yml     extract-all, -outline, -image, -vector, -raster, edit-outline
│   └── edit.yml               recolor, paint
└── world_template/            what `mapc initialize` copies into <world>/config/
    ├── definitions/           what things are
    │   ├── class_registry.yml   class IDs, names, colors, roles per schema
    │   └── class_run_scheme.yml contour parity (even/odd) -> class ID per schema
    └── settings/              how this world is set up and tuned
        ├── directories.yml    the world folder structure under WORLD_ROOT
        ├── run.yml            logging
        ├── world.yml          name, grid extent and CRS, source file patterns
        └── tuning.yml         stage tuning: vectorize, sketch
```

## Where settings live

| What | In the repo | In a world |
|------|-------------|------------|
| **Definitions** (classes, run scheme; later palettes, terrain and climate types) | `world_template/definitions/` | `<world>/config/definitions/` |
| **Settings** (layout, logging, extent, tuning) | `world_template/settings/` | `<world>/config/settings/` |
| **What a command reads** | `stages/` | |
| **Which worlds exist** | `worlds.yml` | |

A world's `config/` mirrors the template folder for folder.
`mapc initialize <name>` copies the template in and later adds new keys to
it. Runs never read the template: it is where new keys come from, and what a
run checks the world's files against.

## How a run's settings come together

A stage file lists the world files it uses, one by one:

```yaml
# stages/extract_sketch.yml
include:
  - ${WORLD_ROOT}/config/settings/directories.yml
  - ${WORLD_ROOT}/config/settings/run.yml
  - ${WORLD_ROOT}/config/settings/world.yml
  - ${WORLD_ROOT}/config/settings/tuning.yml
  - ${WORLD_ROOT}/config/definitions/class_registry.yml
  - ${WORLD_ROOT}/config/definitions/class_run_scheme.yml

fetchables:                           # inputs: the newest matching file
  - name: sketch_image
    glob: "${sources.SKETCH_GLOB}"
    location: "${dirs.sources.sketches}"

stage:
  NAME: extract-sketch
  OUTPUT_DIR: "${dirs.world.generated}/${stage.NAME}"

deliverables:                         # outputs: every file the stage writes
  - name: land_mask
    filename: "{sketch}_land.png"
    location: "${stage.OUTPUT_DIR}/masks"
  - name: class_raster
    filename: "{schema}_class.tif"
    location: "${stage.OUTPUT_DIR}/rasters"
  # ... outline, even_vectors, odd_vectors, labeled_vectors, steps, edited_outline
```

**The stage file names every input and output.** The code asks for "the land
mask path" and gets it from here; renaming or moving an output is a change to
this file, not the code. `{sketch}` is the source file's name (no extension),
`{schema}` each schema (base, terrain, climate). Each run overwrites the last.
One deliverable is yours rather than the pipeline's: `edited_outline`
(`edits/outlines/{sketch}_outline.png`), which `mapc edit-outline` creates and
you fix by hand; runs read it and never write it.

Later includes override earlier ones, and the stage file overrides them all.
`WORLD_ROOT` is the chosen world's folder, handed in by the CLI; a local
inputs file that includes a stage and sets `WORLD_ROOT` itself wins.

Before a command runs, **the files its stage lists** are brought up to date
with the template: a missing file is copied, missing keys are added (values
and comments kept), and each change is logged as a warning. Keys the world
has that the template doesn't are left alone. Files the stage doesn't list
aren't touched, so `edit` never edits `tuning.yml`.

## Which stage reads what

| Stage | directories | run | world | tuning | class_registry | class_run_scheme |
|-------|:-:|:-:|:-:|:-:|:-:|:-:|
| `initialize` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `extract_sketch` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `edit` | ✓ | ✓ | ✓ | | ✓ | |

## Keys in `world_template/settings/`

| File | Section | Keys |
|------|---------|------|
| `run.yml` | `run` | `VERBOSE`, `LOG_DIR`, `LOG_FILE`, `LOG_FILE_FORMAT` |
| `world.yml` | `world` | `NAME` (logs and log file names) |
| | `grid` | `CRS`, `XMIN`, `YMIN`, `XMAX`, `YMAX`: the world grid every layer lives on |
| | `sources` | `SKETCH_GLOB`: the sketch's file pattern in `dirs.sources.sketches` |
| `tuning.yml` | `vectorize` | `MIN_AREA`, `MIN_POINTS` |
| | `sketch` | `COMPUTE_EXTENT_POLYGONS`, `ADD_PARITY`, `SAVE_STEPS` (write each preprocessing step's image to `generated/extract-sketch/steps/<image>/`; `--save-steps` turns it on for one run), `LAND_POINT` (`[x, y]` inside your land: if it comes out as water, the run reports the coastline gap; `--land-point` for one run), `JOIN_CHANNELS` / `CHANNEL_MAX_WIDTH` / `CHANNEL_MAX_GAP` / `CHANNEL_MIN_LENGTH_RATIO` (join ravines whose mouth is pinched shut in the drawing to the open water; off by default, see the sketch readme), `USE_EDITED_OUTLINE` (fill your edited outline in place of tracing when it exists; `--trace` ignores it for one run), `INPUT_IS_OUTLINE` (the input is line art: read its lines instead of tracing; or `--outline`) |
| `directories.yml` | `dirs` | the folder structure: sections `world` and `sources` (see `environ/directory_management/`) |

## models.py

- `ClassDef`, `ClassRegistry`, `RunSchemeConfig`, `ClassConfig`: the class
  system. `class_config_from_input(cfg)` builds a validated `ClassConfig` from a
  run's resolved config.
- `ExtractConfig`: one sketch extraction run.
  `extract_config_from_pipeline(p)` builds it: the image is the stage's
  `sketch_image` fetchable, the output folder is `dirs.world.generated`, and the
  rest comes from the world's settings.
- `build_class_registry`, `build_run_scheme_config`, `build_class_resolver`:
  plain dict-to-dataclass builders the two functions above use.

## What to know before jumping in

- **Adding a setting:** add it to the right template file, then
  the next run of a stage that lists that file adds it to the world, with a
  warning. `mapc initialize <world>` adds it to every file at once.
- **Adding a template file:** put it in `definitions/` or `settings/`, list it
  in the stages that need it, then `mapc initialize` copies it into each world.
- **New directory entries** in an existing section aren't added to existing
  worlds (sections are lists, and lists aren't merged); a new section is. See
  [TODOS.md, world](../../TODOS.md#world).
- The registry is the backbone of the class system: a class is an ID with a
  name, a color, and optional parameters (`role`, `strength`, `smooth_px`,
  `roughness`). The code finds some classes by role; keep those roles.
- Keys in settings sections are UPPER_CASE, read with dotted paths
  (`cfg.get_float("vectorize.MIN_AREA")`).

Open work: [TODOS.md, config](../../TODOS.md#config).
