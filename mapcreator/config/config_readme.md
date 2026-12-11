# config

The settings every world starts from, the worlds file, the stage inputs, and
the models that turn settings into dataclasses. Reading YAML (includes,
`${...}` references, typed access) is `mapcreator/environ`'s job; worlds and
copying settings into them are `mapcreator/world`'s.

## What's here

```
config/
├── models.py              dataclasses for the class system and a sketch run, and their builders
├── worlds.yml             the known worlds, MAP_DATA and the default world (see world/world_readme.md)
├── global/                definitions: copied into every world
│   ├── class_registry.yml   class IDs, names, colors and parameters per schema
│   └── class_run_scheme.yml how contour parity (odd/even) maps to class IDs per schema
├── defaults/              starting settings: copied into every world
│   ├── directories.yml    the world folder structure under WORLD_ROOT
│   ├── run.yml            logging
│   ├── world.yml          name, grid extent and CRS, source file patterns
│   └── tuning.yml         stage tuning: vectorize, sketch
└── stages/                one inputs file per command group
    ├── initialize.yml     initialize
    ├── extract_sketch.yml extract-all, extract-image, extract-vector, extract-raster
    └── edit.yml           recolor, paint
```

## Where settings live

| Kind | In the repo | In a world |
|------|-------------|------------|
| **Definitions** (classes, run scheme; later palettes, terrain and climate types) | `config/global/`: the source | `<world>/config/`: the copy runs use |
| **Defaults** (layout, logging, extent, tuning) | `config/defaults/`: the source | `<world>/config/`: the copy runs use |
| **Stage inputs** (what a command reads and writes) | `config/stages/` | |
| **Which worlds exist** | `config/worlds.yml` | |

`mapc initialize <name>` copies `global/` and `defaults/` into the world's
`config/` folder (one flat folder) and later adds new keys to it. Runs never
read `global/` or `defaults/`; they are where new keys come from and the list
of keys a world must have.

## How a run's settings come together

```
stages/<stage>.yml
  include: ${WORLD_ROOT}/config/*.yml   the world's settings, every file, by name
  + the stage's own files (fetchables, deliverables)
```

`WORLD_ROOT` is the chosen world's folder, handed to the parser by the CLI. A
local inputs file that includes a stage and sets `WORLD_ROOT` itself wins over
the chosen world.

## Settings in `defaults/`

| File | Section | Keys |
|------|---------|------|
| `run.yml` | `run` | `VERBOSE`, `LOG_DIR`, `LOG_FILE`, `LOG_FILE_FORMAT` |
| `world.yml` | `world` | `NAME` (logs and log file names) |
| | `grid` | `CRS`, `XMIN`, `YMIN`, `XMAX`, `YMAX`: the world grid every layer lives on |
| | `sources` | `SKETCH_GLOB`: the sketch's file pattern in `<WORLD_ROOT>/sources` |
| `tuning.yml` | `vectorize` | `MIN_AREA`, `MIN_POINTS` |
| | `sketch` | `COMPUTE_EXTENT_POLYGONS`, `ADD_PARITY` |
| `directories.yml` | `dirs` | the world folder structure (see `environ/directory_management/`) |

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

- A file in `global/` and one in `defaults/` can't share a name: a world's
  `config/` holds one of each.
- Adding a setting: add it to the right file in `defaults/` (or `global/`),
  then `mapc initialize <world>` adds it to each world. Until then, runs on
  that world fail and name the missing key.
- The registry is the backbone of the class system: a class is an ID with a
  name, a color, and optional parameters (`role`, `strength`, `smooth_px`,
  `roughness`).
- Keys in settings sections are UPPER_CASE, read with dotted paths
  (`cfg.get_float("vectorize.MIN_AREA")`).

Open work: [TODOS.md, config](../../TODOS.md#config).
