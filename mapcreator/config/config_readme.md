# config

Settings, and the models that turn them into dataclasses. Config here means
settings files plus their typed models. Reading the files (includes, `${...}`
references, typed access) is `mapcreator/environ`'s job; see
`environ/environ_readme.md`.

## What's here

```
config/
├── models.py              dataclasses for the class system and a sketch run, and their builders
├── world_root.yml         WORLD_ROOT: which world this checkout works on
├── global/                definitions every world uses (the "global project")
│   ├── class_registry.yml   class IDs, names, colors and parameters per schema
│   └── class_run_scheme.yml how contour parity (odd/even) maps to class IDs per schema
├── defaults/              fallbacks; a world overrides any of them from its own folder
│   ├── directories.yml    the world folder structure under WORLD_ROOT
│   ├── run.yml            logging
│   ├── world.yml          name, grid extent and CRS, source file patterns
│   └── tuning.yml         stage tuning: vectorize, sketch
└── stages/                one inputs file per command group
    ├── extract_sketch.yml extract-all, extract-image, extract-vector, extract-raster
    └── edit.yml           recolor, paint
```

## Three kinds of settings

| Kind | Lives in | Examples |
|------|----------|----------|
| **Definitions** | `config/global/` (repo) | class registry, run scheme; later palettes, terrain and climate types |
| **Defaults** | `config/defaults/` (repo) | folder layout, logging, default extent, tuning values |
| **World settings** | `<WORLD_ROOT>/config/*.yml` (world folder) | this world's name, extent and size, source patterns, the tuning values it changes |

A world folder's `config/` mirrors `defaults/`: a `world.yml` and a
`tuning.yml` that hold only what the world changes. Any other `*.yml` there is
merged too, in name order, so more world files can be added without touching
the repo. A world with no config folder at all runs on the defaults.

## How a run's settings come together

```
stages/<stage>.yml
  include: global/*.yml                 definitions
           defaults/*.yml               fallbacks
           world_root.yml               WORLD_ROOT
           ${WORLD_ROOT}/config/*.yml   the world's own settings
  + the stage's own files (fetchables, deliverables)
```

Later includes override earlier ones, and the stage file overrides them all,
so a stage file only declares what it owns. The world's include path can
follow `WORLD_ROOT` because `world_root.yml` comes earlier in the list.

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
  rest comes from the merged settings.
- `build_class_registry`, `build_run_scheme_config`, `build_class_resolver`:
  plain dict-to-dataclass builders the two functions above use.

## What to know before jumping in

- Definitions are versioned with the code because the code depends on them
  (class IDs and roles must match what the stages expect).
- The registry is the backbone of the class system: a class is an ID with a
  name, a color, and optional parameters (`role`, `strength`, `smooth_px`,
  `roughness`).
- Keys in settings sections are UPPER_CASE, read with dotted paths
  (`cfg.get_float("vectorize.MIN_AREA")`).

Open work: [TODOS.md, config](../../TODOS.md#config).
