# config

Settings, and the models that turn them into dataclasses. Config here means
settings files plus their typed models. Reading
the files (includes, `${...}` references, typed access) is
`mapcreator/environ`'s job; see `environ/environ_readme.md`.

## What's here

```
config/
├── models.py              dataclasses for the class system and a sketch run, and their builders
├── world.yml              the world's settings: name, grid extent, overrides, source file patterns
├── shared/                settings every stage can include
│   ├── directories.yml    WORLD_ROOT (where the world's data lives) and its folder structure
│   ├── defaults.yml       project defaults: run/logging, grid, vectorize, sketch
│   ├── class_registry.yml class IDs, names, colors and parameters per schema
│   └── class_run_scheme.yml  how contour parity (odd/even) maps to class IDs per schema
└── stages/                one inputs file per command group
    ├── extract_sketch.yml extract-all, extract-image, extract-vector, extract-raster
    └── edit.yml           recolor, paint
```

The world's settings are in `world.yml`, which every stage includes after the
shared defaults, so any key there wins. The world's data (source art, edits,
outputs, logs) lives outside the repo under `WORLD_ROOT`.

## How a run's settings come together

```
stages/<stage>.yml
  include: shared/directories.yml   the layout
           shared/defaults.yml      project defaults
           shared/class_*.yml       shared configurations (registry, run scheme)
           world.yml                world settings and overrides
  + the stage's own files (fetchables, deliverables)
```

Later includes override earlier ones, and the stage file overrides them all,
so a stage file should only declare what it owns. Tunables belong in
`defaults.yml` and get overridden per world.

## Settings in `defaults.yml`

| Section     | Keys | Used for |
|-------------|------|----------|
| `run`       | `VERBOSE`, `LOG_DIR`, `LOG_FILE`, `LOG_FILE_FORMAT` | logging for every run |
| `world`     | `NAME` | display name in logs and log file names |
| `grid`      | `CRS`, `XMIN`, `YMIN`, `XMAX`, `YMAX` | the world grid every layer lives on |
| `vectorize` | `MIN_AREA`, `MIN_POINTS` | polygon filters |
| `sketch`    | `COMPUTE_EXTENT_POLYGONS`, `ADD_PARITY` | sketch extraction options |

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

- The registry is the backbone of the class system: a class is an ID with a
  name, a color, and optional parameters (`role`, `strength`, `smooth_px`,
  `roughness`). Nothing reads `strength` or `smooth_px` yet; the terrain stage will.
- The run scheme is tied to the sketch workflow's odd/even parity. It goes away
  or changes shape when color extraction lands.
- Keys in settings sections are UPPER_CASE, read with dotted paths
  (`cfg.get_float("vectorize.MIN_AREA")`).
