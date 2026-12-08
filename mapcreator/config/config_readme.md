# config

Settings, and the code that reads them. Config here means settings files plus
their typed models.

## What's here

| File                   | Purpose |
|------------------------|---------|
| `models.py`            | dataclasses for every config kind and `read_config_file(path, kind=...)` |
| `paths.py`             | where things live, derived from the repo location |
| `constants.py`         | code defaults and config file names |
| `class_registry.yml`   | class IDs, names, colors and parameters per schema (base, terrain, terrain_character, climate) |
| `class_run_scheme.yml` | how contour parity (odd/even depth) maps to class IDs per schema |

## Config kinds

`read_config_file(path, kind=...)` returns a typed object:

- `"extract"` → `ExtractConfig`: image, output folder, world extent, CRS,
  polygon thresholds, verbosity. Default file: `worlds/<world>/config/extract_sketch.yml`.
- `"class_registry"` → `ClassRegistry`: the schemas and their `ClassDef`s.
- `"class_run_scheme"` → `RunSchemeConfig`.
- `"class_configs"` → `ClassConfig`: registry and run scheme together, validated.

Pass `path=None` to use the default for that kind. Relative paths inside an
extract config resolve against the config file's folder.

## Paths

`paths.py` builds everything from `REPO_DIR`:

- `CONFIG_DIR`: this folder (package defaults)
- `WORLD_DIR`: `worlds/<world>/`, chosen by `constants.WORLD_NAME`
- `WORLD_CONFIG_DIR`, `EDITS_DIR`, `LOGS_DIR`, `PROCESSED_DATA_DIR` (`generated/`)

## What to know before jumping in

- The registry is the backbone of the class system: a class is an ID with a
  name, a color, and optional parameters (`role`, `strength`, `smooth_px`,
  `roughness`). Nothing reads `strength` or `smooth_px` yet; the terrain stage will.
- `paths.py` is the seam for environment handling. A fuller environment
  layer, if it comes, replaces it.
- The run scheme is tied to the sketch workflow's odd/even parity. It goes away
  or changes shape when color extraction lands.
- `read_config_file` still prints a "Reading config file..." line with
  `print()`; it should log instead.
