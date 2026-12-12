# tests

```
pip install -e .[dev]
pytest
```

| File                  | Covers |
|-----------------------|--------|
| `test_config.py`      | `ConfigParser` and `InputConfig`: accessors, parsing, interpolation, include merging, include paths from config values and globs |
| `test_directories.py` | the layout model, references, section roots from other sections, building on disk |
| `test_files.py`       | newest-file ranking, fetchables, deliverables |
| `test_world.py`       | the worlds file, choosing a world, filling settings (and moving flat-layout files), syncing a stage's files before a run, per-file key checks, definition checks, `initialize_world()`, the world commands, `--save-steps` |
| `test_pipeline.py`    | `init_pipeline_config()` end to end with the real stage files and a temporary world; runs read only the world; missing keys and files fail; only the stage's files are checked; run values |
| `test_preprocess.py`  | sketch preprocessing on a small synthetic drawing: step images written to a folder, named by step; none without one |
| `test_extract.py`     | extraction on synthetic masks (island, lake, nested islet, corner-touching islands): rasters equal the mask lookup, polygon counts and holes, labels per schema |
| `test_regions.py`     | region parity (open water, land, lake, islet), lines split between regions, a gap flooding the land and being found, `process_image` keeping lakes |
| `test_reclass.py`     | `recolor` and `paint` read the registry; class lookup by name or id; edited copy vs overwrite |
| `test_utils_geo.py`   | flood fill, invert, dissolve; class raster write/read and palette |
| `test_errors.py`      | `fail()`: exception types, chaining, the log record's line |
| `conftest.py`         | `yaml_writer`: write a YAML file into a test folder |

## What to know before jumping in

- Tests write only under pytest's `tmp_path`. The end-to-end tests run the
  real stage files on a temporary world filled from the repo's defaults.
- `test_world.py` points the worlds file at a temporary one (monkeypatching
  `mapcreator.world.registry.WORLDS_FILE`) and clears `MAPC_WORLD`, so it never
  touches `config/worlds.yml`.

Open work: [TODOS.md, tests](../TODOS.md#tests).
