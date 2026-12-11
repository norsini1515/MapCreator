# tests

```
pip install -e .[dev]
pytest
```

| File                  | Covers |
|-----------------------|--------|
| `test_config.py`      | `ConfigParser` and `InputConfig`: accessors, parsing, interpolation, include merging, include paths from config values and globs |
| `test_directories.py` | the layout model, references, building on disk |
| `test_files.py`       | newest-file ranking, fetchables, deliverables |
| `test_pipeline.py`    | `init_pipeline_config()` end to end with the real stage file and a temporary world folder (with and without its own config); run values |
| `test_errors.py`      | `fail()`: exception types, chaining, the log record's line |
| `conftest.py`         | `yaml_writer`: write a YAML file into a test folder |

## What to know before jumping in

- Tests write only under pytest's `tmp_path`. The end-to-end tests include the
  real `extract_sketch.yml` and override `WORLD_ROOT` with a temporary folder,
  the same way a local stage file can.

Open work: [TODOS.md, tests](../TODOS.md#tests).
