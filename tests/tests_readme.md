# tests

```
pip install -e .[dev]
pytest
```

| File                  | Covers |
|-----------------------|--------|
| `test_config.py`      | `ConfigParser` and `InputConfig`: accessors, parsing, interpolation, include merging |
| `test_directories.py` | the layout model, references, building on disk |
| `test_files.py`       | newest-file ranking, fetchables, deliverables |
| `test_pipeline.py`    | `init_pipeline_config()` end to end with the shared config files; runtime values |
| `test_errors.py`      | `fail()`: exception types, chaining, the log record's line |
| `conftest.py`         | `yaml_writer`: write a YAML file into a test folder |

## What to know before jumping in

- Tests write only under pytest's `tmp_path`. The end-to-end tests use the
  repo's real shared config files but point the world layout and data root at
  temporary folders.
- Runtime values are set with `monkeypatch.setenv`, never on the machine.
- The pipeline stages (sketch, vectorize, rasters) have no tests yet.
