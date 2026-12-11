# cli

The `mapc` command (Typer). Run `mapc --help`, or `python -m mapcreator.cli`.

## What's here

| File          | Commands | Stage inputs |
|---------------|----------|--------------|
| `app.py`      | `test`   | none: checks the CLI and logging |
| `extract.py`  | `extract-all`, `extract-image`, `extract-vector`, `extract-raster` | `config/stages/extract_sketch.yml` |
| `edit.py`     | `recolor`, `paint` | `config/stages/edit.yml` |
| `__main__.py` | (entry)  | imports the command modules so they register, then runs `app` |

The entry point in `pyproject.toml` is `mapcreator.cli.__main__:main`.

## Before running

Set `WORLD_ROOT` in `mapcreator/config/world_root.yml` to the world's folder on
this machine. Put the source art in `<WORLD_ROOT>/sources/` and the world's
settings in `<WORLD_ROOT>/config/` (see `config/config_readme.md`).

Every working command takes `--inputs/-i` (a stage name or a path to an inputs
YAML) and `--verbose/-v`. A small local inputs file can override anything,
for example `WORLD_ROOT` on another machine:

```yaml
include: <repo>/mapcreator/config/stages/extract_sketch.yml
WORLD_ROOT: "D:/map_data/Ettrial"
```

## Adding a command

1. Put it in the module for its group, or start a new module for a new stage.
2. Decorate with `@app.command("name")` (import `app` from `cli.app`).
3. First line: `p = start_run(<stage>, "name", verbose=verbose)`.
   That builds the run (config, layout, files) and configures logging, once.
4. Keep the body thin: read what it needs off `p`, call stage functions, report.
5. A new module must be imported in `__main__.py` to register its commands.

## Logging per run

`start_run` calls `init_pipeline_config`, which configures the `mapcreator`
logger once:

- file: `<WORLD_ROOT>/logs/<process>/<World>-<process>_<timestamp>.log`
  (`run.LOG_DIR` and `run.LOG_FILE` in `config/defaults/run.yml`)
- level: DEBUG with `--verbose` or `run.VERBOSE: true`, else INFO
- `include=["__main__"]` so messages land under `python -m` too

## What to know before jumping in

- `recolor` and `paint` take labels and colors from the class registry unless
  `--config` points at a YAML with `classes` (label -> id) and `colors`
  (id -> color) per schema.
- Errors before logging is configured (a bad YAML, an unknown reference) show as
  a Python traceback with the message at the bottom.
