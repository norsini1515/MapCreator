# cli

The `mapc` command (Typer). Run `mapc --help`, or `python -m mapcreator.cli`.

## What's here

| File          | Commands | Notes |
|---------------|----------|-------|
| `app.py`      | `test`   | the Typer `app` and the run setup every command shares |
| `extract.py`  | `extract-all`, `extract-image`, `extract-vector`, `extract-raster` | sketch extraction |
| `edit.py`     | `recolor`, `paint` | changes to existing class rasters |
| `__main__.py` | (entry)  | imports the command modules so they register, then runs `app` |

The entry point in `pyproject.toml` is `mapcreator.cli.__main__:main`.

## Adding a command

1. Put it in the module for its group, or start a new module for a new stage.
2. Decorate with `@app.command("name")` (import `app` from `cli.app`).
3. Call `configure_logging("name", verbose=...)` first, exactly once.
4. Keep the body thin: parse options, call stage functions, report.
5. A new module must be imported in `__main__.py` to register its commands.

## Logging per run

`configure_logging(process_name, verbose, to_file)` sets up the `mapcreator`
logger once per run:

- file: `worlds/<world>/logs/<process>/<World>-<process>_<timestamp>.log`
- level: DEBUG when `--verbose` or the YAML's `verbose: true`
  (`yaml_verbose(config)` reads that key without logging), else INFO
- `include=["__main__"]` so messages land under `python -m` too

## What to know before jumping in

- `recolor` and `paint` default to `config/raster_classifications.yml`, which
  doesn't exist; pass `--config` until they are moved onto the class registry.
