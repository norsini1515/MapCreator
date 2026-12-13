# cli

The `mapc` command (Typer). Run `mapc --help`, or `python -m mapcreator.cli`.

## What's here

| File          | Commands | Stage inputs |
|---------------|----------|--------------|
| `app.py`      | `test`   | none: checks the CLI and logging |
| `world.py`    | `initialize`, `worlds`, `use` | `config/stages/initialize.yml` (initialize) |
| `extract.py`  | `extract-all`, `extract-outline`, `extract-image`, `extract-vector`, `extract-raster`, `edit-outline` (what each writes: `extract/sketch/sketch_readme.md`) | `config/stages/extract_sketch.yml` |
| `edit.py`     | `recolor`, `paint` | `config/stages/edit.yml` |
| `__main__.py` | (entry)  | imports the command modules so they register, then runs `app` |

The entry point in `pyproject.toml` is `mapcreator.cli.__main__:main`.

## Before running

```
mapc initialize Ettrial            # creates <MAP_DATA>/Ettrial, or updates its settings
mapc initialize Ettrial --dry-run  # what it would add, writing nothing
mapc use ettrial                   # the default world (any case)
mapc worlds                        # known worlds; * marks the default
```

`initialize` takes `--path` to put a new world somewhere other than
`<MAP_DATA>/<name>`. Put the source art in `<world>/sources/`.

Every working command takes `--world/-w`, `--inputs/-i` (a stage name or a
path to an inputs YAML) and `--verbose/-v`. Without `--world`, the world is
`MAPC_WORLD`, then `CURRENT` in `config/worlds.yml`. `mapc use` writes
`CURRENT`; it can't set `MAPC_WORLD`, since a program can't change its shell's
environment. Set that yourself for a session.

A small local inputs file can override anything, including `WORLD_ROOT`, which
then wins over the chosen world:

```yaml
include: <repo>/mapcreator/config/stages/extract_sketch.yml
WORLD_ROOT: "D:/map_data/Ettrial"
```

## Adding a command

1. Put it in the module for its group, or start a new module for a new stage.
2. Decorate with `@app.command("name")` (import `app` from `cli.app`).
3. Take `world: Optional[str] = WORLD_OPTION`, and make the first line
   `p = start_run(<stage>, "name", world=world, verbose=verbose)`.
   That builds the run (config, layout, files) and configures logging, once.
4. Keep the body thin: read what it needs off `p`, call stage functions, report.
5. A new module must be imported in `__main__.py` to register its commands.

## Logging per run

`start_run` calls `init_pipeline_config`, which configures the `mapcreator`
logger once:

- file: `<WORLD_ROOT>/logs/<process>/<World>-<process>_<timestamp>.log`
  (`run.LOG_DIR` and `run.LOG_FILE` in the world's `run.yml`)
- level: DEBUG with `--verbose` or `run.VERBOSE: true`, else INFO
- `include=["__main__"]` so messages land under `python -m` too

## What to know before jumping in

- `recolor` and `paint` take classes and colors only from the world's class
  registry, by `--schema` (and `--class` for paint: a name or an id).
- `start_run` first brings the world files the stage lists up to date with
  the template (copies a missing file, adds missing keys) and logs each
  change as a warning. The world's own extra keys are left alone.
- The extract commands take `--save-steps`: write each preprocessing step's
  image for this run, like `-v` for logging. The world's `sketch.SAVE_STEPS`
  turns it on for every run.
- They also take `--land-point X,Y`, a pixel inside your land (or
  `sketch.LAND_POINT` for every run): if it comes out as water, the run logs
  where the coastline has a gap.
- Errors before logging is configured (a bad YAML, an unknown reference) show as
  a Python traceback with the message at the bottom.
