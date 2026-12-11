# mapcreator package

The package is laid out by pipeline stage, so folders follow the data:

| Folder            | Stage      | What it does |
|-------------------|------------|--------------|
| `extract/`        | extract    | source art into masks and class layers (`sketch/` for drawings, `color/` for painted maps) |
| `vectorize/`      | vectorize  | binary masks into polygons with holes |
| `geo/`            | (shared)   | the world grid, class rasters, GeoDataFrame helpers, exporters |
| `edits/`          | edit       | changes on top of generated layers (today: paint and recolor class rasters) |
| `terrain/`        | build      | heightmap from resolved layers (placeholder) |
| `apps/`           | (tools)    | interactive tools on top of the pipeline (placeholder: the tuner) |
| `config/`         | (shared)   | settings: YAML defaults, the worlds file, stage inputs, the models that load them |
| `world/`          | (shared)   | known worlds, choosing one for a run, copying settings into a world |
| `environ/`        | (shared)   | reading config: includes, references, the folder layout, input files, run setup |
| `cli/`            | (entry)    | the `mapc` command; one module per command group |
| `log/`            | (shared)   | semantic logging (section, process_step, success, ...) |

## What to know before jumping in

- **Every run starts with `init_pipeline_config`** (the CLI's `start_run`). It
  resolves the stage's YAML, builds the world's
  folders, configures logging once, and finds the input files.
- **Settings live in YAML, and each world has its own.** The repo's
  `config/global/` and `config/defaults/` are copied into a world by
  `mapc initialize`; runs read only the world's copy, plus one inputs file per
  stage in `config/stages/`. Code reads them through the
  run's `InputConfig` (`p.cfg.get_float("vectorize.MIN_AREA")`), never raw dicts.
- **World data lives outside the repo.** `config/worlds.yml` lists the worlds;
  a run's world is `--world`, then `MAPC_WORLD`, then `CURRENT` there.
- **Paths come from the layout** (`p.dirs.world.generated`) and source files from
  fetchables (`p.transfers.fetchables.sketch_image.path`). Nothing hard-codes a
  machine path.
- **Logging.** Modules get `logger = log.getLogger(__name__)` and never set up
  output; the run setup does that once.
- **No logic in the CLI or apps.** They parse arguments and call stage
  functions, so anything a command does can be done from Python.
- **Style.** Type hints everywhere. Prefer public helper functions over
  private `_name` ones, since helpers get reused across stages.

## Open work

Tracked in the root [TODOS.md](../TODOS.md), by subpackage.
