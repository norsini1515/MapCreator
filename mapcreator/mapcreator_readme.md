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
| `config/`         | (shared)   | settings: YAML defaults, the models that load them, paths, constants |
| `cli/`            | (entry)    | the `mapc` command; one module per command group |
| `log/`            | (shared)   | semantic logging (section, process_step, success, ...) |

## What to know before jumping in

- **Every run starts with `init_pipeline_config`** (the CLI's `start_run`). It
  resolves the stage's YAML, builds the world's
  folders, configures logging once, and finds the input files.
- **Settings live in YAML.** Shared defaults and configurations in
  `config/shared/`, the world's settings in `config/world.yml`, one inputs file
  per stage in `config/stages/`. Code reads them through the
  run's `InputConfig` (`p.cfg.get_float("vectorize.MIN_AREA")`), never raw dicts.
- **World data lives outside the repo**, under `WORLD_ROOT`
  (`config/shared/directories.yml`).
- **Paths come from the layout** (`p.dirs.world.generated`) and source files from
  fetchables (`p.transfers.fetchables.sketch_image.path`). Nothing hard-codes a
  machine path.
- **Logging.** Modules get `logger = log.getLogger(__name__)` and never set up
  output; the run setup does that once.
- **No logic in the CLI or apps.** They parse arguments and call stage
  functions, so anything a command does can be done from Python.
- **Style.** Type hints everywhere. Prefer public helper functions over
  private `_name` ones, since helpers get reused across stages.

## Known rough edges

- Several modules import each other's private helpers (`geo.rasters._hex_to_rgb`
  in `edits/`, `vectorize.contours._cnt_coords` in `polygonize`). These should
  become public.
- The sketch workflow names its own output files; they should become
  deliverables in the stage file.
