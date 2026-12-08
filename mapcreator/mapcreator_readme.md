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

- **Settings live in `config/`.** Defaults ship as YAML there; each world
  overrides them in `worlds/<world>/config/`. Code reads settings through
  `config.models.read_config_file`, never raw dicts.
- **Paths come from `config/paths.py`.** Nothing hard-codes a machine path; the
  repo works wherever it is checked out.
- **Logging.** Modules get `logger = log.getLogger(__name__)` and never set up
  output. Each CLI command calls `configure_logging(<process>)` once, first.
- **No logic in the CLI or apps.** They parse arguments and call stage
  functions, so anything a command does can be done from Python.
- **Style.** Type hints everywhere. Prefer public helper functions over
  private `_name` ones, since helpers get reused across stages.

## Known rough edges

- Several modules import each other's private helpers (`geo.rasters._hex_to_rgb`
  in `edits/`, `vectorize.contours._cnt_coords` in `polygonize`). These should
  become public.
- `config/constants.py` mixes world settings (`WORLD_NAME`) with code
  defaults; world settings belong in the world's config.
