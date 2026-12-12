# environ

The configuration layer every run starts with. One call turns a stage's inputs
YAML into everything a command needs: the resolved
config, the world's directory layout (built on disk), the stage's input and
output files, and an open run log.

```python
from mapcreator.environ import init_pipeline_config

p = init_pipeline_config("extract_sketch", process="extract-all")
min_area = p.cfg.get_float("vectorize.MIN_AREA")
out_dir  = p.dirs.world.generated                      # Path
sketch   = p.transfers.fetchables.sketch_image.path    # newest matching file
```

Nothing reads environment variables, builds a path by hand, or globs for its
own inputs. If it is configuration, it is in YAML and comes through here.

## Module layout

```
environ/
├── config_parser.py       inputs YAML -> InputConfig: include merging and ${...} interpolation
├── input_config.py        InputConfig: the resolved mapping with typed get_* accessors
├── files_config.py        FilesConfig: fetchables (inputs) and deliverables (outputs)
├── pipeline_config.py     PipelineConfig.build() / init_pipeline_config(): puts it all together;
│                          build_run_values(): the two values only the run knows (${env.*})
├── keywords.py            the reserved YAML keywords, in one place
└── directory_management/  the directory layout model and the code that builds it on disk
```

See `directory_management/directory_management_readme.md` for the layout itself.

## What `build()` does, in order

1. **The run values** (`build_run_values()`): the process name and the run
   timestamp.
2. **Parse the inputs YAML** (`ConfigParser.parse()`): merge the includes,
   interpolate `${...}`, return an `InputConfig`.
3. **Resolve the directory layout** (`DirectoryConfig`). Pure: nothing on disk
   changes yet.
4. **Configure logging, once.** Console plus a run log in `run.LOG_DIR`, named
   `run.LOG_FILE`, at DEBUG when `verbose` or `run.VERBOSE` is set. It comes
   after steps 1 to 3 because the log folder comes from the layout; a failure
   before this point (a bad YAML, an unknown reference) is raised with its
   message, so it still reaches the terminal.
5. **Build the layout on disk**: make missing folders, leave the rest alone.
6. **The transferable files** (`FilesConfig`). Fetchables are globbed now, so a
   missing input fails the build and names every miss at once.

The result is a `PipelineConfig` holding `cfg`, `dirs`, `transfers`, `env`,
`process`, `world`, `verbose` and `log_path`.

## Run values and the world

Only two values come from the run itself, as `${env.*}`:

| Key | Source |
|---|---|
| `PROCESS` | the command name (`extract-all`, `paint`, ...); names the log folder |
| `RUN_TIMESTAMP` | when the run started, `%Y%m%d_%H%M%S` |

Everything else is config. The world is its folder, `WORLD_ROOT`, handed to
the parser as a base value under every file:
`ConfigParser(env=...).parse(path, base={"WORLD_ROOT": ...})`, or
`init_pipeline_config(..., world_root=...)`. The CLI picks the world (see
`world/world_readme.md`). Any file can still set `WORLD_ROOT` and win.

Two more hooks on `init_pipeline_config`:

* `validate=` is called with the resolved config before anything is written
  (folders, log file). The CLI passes `world.settings.check_world_settings`
  (after `sync_world_settings` has filled the stage's world files),
  which checks each world file the stage read has every key its template has.
* `missing_hint=` is added to the error when an included file is missing.

The resolved `InputConfig` lists every YAML file read, in order, as
`cfg.sources`; that is how the check knows which world files a stage used.

## Inputs files

Each stage has one inputs file under `mapcreator/config/stages/`. It lists
the world files it uses, one by one, then adds only what the stage owns (its
files):

```yaml
# stages/extract_sketch.yml
include:
  - ${WORLD_ROOT}/config/settings/directories.yml
  - ${WORLD_ROOT}/config/settings/run.yml
  - ${WORLD_ROOT}/config/settings/world.yml
  - ${WORLD_ROOT}/config/settings/tuning.yml
  - ${WORLD_ROOT}/config/definitions/class_registry.yml
  - ${WORLD_ROOT}/config/definitions/class_run_scheme.yml

fetchables:
  - name: sketch_image
    glob: "${sources.SKETCH_GLOB}"
    location: "${dirs.sources.sketches}"
```

### Include paths

`include:` takes one path or a list. A relative path is taken from the
including file's folder; an absolute path is used as is.

* **References.** An include path can use `${env.*}`, and config values that
  are known when it is read: values from files earlier in the same include
  list, from the including file itself, from every file that includes it, and
  from the base values. Outer files win, as in the merge, so a local file can
  change `WORLD_ROOT` and every `${WORLD_ROOT}/...` include follows. A value
  that isn't known yet fails and names itself; `${dirs.*}` is not available.
* **Globs.** A path with `*`, `?` or `[` includes every matching file, in name
  order, and matching nothing is fine. A plain path must exist.

A local override file, for another machine or a one-off run:

```yaml
include: <repo>/mapcreator/config/stages/extract_sketch.yml
WORLD_ROOT: "D:/map_data/Ettrial"
```

### Include merging

The merge is a deep merge of mappings, and the including file wins:

* With a list of includes, later files override earlier ones, and the including
  file overrides them all.
* Mappings merge key by key at every depth, so a world can override one value
  in `grid` and keep the rest.
* Plain lists are replaced whole.
* **Except in `dirs`**: there, lists merge by entry `name`. An entry with the
  same name replaces the included one in place; a new name is appended.
* A file reached by two routes is fine. A file that includes itself, directly
  or through others, is an error.

### References

Interpolation runs after the merge, so a value can refer to anything in any
file. It repeats until nothing changes (up to 25 passes), then every reference
must have resolved, or the parse fails naming the leftovers.

| Form | Resolves to | Example |
|---|---|---|
| `${env.KEY}` | a run value (strict: unknown keys fail) | `${env.PROCESS}` |
| `${KEY}` | a config value, by bare name if it is unique | `${WORLD_ROOT}` |
| `${section.KEY}` | a config value, by dotted path | `${sources.SKETCH_GLOB}` |
| `${dirs.section.name}` | a directory in the layout (left for `DirectoryConfig`) | `${dirs.world.logdir}` |

Inside the `dirs` section itself, directory references are written relative:
`${world.logs}`. A bare name that appears in two sections is ambiguous; it
stays unresolved and fails, and the message says to use the dotted path.

## Reading values: `InputConfig`

```python
cfg.get_str("world.NAME")
cfg.get_int("vectorize.MIN_POINTS")
cfg.get_float("grid.XMAX")
cfg.get_bool("run.VERBOSE")            # true/false/yes/no/1/0, case-insensitive
cfg.get_path("WORLD_ROOT")
cfg.get_list("SCHEMAS", sep=";")       # a YAML list, or a ';'-separated string
cfg.get_int("RETRIES", 3)              # a default instead of an error
cfg.require(["grid.CRS", "world.NAME"])
```

Lookup goes top-level key, then dotted path, then a bare name unique across
sections. A missing key raises `ConfigKeyError` unless a default is given; a
value that can't be read as the requested type raises `ConfigTypeError`.

## Fetchables and deliverables: `FilesConfig`

A stage declares its files in its inputs YAML instead of finding them in code:

```yaml
fetchables:                       # inputs: must exist when the run starts
  - name: sketch_image
    glob: "baseland_*.jpg"
    location: "${dirs.world.sources}"

deliverables:                     # outputs: written by the stage
  - name: class_raster
    filename: "{schema}_class_map.tif"
    location: "${dirs.world.generated}"
```

* **Fetchables resolve at build**, each bound to the newest matching file (by
  `vN` in the name, then the newest date in the name, then modification time).
  Every miss is reported together, before any stage code runs.
* **Deliverables resolve on write.** Their names may hold `{}` tokens only the
  stage knows; fill them with `format_filename()`, write, then `produced()`.
* **Resolution is explicit.** Reading `.path` before a fetchable was found or a
  deliverable was produced raises `TransferableNotResolved`.
* The spec fields (`name`, `glob`, `filename_template`, `location`) are fixed
  after construction.

No stage declares deliverables yet; the sketch workflow still names its own
outputs. They are the planned way for new stages (color, terrain) to declare
theirs.

## Errors and logging

* **Every config error is logged, then raised**, through
  `mapcreator.utils.errors.fail(logger, msg, exc)`, and the record points at the
  line that called `fail()`.
* **Messages name the fix**: the key, the file, the section, and what to change.

## Design decisions

* **No environment variables.** Where the world lives and how it's set up is
  config, visible and reviewable; the same inputs resolve the same way from the
  CLI, a script or a test.
* **Composition, not inheritance.** `DirectoryConfig` and `FilesConfig` wrap an
  `InputConfig` and give a typed view of one part of it.
* **YAML declares, code consumes.** Settings, folders and file locations live
  in YAML, so changing them is an edit and a review, not a code change.
* **Strict over convenient.** Unresolved references, ambiguous bare names,
  unknown entry keys, duplicate names and wrong types all fail with a message.
* **Fail at build.** Missing inputs and unresolvable references stop the run
  before stage code starts.
* **Logging is configured once per run**, after the layout is known.

## Testing

| File | Covers |
|---|---|
| `tests/test_config.py` | `InputConfig` accessors and lookup, parsing, interpolation, include merging |
| `tests/test_directories.py` | the layout model, references, building on disk |
| `tests/test_files.py` | newest-file ranking, fetchables, deliverables |
| `tests/test_pipeline.py` | `init_pipeline_config()` end to end with the real stage and shared config files; run values |
| `tests/test_errors.py` | `fail()`: exception types, chaining, the log record's line |

`pytest` from the repo root runs everything.
