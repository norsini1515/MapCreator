# environ

The configuration layer every run starts with. One call turns a stage's inputs
YAML plus the runtime values into everything a command needs: the resolved
config, the world's directory layout (built on disk), the stage's input and
output files, and an open run log.

```python
from mapcreator.environ import init_pipeline_config

p = init_pipeline_config("extract_sketch", process="extract-all")
min_area = p.cfg.get_float("vectorize.MIN_AREA")
out_dir  = p.dirs.world.generated                      # Path
sketch   = p.transfers.fetchables.sketch_image.path    # newest matching file
```

Nothing in a stage reads `os.environ`, builds a path by hand, or globs for its
own inputs. If it is configuration, it comes through here.

## Module layout

```
environ/
├── runtime_env.py         the runtime values (${env.*}): world, data root, process, repo root, user, timestamp
├── config_parser.py       inputs YAML -> InputConfig: include merging and ${...} interpolation
├── input_config.py        InputConfig: the resolved mapping with typed get_* accessors
├── files_config.py        FilesConfig: fetchables (inputs) and deliverables (outputs)
├── pipeline_config.py     PipelineConfig.build() / init_pipeline_config(): puts it all together
├── keywords.py            the reserved YAML keywords, in one place
└── directory_management/  the directory layout model and the code that builds it on disk
```

See `directory_management/directory_management_readme.md` for the layout itself.

## What `build()` does, in order

1. **The runtime values** (`build_runtime_env()`): world, data root, process,
   repo root, user, timestamp. The only place the environment is read.
2. **Parse the inputs YAML** (`ConfigParser.parse()`): merge the includes,
   interpolate `${...}`, return an `InputConfig`.
3. **Resolve the directory layout** (`DirectoryConfig`). Pure: nothing on disk
   changes yet.
4. **Configure logging, once.** Console plus a run log in `run.LOG_DIR`, named
   `run.LOG_FILE`, at DEBUG when `verbose` or `run.VERBOSE` is set. It comes
   after steps 1 to 3 because the log folder comes from the layout; a failure
   before this point is raised with its message, so it still reaches the
   terminal.
5. **Build the layout on disk**: make missing folders, leave the rest alone.
6. **The transferable files** (`FilesConfig`). Fetchables are globbed now, so a
   missing input fails the build and names every miss at once.

The result is a `PipelineConfig` holding `cfg`, `dirs`, `transfers`, `env`,
`process`, `world`, `verbose` and `log_path`.

## The runtime values

| Key | Source |
|---|---|
| `WORLD` | `--world`, else `MAPCREATOR_WORLD` |
| `DATA_ROOT` | `MAPCREATOR_DATA_ROOT`: the folder on this machine that holds source art |
| `PROCESS` | the command name (`extract-all`, `paint`, ...) |
| `REPO_ROOT` | this checkout, from the package location |
| `USER`, `HOME` | the current user |
| `RUN_TIMESTAMP` | when the run started, `%Y%m%d_%H%M%S` |

`WORLD` and `DATA_ROOT` have no defaults: a guessed world or data folder reads
or writes the wrong files. Set them once per machine.

## Inputs files

Each stage has one inputs file under `mapcreator/config/stages/`. It includes
the shared files and the world's file, and adds only what the stage owns (its
files):

```yaml
# stages/extract_sketch.yml
include:
  - ../shared/directories.yml
  - ../shared/defaults.yml
  - ../shared/class_registry.yml
  - ../shared/class_run_scheme.yml
  - ${env.REPO_ROOT}/worlds/${env.WORLD}/config/world.yml

fetchables:
  - name: sketch_image
    glob: "${sources.SKETCH_GLOB}"
    location: "${sources.SKETCH_DIR}"
```

Shared configurations, like the class registry, are just files a stage
includes. Every world uses the same ones unless its `world.yml` overrides a key.

### Include merging

`include:` takes one path or a list. A relative path is taken from the
including file's folder; an absolute path is used as is. An include path can
use `${env.*}` references, filled in before the file is read; other `${...}`
references are refused there, because config values are not merged yet. The
merge is a deep merge of mappings, and the including file wins:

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
| `${env.KEY}` | a runtime value (strict: unknown keys fail) | `${env.WORLD}` |
| `${KEY}` | a config value, by bare name if it is unique | `${SKETCH_DIR}` |
| `${section.KEY}` | a config value, by dotted path | `${sources.SKETCH_DIR}` |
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
cfg.get_path("sources.SKETCH_DIR")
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
    location: "${env.DATA_ROOT}/${env.WORLD}/legacy"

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

* **No `os.environ` mutation, one place that reads it.** The same inputs
  resolve the same way from the CLI, a script or a test.
* **No silent defaults for where things go.** World and data root are explicit
  or the run fails.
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
| `tests/test_pipeline.py` | `init_pipeline_config()` end to end with the shared config files; runtime values |
| `tests/test_errors.py` | `fail()`: exception types, chaining, the log record's line |

`pytest` from the repo root runs everything.
