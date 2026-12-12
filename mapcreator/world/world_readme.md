# world

Everything about worlds as things on disk: which worlds this checkout knows,
which one a command runs on, and keeping each world's own settings in step
with the repo's template. It does not process maps; it gets a run to the point
where processing can start.

Three jobs, one module each:

| Job | Module | Reads / writes |
|-----|--------|----------------|
| Know the worlds, pick one | `registry.py` | `config/worlds.yml` |
| Keep a world's settings up to date, check them | `settings.py` | `config/world_template/` -> `<world>/config/` |
| Set up or update a world (`mapc initialize`) | `initialize.py` | both, then builds a run |

`registry.py` and `settings.py` don't know about each other.
`initialize.py` is the only place they meet, and `cli/app.start_run` is the
only place a normal command touches this package.

## Concepts

**A world is a folder.** Everything about it lives under its root: its
settings, its source art, its edits, what the pipeline generates, its logs.
The repo holds no world data.

```
<world>/
  config/
    definitions/   class_registry.yml, class_run_scheme.yml   (what things are)
    settings/      directories.yml, run.yml, world.yml, tuning.yml   (how this world is set up)
  sources/
    sketches/      hand-drawn sketches
    wonderdraft/   Wonderdraft exports
  edits/           your hand edits; outlines/<sketch>_outline.png replaces tracing
  generated/       pipeline output
  logs/<command>/  one log per run
```

`config/` is fixed by convention: something has to find the settings before
any layout is read. Everything else comes from the world's own
`directories.yml`, so a world can rearrange its folders.

**The template is what a world starts from.** `config/world_template/` in the
repo has the same `definitions/` and `settings/` folders. `mapc initialize`
copies it into a world, and later adds whatever new keys it has gained.

**Runs read only the world.** A stage file lists the world files it uses. The
template is never merged in at run time, so a world's behavior changes only
when its own files change.

## The worlds file

```yaml
# mapcreator/config/worlds.yml
MAP_DATA: "C:/.../map_data"        # where `mapc initialize <name>` creates new worlds
CURRENT: Ettrial                   # the default world; `mapc use <name>` sets it
worlds:
  Ettrial: "C:/.../map_data/Ettrial"
  Sandbox: Sandbox                 # relative paths are under MAP_DATA
```

It is committed, like a list of save files: on another machine, edit the
paths. `load_registry()` reads it into a `WorldRegistry`:

```python
registry = load_registry()
registry.map_data           # Path | None
registry.current            # "Ettrial" | None
registry.worlds             # {"Ettrial": Path(...), "Sandbox": Path(...)}
registry.find("ettrial")    # World("Ettrial", Path(...)), any case; None if unknown
registry.get("nope")        # fails, listing the known worlds
```

A `World` is just a registered name and its folder (`world.root`,
`world.config_dir`).

## Choosing a world for a command

```
--world <name>  ->  MAPC_WORLD  ->  CURRENT  ->  none
```

`resolve_world(name)` walks that list and returns a `World`, or `None` when
nothing names one. A name that is given but isn't registered fails and lists
the known worlds. `MAPC_WORLD` is for a working session
(`$env:MAPC_WORLD = "Ettrial"` in PowerShell). `mapc use` can't set it,
because a program can't change its shell's environment, so it writes
`CURRENT` instead.

## How a command gets from `mapc extract-all` to its settings

`cli/app.start_run(stage, process, world=...)`:

1. `resolve_world(world)` gives the world's folder.
2. `sync_world_settings(stage, world_root, world_name)` brings **the world
   files the stage lists** up to date, the way initialize would, but only for
   those files:
   - it asks the parser which files the stage reads (`included_files`, which
     follows includes without resolving values);
   - a listed world file that doesn't exist is copied from the template;
   - a listed file missing template keys gets them (values and comments kept);
   - keys the world has that the template doesn't are left alone.

   It returns one line per change. They can't be logged yet (logging starts
   in the next step), so `start_run` logs them as warnings once it has.
3. `init_pipeline_config(stage, world_root=..., validate=check_world_settings, missing_hint=...)`:
   1. The parser reads the stage file, with `WORLD_ROOT` handed in under
      everything else, and follows its `include:` list into `<world>/config/...`.
   2. `check_world_settings(cfg)` looks at `cfg.sources` (every file the
      parser read), maps each world file back to its template file
      (`template_for`), and fails if the resolved config still lacks a key
      those templates have. After step 2 that only happens when the inputs
      file sets its own `WORLD_ROOT` (no world was chosen, so nothing synced).
   3. Only then: folders are built, logging starts, input files are found.
4. The sync warnings are logged.

So a world that missed a template update keeps working: the run adds what's
missing to the files it uses and says so.

## `mapc initialize <name>`

`initialize_world(name, path=None, dry_run=False)`:

| Step | What happens | Code |
|------|--------------|------|
| 1 | Find the registered spelling of `name`, if known | `load_registry().find` |
| 2 | Pick the folder: registered, else `--path`, else `<MAP_DATA>/<name>` | `new_world_root` |
| 3 | Plan every file; nothing written | `plan_world_settings` |
| | *dry run stops here and returns the report* | |
| 4 | Write the files that are new, gained keys, or moved | `write_world_settings` |
| 5 | Add the world to `worlds.yml` (no-op if already there) | `register_world` |
| 6 | Build a normal run on the `initialize` stage: same checks as any command, then folders and a log in `<world>/logs/initialize/` | `init_pipeline_config` |
| 7 | Check the definitions against what the code expects | `check_definitions` |
| 8 | Log the report; fail if step 7 found problems | `InitReport.lines` |

Running it again changes nothing. Run it after pulling repo changes that add
settings, or to move a world's files into the current layout.

### The plan: `SettingsFile`

One per template file, made by `plan_world_settings(config_dir, name)`:

| Field | Meaning |
|-------|---------|
| `relative` | its place in the template and the world, e.g. `settings/tuning.yml` |
| `target` | the world's file |
| `created` | the world doesn't have it: copy the template |
| `added` | dotted keys copied in from the template |
| `extra` | dotted keys the world has that the template doesn't (kept) |
| `moved_from` | an older flat `<world>/config/<name>` it replaces |
| `document` | the edited YAML, ready to write |
| `changed` | any of created / added / moved: will be written |

### The result: `InitReport`

```python
report = initialize_world("Ettrial", dry_run=True)
report.world        # World: registered name and folder
report.files        # list[SettingsFile], one per template file
report.created / report.updated / report.moved / report.changed
report.pipeline     # the PipelineConfig of step 6 (None on a dry run)
report.problems     # definition problems from step 7
report.lines()      # the human-readable report, one fact per line
```

`mapc initialize --dry-run` prints `report.lines()`; a real run logs them.

### Filling rules

For a world file that already exists, `fill_missing(world_doc, template_doc)`:

- adds every key the world lacks, at any depth;
- **never changes a value the world set**;
- treats lists as values: never merged (this is why new `dirs` entries in an
  existing section don't reach old worlds; see TODOS);
- places a new key after the keys that precede it in the template, with the
  template's comment, keeping blank lines between sections;
- leaves keys the template doesn't have, and reports them as `extra`.

New files are copied byte for byte, except `world.yml`, which gets the
world's name. Edits go through `ruamel.yaml`, so your comments survive.

**Files in the older flat layout** (`<world>/config/tuning.yml`) are read,
filled, written to their place (`config/settings/tuning.yml`), and the old
file is removed. The report lists them as moved.

### Definition checks

`check_definitions(cfg)` returns problems, not exceptions:

- the class registry and run scheme must build and agree (every id the run
  scheme names exists in that schema);
- every class role the repo's registry uses in a schema (for example
  `mountain` in `terrain`) must still exist in the world's: the code finds
  classes by role.

A world can recolor, rename and add classes freely.

## Function guide

**registry.py**

| Function | Does |
|----------|------|
| `load_registry(path=None)` | read `worlds.yml` (or another file) into a `WorldRegistry` |
| `resolve_world(name=None)` | the command's world: `--world`, `MAPC_WORLD`, `CURRENT` |
| `register_world(name, root)` | add a world; same folder twice is fine, a different one fails |
| `set_current(name)` | write `CURRENT` (registered spelling) |
| `new_world_root(name, path)` | where initialize puts a world |
| `selected_world_name(name)` | the name from `--world` or `MAPC_WORLD`, and which it was |
| `worlds_file`, `load_document`, `save_document`, `yaml_round_trip` | file plumbing; comments kept |

**settings.py**

| Function | Does |
|----------|------|
| `template_files()` | every template file, definitions then settings |
| `world_file(config_dir, template)` / `template_for(path, world_root)` | map between a template file and a world's file |
| `plan_world_settings(config_dir, name)` / `write_world_settings(plans)` | plan, then write |
| `fill_missing`, `extra_keys` | the merge and its report |
| `template_keys(files)`, `required_keys(sources, world_root)`, `mapping_keys(data)` | dotted key sets |
| `sync_world_settings(stage, world_root, name)` | before a run: copy missing files, add missing keys, for the stage's files only |
| `plan_settings_file(template, config_dir, name)`, `change_note(plan)` | plan one file; describe the change in a line |
| `check_world_settings(cfg)` | the run check (passed as `validate=`), a safety net after the sync |
| `check_definitions(cfg)` | the definition checks |
| `insert_key`, `copy_key_comment`, blank-line helpers | keep a filled file readable |

**initialize.py**: `initialize_world(...)` and `InitReport`.

## Recipes

- **New world:** `mapc initialize Name` (add `--path` to put it outside
  `MAP_DATA`), drop art in `sources/sketches/`, `mapc use Name`.
- **New setting:** add it to the right template file. The next run of a
  stage that lists that file adds it to the world, with a warning;
  `mapc initialize <world>` adds it everywhere at once.
- **New template file:** add it under `definitions/` or `settings/`, list it
  in the stages that use it, then `mapc initialize` each world.
- **Another machine:** edit the paths in `worlds.yml`.
- **After a pull:** `mapc initialize <world> --dry-run` shows what's new.

## What to know before jumping in

- Tests point the worlds file at a temporary one by monkeypatching
  `registry.WORLDS_FILE`; every function reads it at call time for that
  reason.
- A local inputs file that includes a stage and sets `WORLD_ROOT` wins over
  the chosen world; the run check still applies to whatever world files it read.
- A world file that no stage lists is never read, and never checked.
- Nothing here ever deletes a key. A key the template drops shows up among a
  world's `extra` keys.

Open work: [TODOS.md, world](../../TODOS.md#world).
