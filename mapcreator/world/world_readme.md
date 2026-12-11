# world

Worlds: which ones this checkout knows, choosing one for a run, and keeping
each world's own settings in step with the repo's defaults.

## What's here

| File            | What it does |
|-----------------|--------------|
| `registry.py`   | the worlds file (`config/worlds.yml`): find, register, choose, set the default world |
| `settings.py`   | fill a world's `config/` from the repo's files; the key list runs check; definition checks |
| `initialize.py` | `initialize_world()`, behind `mapc initialize` |

## The worlds file

```yaml
# mapcreator/config/worlds.yml
MAP_DATA: "C:/.../map_data"        # where `mapc initialize <name>` creates new worlds
CURRENT: Ettrial                   # the default world; `mapc use <name>` sets it
worlds:
  Ettrial: "C:/.../map_data/Ettrial"
  Sandbox: Sandbox                 # relative paths are under MAP_DATA
```

It is committed, like a list of save files: on another machine, edit the paths.
A run's world is, in order:

1. `--world <name>` on the command
2. the `MAPC_WORLD` environment variable (for a working session:
   `$env:MAPC_WORLD = "Ettrial"` in PowerShell)
3. `CURRENT`

Names match without regard to case. A name that isn't registered fails and
lists the known ones.

## A world's settings

Each world holds every setting it runs with, in `<world>/config/`: the repo's
definitions (`config/global/`) and defaults (`config/defaults/`), copied in by
`mapc initialize`. Runs read only these; the repo's files are never merged in
at run time. So a world's behavior changes only when its own files change.

`mapc initialize <name>` on a world that already has files adds only the keys
a file lacks (at any depth, in the default's order, with the default's
comment). It never changes a value the world set, never merges lists, and
keeps keys the world added itself (reported as "not in the defaults"). Run it
after pulling new defaults; running it twice changes nothing the second time.

A run checks that the world has every key the repo's files define, and fails
before writing anything if one is missing, naming it and pointing at
`mapc initialize`.

## What to know before jumping in

- Files are edited with ruamel.yaml so comments and key order survive. New
  files are copied as is, except `world.yml`, which gets the world's name.
- The world's settings folder is fixed at `<world>/config/`: something has to
  find the settings before any layout is read.
- Definitions are checked against what the code expects: the registry and run
  scheme must agree, and every class role the repo's registry uses in a
  schema must still exist in the world's (the code finds classes by role).
- A key the repo's defaults drop stays in a world's file and shows up among
  the keys "not in the defaults". Nothing is ever deleted.

Open work: [TODOS.md, world](../../TODOS.md#world).
