# environ/directory_management

A world's directory layout. Split in two on purpose:

* **`DirectoryConfig`** (`directory_config.py`) is the layout as a resolved,
  typed object. Building one validates everything and resolves every path, and
  **never touches the filesystem**.
* **`builder.py`** makes the disk match a `DirectoryConfig`. It is the only
  code in the package that writes to disk.

```python
dirs = p.dirs                               # built for you by init_pipeline_config()
dirs.world.generated                        # Path: <WORLD_ROOT>/generated
dirs.world.logdir                           # Path: <WORLD_ROOT>/logs/<process>
dirs.sources.sketches                       # Path: <WORLD_ROOT>/sources/sketches
dirs.resolve("${dirs.world.edits}/cliffs.geojson")
dirs.build_directories(dry_run=True)        # report what would be made
```

## The layout file

The layout is YAML, in the `dirs` section of the world's
`config/settings/directories.yml` (copied from
`mapcreator/config/world_template/settings/directories.yml`). `WORLD_ROOT` is
the chosen world's folder:

```yaml
dirs:
  world:
    - {name: root,      dir: "${WORLD_ROOT}"}
    - {name: config,    parent: root, dir: config}
    - {name: sources,   parent: root, dir: sources}
    - {name: edits,     parent: root, dir: edits}
    - {name: generated, parent: root, dir: generated}
    - {name: logs,      parent: root, dir: logs}
    - {name: logdir,    parent: logs, dir: "${env.PROCESS}"}

  sources:
    - {name: root,        dir: "${world.sources}"}       # the same folder as dirs.world.sources
    - {name: sketches,    parent: root, dir: sketches}
    - {name: wonderdraft, parent: root, dir: wonderdraft}
```

A section becomes `dirs.<section>`. Use one when a folder grows its own
subfolders; the rest stay in `world`.

* **No `parent`**: the section's root. Each section has exactly one. Its `dir`
  is an absolute path, or a folder of an **earlier** section written as
  `${section.name}` (or `${dirs.section.name}`), optionally followed by more
  path (`"${world.sources}/art"`). That is how a section hangs off another
  without repeating its path. Sections are built in file order, and a root
  can't name its own section (use `parent:` there).
* **With a `parent`**: `dir` is one folder name, and the parent must be in the
  same section. Paths are built parents first; a cycle is an error.
* **`name`** becomes the attribute (`dirs.world.generated`), so it must be an
  identifier and unique within its section. Repeating a name in a world or
  stage file replaces that entry in place, which is how a world can move one
  folder without copying the rest.
* Allowed keys are `name`, `dir` and `parent`; anything else is an error.

Source art sits under `sources/`, one folder per kind; a stage finds its
files there through fetchables (`location: "${dirs.sources.sketches}"`).

## Building it on disk

```python
dirs.build_directories()                # make what's missing, return the changes
dirs.build_directories(dry_run=True)    # report, change nothing
```

* **Idempotent.** A new world and an existing one go through the same steps;
  a re-run returns an empty list.
* **Parents first.** A root also gets any missing folders above it.
* **Shared folders once.** A section root that is another section's folder
  (`sources.root` and `world.sources`) is made and reported once.
* **Collects failures.** A path that exists but is not a folder, or one that
  can't be created, is collected; its children are skipped, the rest are built,
  and every failure is raised together as `DirectoryBuildError`.

## Design decisions

* **Model and disk are separate.** `DirectoryConfig` can be built anywhere (a
  test, a dry run) because it only computes paths.
* **The layout is declared, not coded.** Folder names live in YAML, so the
  code and the disk can't drift apart.
* **One layout, every world.** Every path is built from `WORLD_ROOT`, so
  pointing it at another world's folder gives the identical tree.
