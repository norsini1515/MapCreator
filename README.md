# MapCreator

Tools for turning maps of a fictional world into GIS data: masks, polygons,
class rasters and, next, an elevation model. The first world is **Ettrial**.

The long-term goal is a world you can build on in layers: terrain first, then
climate, biomes, provinces, trade goods and people, ending in exports such as
an EU4 mod.

## How it works

Two ideas shape the code:

- **Derive first, edit second.** Each layer starts as a draft computed from the
  source art and the layers before it. You only correct what looks wrong; you
  don't paint every layer from blank.
- **Edits are their own layers.** Corrections live in separate edit layers on
  top of generated ones, so re-running a stage never wipes them.

```
source art ──► extract ──► masks / class layers ─┐
                                                  ├─► resolved layers ──► terrain ──► climate ──► ...
                                 edit layers ─────┘
```

## Repo layout

```
mapcreator/     the Python package (see mapcreator/mapcreator_readme.md)
tests/          pytest suite for the configuration layer
docs/           reference material (Koppen climate notes)
pyproject.toml  package metadata and the `mapc` command
```

Each folder in the package has a `<folder>_readme.md` explaining what is there
and what to know before working in it.

## Getting started

```
pip install -e .[dev]
mapc initialize Ettrial       # set up a world (or bring its settings up to date)
mapc use Ettrial              # the default world for later commands
mapc extract-all
pytest
```

World data lives outside the repo, in one folder per world. The known worlds,
and where new ones go (`MAP_DATA`), are in `mapcreator/config/worlds.yml`;
`mapc worlds` lists them. A world's folder:

```
<world>/
  config/      every setting the world runs with (copied from the repo by `mapc initialize`)
  sources/     source art (Ettrial's sketch: baseland_*.jpg, newest by date wins)
  edits/       your hand edits (outlines/: fixed outlines, used in place of tracing)
  generated/   pipeline output
  logs/        run logs, one folder per command, one file per run
```

Settings are YAML. The repo holds the files every world starts from
(`mapcreator/config/world_template/`) and one inputs file per command group
(`config/stages/`), which lists the world files it uses. Each world holds its
own copy, and runs read only that. See
`mapcreator/config/config_readme.md` and `mapcreator/world/world_readme.md`.

Open work is tracked in `TODOS.md`.

## Status

Version 1.2 is a rebuild. The hand-drawn (sketch) extraction pipeline works
end to end. Color extraction for painted maps (Wonderdraft), the heightmap
stage and the parameter tuner are next; their folders exist as placeholders.
The previous version, with the Qt editor, is kept on the
`archive/v0.1.3-qt` branch and the `v0.1.3-archive` tag.
