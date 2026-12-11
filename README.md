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
mapc --help
mapc extract-all
pytest
```

World data lives outside the repo, in one folder per world. Set its path once,
as `WORLD_ROOT` in `mapcreator/config/world_root.yml`. Under it:

```
<WORLD_ROOT>/
  config/      the world's own settings (world.yml, tuning.yml, ...)
  sources/     source art (Ettrial's sketch: baseland_*.jpg, newest by date wins)
  edits/       edit layers
  generated/   pipeline output
  logs/        run logs, one folder per command, one file per run
```

Settings are YAML: definitions every world uses in `mapcreator/config/global/`,
defaults in `mapcreator/config/defaults/`, the world's own settings in
`<WORLD_ROOT>/config/`, and one inputs file per command group in
`mapcreator/config/stages/`. See `mapcreator/config/config_readme.md`.

Open work is tracked in `TODOS.md`.

## Status

Version 1.2 is a rebuild. The hand-drawn (sketch) extraction pipeline works
end to end. Color extraction for painted maps (Wonderdraft), the heightmap
stage and the parameter tuner are next; their folders exist as placeholders.
The previous version, with the Qt editor, is kept on the
`archive/v0.1.3-qt` branch and the `v0.1.3-archive` tag.
