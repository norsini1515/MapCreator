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
worlds/         one folder per world: config, edits (tracked), generated, logs (ignored)
tests/          pytest suite for the configuration layer
docs/           reference material (Koppen climate notes)
pyproject.toml  package metadata and the `mapc` command
```

Each folder in the package has a `<folder>_readme.md` explaining what is there
and what to know before working in it.

## Getting started

```
pip install -e .[dev]
MAPCREATOR_WORLD=ettrial
MAPCREATOR_DATA_ROOT=<folder holding your source art>
mapc --help
mapc extract-all
pytest
```

Source images are not stored in the repo. They live under
`MAPCREATOR_DATA_ROOT` (for Ettrial's sketch:
`<data root>/ettrial/legacy/baseland_*.jpg`), and each stage finds the newest
match. Outputs go to `worlds/<world>/generated/`, run logs to
`worlds/<world>/logs/<command>/`, one file per run.

Settings are YAML: shared defaults in `mapcreator/config/shared/`, one inputs
file per command group in `mapcreator/config/stages/`, and world overrides in
`worlds/<world>/config/world.yml`. See `mapcreator/environ/environ_readme.md`.

## Status

Version 1.2 is a rebuild. The hand-drawn (sketch) extraction pipeline works
end to end. Color extraction for painted maps (Wonderdraft), the heightmap
stage and the parameter tuner are next; their folders exist as placeholders.
The previous version, with the Qt editor, is kept on the
`archive/v0.1.3-qt` branch and the `v0.1.3-archive` tag.
