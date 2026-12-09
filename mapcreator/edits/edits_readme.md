# edits

Changes layered on top of generated output. Today this is two operations on
class rasters; it grows into the edit-layer system.

## What's here

| File         | Purpose |
|--------------|---------|
| `reclass.py` | `apply_palette_from_yaml(raster, config, section)`: rewrite a class raster's colormap in place. `burn_polygons_into_class_raster(raster, polygons, label, ...)`: burn polygons into a class raster as a class label or ID. `palette_config_from_registry(registry)`: the class registry in the `classes`/`colors` shape both read |

Both back the `mapc recolor` and `mapc paint` commands.

## Where this is going

Edit layers stay separate from generated layers, and a stage reads
generated + edits:

- **Area edits** are tri-state rasters: +1 force on, -1 force off, 0 leave the
  extraction alone. Two-state edits can't delete a false feature.
- **Line edits** are vectors drawn in QGIS: `edit_cliff` with a high-side
  attribute, `edit_river` drawn source to mouth.
- **Edits are tied to the world grid**, not image pixels, so they survive a
  re-export at a different size.
- Edit files live in `<WORLD_ROOT>/edits/`, with the rest of the world's data.

## What to know before jumping in

- `paint` and `recolor` change the raster in place (or write `_edited.tif`).
  That is the opposite of the edit-layer model, so expect them to be rebuilt
  on top of it.
- `reclass.py` imports `geo.rasters._hex_to_rgb`; it should be public.
