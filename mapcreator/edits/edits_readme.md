# edits

Changes layered on top of generated output. Today this is two operations on
class rasters; it grows into the edit-layer system.

## What's here

| File         | Purpose |
|--------------|---------|
| `reclass.py` | `recolor(raster, registry, schema)`: rewrite a class raster's palette from the registry, in place. `paint(raster, polygons, registry, schema, class_name_or_id, output=, overwrite=)`: paint polygons into a class raster as one class |

Both back the `mapc recolor` and `mapc paint` commands, and read only the
world's class registry: to change classes or colors, edit
`definitions/class_registry.yml`. Rasters are written with
`geo.rasters.write_class_raster`, the same writer extract uses.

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

- `paint` and `recolor` are stopgaps, kept simple on purpose: `recolor`
  changes the raster in place, `paint` writes `<name>_edited.tif` unless
  `--overwrite`. Both get reassessed when edit layers are built.

Open work: [TODOS.md, edits](../../TODOS.md#edits).
