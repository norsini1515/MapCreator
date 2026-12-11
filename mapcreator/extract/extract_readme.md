# extract

The first stage: turn source art into masks and class layers that the rest of
the pipeline can use.

## Subpackages

| Folder    | Input | Output | Status |
|-----------|-------|--------|--------|
| `sketch/` | a hand-drawn outline (pencil or line art, scanned or exported) | a land mask, then polygons and class rasters | working |
| `color/`  | a painted map (e.g. a Wonderdraft export) | masks by color: water, ink, cliff shading, other classes | planned |

They differ in what the image means. In a sketch, lines are coastlines and
everything else is inferred (fill land, find water). In a painted map, color
already says what each pixel is, so extraction is a set of color rules.

## What to know before jumping in

- Extraction is meant to produce two things: the extracted layers and empty
  edit layers on the same world grid, ready to draw into.
- Extraction runs once per new image; later stages read its cached output plus
  the edit layers, so an edit does not require re-extracting.
- Both inputs end in the same place: masks and class layers on the world grid
  (see `geo/`), so later stages don't care which one produced them.

Open work: [TODOS.md, extract](../../TODOS.md#extract).
