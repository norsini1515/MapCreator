# vectorize

Binary masks into polygons, keeping nesting: an island in a lake in a
continent comes out as the right shells and holes.

## What's here

| File            | Purpose |
|-----------------|---------|
| `contours.py`   | `extract_contour_tree(mask)`: OpenCV contours with the full hierarchy, as a `ContourTree` (contours, parents, depths, children); diagnostics and a debug plot |
| `polygonize.py` | `assemble_polygons(tree, ...)`, `build_polygons_from_tree`, `compute_extent_polygon` (the ocean: extent minus land and inland water), `extract_polygons_from_binary` (mask to even/odd polygons), `polygons_to_gdf` |

## How nesting works

Contour depth alternates with each nesting level. Even depths are shells of
one kind (land), odd depths the other (water inside land). Each shell takes its
immediate opposite-parity children as holes. Invalid geometry is repaired with
`buffer(0)`, multiparts are split, and pieces under `MIN_AREA` are dropped.

## What to know before jumping in

- Thresholds come from the run's config (`vectorize.MIN_AREA`,
  `vectorize.MIN_POINTS`); the module constants `MIN_AREA` and `MIN_POINTS` are
  only fallbacks for calls outside a run.
- `polygonize.py` imports `contours._cnt_coords`; it should be public.
- This is useful beyond sketches: any mask from `extract/color/` can come
  through here when a stage needs vectors.
