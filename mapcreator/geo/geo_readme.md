# geo

The world grid and geodata I/O, shared by every stage.

## What's here

| File            | Purpose |
|-----------------|---------|
| `transform.py`  | pixel-to-world affine transforms: `pixel_affine`, `affine_from_meta(cfg)`, `apply_affine_to_gdf` |
| `rasters.py`    | rasterize classed polygons into colormapped GeoTIFFs: `build_class_raster`, `make_class_rasters` |
| `gdf_tools.py`  | GeoDataFrame helpers: `to_gdf`, `dissolve_class`, `merge_gdfs` |
| `exporters.py`  | write GeoDataFrames to GeoJSON: `export_gdf`, `export_gdfs` |

## The world grid

Every layer, generated or edited, lives in one set of world coordinates. The
`grid` settings set the extent (`XMIN`, `YMIN`, `XMAX`, `YMAX`) and `CRS`; an
image's pixels map onto that extent through the affine from `affine_from_meta`.
This is what lets an edit made in QGIS line up with a re-export at a different
image size.

## What to know before jumping in

- Class rasters are integer IDs with an embedded colormap from the class
  registry, so they open colored in QGIS.
- `rasters._hex_to_rgb` is used by `edits/reclass.py`; it should be public.
- Ettrial's `world.yml` uses an extent of 0 to 3800; the default CRS is
  EPSG:3857 as a stand-in planar CRS, since the world has no real projection.
