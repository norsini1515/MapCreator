"""
mapcreator/edits/reclass.py

Change existing class rasters: rewrite their palette, or paint polygons into
them as a class. Both read the world's class registry; there is no other
source of class names, ids or colors.

These are stopgaps until edit layers exist (see TODOS.md, edits): paint writes
a new raster unless told to overwrite.

mapcreator.edits.reclass
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize

from mapcreator import log
from mapcreator.config.models import ClassRegistry
from mapcreator.geo.rasters import read_class_raster, value_counts, write_class_raster

logger = log.getLogger(__name__)


def recolor(raster_path: Path, registry: ClassRegistry, schema: str) -> Path:
    """Rewrite `raster_path`'s palette from the registry's colors for `schema` (in place)."""
    array, profile = read_class_raster(raster_path)
    logger.process_step(f"Recoloring {raster_path.name} with the {schema} colors")
    return write_class_raster(
        raster_path, array, crs=profile["crs"], transform=profile["transform"], colors=registry.colors(schema)
    )


def edited_path(raster_path: Path, output: Path | None, overwrite: bool) -> Path:
    """Where paint writes: the raster itself with overwrite, else `output`, else <name>_edited.tif beside it."""
    if overwrite:
        return raster_path
    return output if output is not None else raster_path.with_name(raster_path.stem + "_edited.tif")


def paint(
    raster_path: Path,
    polygons_path: Path,
    registry: ClassRegistry,
    schema: str,
    class_name_or_id: str | int,
    *,
    output: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """
    Paint every polygon in `polygons_path` (GeoJSON or shapefile) into the
    class raster as one class, named or numbered in the registry's `schema`
    ("Mountain" or 10). Pixels whose centre falls inside a polygon change.
    Writes to edited_path() and returns it.
    """
    class_id = registry.class_id(schema, class_name_or_id)
    array, profile = read_class_raster(raster_path)

    gdf = gpd.read_file(polygons_path)
    if gdf.empty:
        raise ValueError(f"No geometries in {polygons_path}")
    if profile["crs"] is not None and gdf.crs != profile["crs"]:
        gdf = gdf.to_crs(profile["crs"])
    shapes = [(geom, 1) for geom in gdf.geometry if geom is not None and not geom.is_empty]

    logger.process_step(f"Painting {len(shapes)} polygon(s) from {polygons_path.name} into {raster_path.name} as {class_id}")
    inside = rasterize(shapes, out_shape=array.shape, transform=profile["transform"], fill=0, dtype="uint8").astype(bool)
    before = value_counts(array)
    array = np.where(inside, class_id, array).astype(np.uint8)
    logger.debug(f"Values before: {before}, after: {value_counts(array)}")

    return write_class_raster(
        edited_path(raster_path, output, overwrite),
        array,
        crs=profile["crs"],
        transform=profile["transform"],
        colors=registry.colors(schema),
    )
