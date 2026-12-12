"""
mapcreator/geo/rasters.py

Raster creation and initialization from vector data.
This module handles rasterization of land/water masks and initialization
of paintable class rasters (terrain, climate) based on the land mask.

"""

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from typing import Dict, Tuple
from rasterio.features import rasterize
from pathlib import Path
import geopandas as gpd

#package imports
from mapcreator import log

logger = log.getLogger(__name__)

def _transform_from_extent(width: int, height: int, extent: dict):
    """Build an affine transform from extent bounds and array shape.

    extent: dict with keys xmin, ymin, xmax, ymax (map coordinates)
    """
    return from_bounds(
        extent["xmin"], extent["ymin"],
        extent["xmax"], extent["ymax"],
        width, height,
    )

def _class_id_raster(
    gdf: gpd.GeoDataFrame,
    *,
    width: int,
    height: int,
    extent: dict,
    class_col: str,
    class_to_id: Dict[str, int],
    dtype: str = "uint8",
):
    """Rasterize GDF once into integer class ids.

    Each geometry's class name (class_col) is matched to an id, ignoring case
    and surrounding spaces. A name with no id is burned as 0, with a warning.
    """
    if gdf is None or gdf.empty:
        return np.zeros((height, width), dtype=dtype)
    # normalize mapping keys to handle case/spacing
    _map = {str(k).strip().lower(): int(v) for k, v in class_to_id.items()}
    
    logger.debug(f"Rasterizing {len(gdf)} geometries with class mapping: {_map}")
    names = {str(c).strip().lower() for c in gdf[class_col]}
    unmatched = sorted(names - set(_map))
    if unmatched:
        logger.warn(f"Class name(s) with no id, burned as 0: {unmatched} (known: {sorted(_map)})")

    shapes = (
        (geom, _map.get(str(cls).strip().lower(), 0))
        for geom, cls in zip(gdf.geometry, gdf[class_col])
        if geom is not None and not geom.is_empty
    )
    transform = _transform_from_extent(width, height, extent)

    return rasterize(
        shapes=shapes,
        out_shape=(height, width),
        fill=0,
        transform=transform,
        dtype=dtype,
        all_touched=False,
    )

def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 3:
        hex_color = "".join(ch * 2 for ch in hex_color)
    r, g, b = (int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    return (r, g, b)

def _write_colormapped(path: Path, array: np.ndarray, *, crs, transform, colormap: Dict[int, str] | None, dtype="uint8"):
    profile = {
        "driver": "GTiff",
        "width": array.shape[1],
        "height": array.shape[0],
        "count": 1,
        "dtype": dtype,
        "crs": crs,
        "transform": transform,
        "compress": "deflate",
        "photometric": "palette",
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array, 1)
        if colormap:
            # keys may come as str from YAML; coerce to int
            cmap = {int(k): _hex_to_rgb(v) for k, v in colormap.items()}
            dst.write_colormap(1, cmap)

 #-- HIGH-LEVEL RASTER CREATION --#

def build_class_raster(
    vector_gdf: gpd.GeoDataFrame,
    out_path: Path | None,
    *,
    width: int,
    height: int,
    extent: dict,
    crs,
    class_mapping: Dict[str, int],
    color_mapping: Dict[int, str] | None = None,
    section: str | None = None,
    class_col: str = "class",
    dtype: str = "uint8",
) -> Path | None:
    """Rasterize a single class mapping into one colormapped GeoTIFF.

    Parameters
    ----------
    vector_gdf
        GeoDataFrame containing the geometries and a class column.
    out_path
        The GeoTIFF to write (its folder is created). None rasterizes and
        logs the value counts without writing.
    width, height
        Raster dimensions in pixels.
    extent
        Dict with keys ``xmin``, ``ymin``, ``xmax``, ``ymax`` describing the
        spatial bounds of the raster in the target CRS.
    crs
        Coordinate reference system for the output raster (anything
        rasterio understands).
    class_mapping
        Mapping from class label (as stored in ``class_col``) to integer id
        to burn into the raster.
    color_mapping
        Optional mapping from integer id to hex color (e.g. ``{"1": "#FF00FF"}``).
        If provided, it is written as a palette colormap on the output.
    section
        Optional human-readable name for logging (for example ``"base"``,
        ``"terrain"``, ``"climate"``).
    class_col
        Column in ``vector_gdf`` holding class labels to be mapped to
        integer ids.
    dtype
        Numpy dtype for the raster, default ``"uint8"``.

    Returns
    -------
    Path | None
        The raster written, or None when out_path is None.
    """
    transform = _transform_from_extent(width, height, extent)
    
    label = section or "<unnamed>"
    logger.setting_config("Using class mapping for section '%s':" % label)
    logger.setting_config(f"  classes: {class_mapping}")
    logger.setting_config(f"  colors: {color_mapping}")

    # Build raster for this section
    arr = _class_id_raster(
        vector_gdf,
        width=width,
        height=height,
        extent=extent,
        class_col=class_col,
        class_to_id=class_mapping,
        dtype=dtype,
    )
    try:
        vals, counts = np.unique(arr, return_counts=True)
        logger.debug(f"{label} raster values: {dict(zip(vals.tolist(), counts.tolist()))}")
    except Exception:
        pass

    if out_path is None:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_colormapped(out_path, arr, crs=crs, transform=transform, colormap=color_mapping, dtype=dtype)
    logger.info(f"Wrote {label} class raster: {out_path}")
    return out_path
