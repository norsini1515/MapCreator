"""
mapcreator/geo/rasters.py

Class rasters on disk: single-band, paletted GeoTIFFs of integer class ids.
Every class raster is written through write_class_raster(), so extract and
the edit commands produce the same format and colors.

mapcreator.geo.rasters
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import rasterio

from mapcreator import log

logger = log.getLogger(__name__)

RGB = tuple[int, int, int]


def hex_to_rgb(hex_color: str) -> RGB:
    """'#8BBBEB' (or '#abc') -> (139, 187, 235)."""
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 3:
        hex_color = "".join(ch * 2 for ch in hex_color)
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    return (r, g, b)


def palette(colors: Mapping[int, str]) -> dict[int, RGB]:
    """A GeoTIFF colormap from class id -> hex color (ids 0-255 only)."""
    return {int(cid): hex_to_rgb(color) for cid, color in colors.items() if 0 <= int(cid) <= 255}


def value_counts(array: np.ndarray) -> dict[int, int]:
    """How many pixels hold each class id."""
    values, counts = np.unique(array, return_counts=True)
    return dict(zip(values.tolist(), counts.tolist()))


def write_class_raster(
    path: Path,
    array: np.ndarray,
    *,
    crs: str,
    transform: rasterio.Affine,
    colors: Mapping[int, str],
) -> Path:
    """
    Write `array` (class ids, uint8) as a paletted GeoTIFF at `path`, creating
    its folder and replacing any file there. `colors` maps id -> hex color.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "width": array.shape[1],
        "height": array.shape[0],
        "count": 1,
        "dtype": "uint8",
        "crs": crs,
        "transform": transform,
        "compress": "deflate",
        "photometric": "palette",
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype("uint8"), 1)
        dst.write_colormap(1, palette(colors))
    logger.debug(f"{path.name} values: {value_counts(array)}")
    logger.info(f"Wrote class raster: {path}")
    return path


def read_class_raster(path: Path) -> tuple[np.ndarray, dict]:
    """A class raster's ids and its rasterio profile (crs, transform, ...)."""
    with rasterio.open(path) as src:
        return src.read(1), src.profile.copy()
