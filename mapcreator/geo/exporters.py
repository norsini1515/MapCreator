"""
Write vector layers to disk.

mapcreator.geo.exporters
"""

from pathlib import Path

import geopandas as gpd

from mapcreator import log

logger = log.getLogger(__name__)

DRIVERS = {".geojson": "GeoJSON", ".shp": "ESRI Shapefile"}


def export_gdf(gdf: gpd.GeoDataFrame, path: Path) -> Path:
    """
    Write `gdf` to `path` (GeoJSON or a shapefile, by extension), creating its
    folder and replacing any file already there. Returns the path written.
    """
    driver = DRIVERS.get(path.suffix.lower())
    if driver is None:
        raise ValueError(f"Unsupported extension {path.suffix!r}: use one of {sorted(DRIVERS)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, driver=driver)
    logger.info(f"Wrote {len(gdf)} features: {path}")
    return path
