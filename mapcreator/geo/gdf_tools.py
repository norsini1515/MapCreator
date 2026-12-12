import pandas as pd
import geopandas as gpd
from typing import List

from mapcreator import log

logger = log.getLogger(__name__)

def to_gdf(polygons, metadata=None, crs="EPSG:3857"):
    metadata = metadata or {}
    df = pd.DataFrame(metadata, index=range(len(polygons)))
    gdf = gpd.GeoDataFrame(df, geometry=polygons, crs=crs)
    gdf["id"] = gdf.index
    return gdf

def dissolve(gdf: gpd.GeoDataFrame, by: str | list[str]) -> gpd.GeoDataFrame:
    """
    Merge the geometries that share a value in `by` into one row each (for
    example provinces into states, states into regions). Other columns keep
    the first row's value.
    """
    return gdf.dissolve(by=by, as_index=False)


def merge_gdfs(gdfs: gpd.GeoDataFrame|List[gpd.GeoDataFrame]) -> gpd.GeoDataFrame:
    """Merge multiple GeoDataFrames into one, ensuring non-empty and consistent CRS."""

    if isinstance(gdfs, gpd.GeoDataFrame):
        gdfs = [gdfs]
    elif not isinstance(gdfs, list):
        raise ValueError("gdfs must be a GeoDataFrame or list of GeoDataFrames.")
    
    valid_gdfs = [gdf for gdf in gdfs if not gdf.empty]
    crs=valid_gdfs[0].crs
    if len(valid_gdfs) < len(gdfs):
        logger.debug(f"Skipped {len(gdfs) - len(valid_gdfs)} empty frame(s) of {len(gdfs)}")

    merged_gdf = gpd.GeoDataFrame(
        pd.concat(valid_gdfs, ignore_index=True),
        crs=crs,
    )

    logger.debug(f"Merged {len(valid_gdfs)} frames: {len(merged_gdf)} features, CRS {crs}, columns {merged_gdf.columns.tolist()}")

    return merged_gdf

