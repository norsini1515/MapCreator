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

def dissolve_class(gdf: gpd.GeoDataFrame, class_col:str="class"):
    '''class_col: column name to dissolve by'''
    return gdf.dissolve(by=class_col, as_index=False)

def _ensure_crs(gdf, crs):
    if gdf.crs is None:
        raise ValueError("merged_gdf.crs is None; set it before rasterizing.")
    if str(gdf.crs) != str(crs):
        # safer to reproject than fail
        return gdf.to_crs(crs)
    return gdf

def merge_gdfs(gdfs: gpd.GeoDataFrame|List[gpd.GeoDataFrame], 
               plot_column: str | None = None,
            ) -> gpd.GeoDataFrame:
    """Merge multiple GeoDataFrames into one, ensuring non-empty and consistent CRS.

    plot_column : plot the merged frame by this column with matplotlib (needs
                  a display); None (default) plots nothing.
    """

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

    if plot_column is not None:
        from matplotlib import pyplot as plt
        if plot_column not in merged_gdf.columns:
            logger.warn(f"plot_column '{plot_column}' not in columns; using '{merged_gdf.columns[0]}'.")
            plot_column = merged_gdf.columns[0]
        merged_gdf.plot(column=plot_column, legend=True)
        plt.show()

    return merged_gdf

