from pathlib import Path

from mapcreator import log
import geopandas as gpd
import datetime

logger = log.getLogger(__name__)

def export_gdf(gdf: gpd.GeoDataFrame, path: Path, add_time_stamp: bool = False) -> Path:
    """Write `gdf` as GeoJSON or a shapefile (by extension) and return the path written."""
    if add_time_stamp:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        path = path.with_name(f"{path.stem}_{timestamp}{path.suffix}")
    
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    driver = "GeoJSON" if ext == ".geojson" else "ESRI Shapefile" if ext == ".shp" else None
    
    if not driver:
        raise ValueError(f"Unsupported extension: {ext}")
    gdf.to_file(path, driver=driver)
    logger.debug(f"Wrote {len(gdf)} features to {path} ({driver})")
    return path

def export_gdfs(gdf_dict: dict[str, gpd.GeoDataFrame], out_dir: Path, add_time_stamp: bool = False) -> list[Path]:
    """Write each frame as <out_dir>/<name>.geojson; return the paths written."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    
    return [
        export_gdf(gdf, out_dir / f"{name}.geojson", add_time_stamp=add_time_stamp)
        for name, gdf in gdf_dict.items()
    ]

if __name__ == "__main__":
    print(datetime.datetime.now().strftime("%m%d%Y_%H%M"))