"""
recolor and paint: both read the class registry only.

tests/test_reclass.py
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from affine import Affine
from shapely.geometry import box

from mapcreator.config.models import build_class_registry
from mapcreator.edits.reclass import edited_path, paint, recolor
from mapcreator.geo.rasters import read_class_raster, write_class_raster

REGISTRY = build_class_registry({"classes": {"terrain": {"defines": {
    -1: {"name": "Default", "color": "#f5f2f2"},
    0: {"name": "Waterbody", "color": "#1155aa"},
    2: {"name": "Plains", "color": "#88aa44"},
    10: {"name": "Mountain", "color": "#777777"},
}}}})


def raster(tmp_path):
    arr = np.full((10, 10), 2, np.uint8)
    return write_class_raster(tmp_path / "terrain_class.tif", arr, crs="EPSG:3857",
                              transform=Affine(1, 0, 0, 0, -1, 10), colors={2: "#000000"})


def test_class_id_by_name_or_id():
    assert REGISTRY.class_id("terrain", "mountain") == 10
    assert REGISTRY.class_id("terrain", "10") == 10 and REGISTRY.class_id("terrain", 0) == 0
    with pytest.raises(KeyError, match="Classes: 0=Waterbody, 2=Plains, 10=Mountain"):
        REGISTRY.class_id("terrain", "Default")
    with pytest.raises(KeyError, match="Unknown schema"):
        REGISTRY.colors("nope")


def test_recolor_rewrites_the_palette_in_place(tmp_path):
    import rasterio
    path = raster(tmp_path)
    recolor(path, REGISTRY, "terrain")
    with rasterio.open(path) as src:
        assert src.colormap(1)[2][:3] == (0x88, 0xAA, 0x44)
        assert (src.read(1) == 2).all()


def test_paint_writes_an_edited_copy(tmp_path):
    path = raster(tmp_path)
    polygons = tmp_path / "mountains.geojson"
    gpd.GeoDataFrame(geometry=[box(0, 0, 4, 4)], crs="EPSG:3857").to_file(polygons, driver="GeoJSON")
    out = paint(path, polygons, REGISTRY, "terrain", "Mountain")
    assert out == tmp_path / "terrain_class_edited.tif"
    edited, _ = read_class_raster(out)
    assert (edited == 10).sum() == 16 and (edited[:6, :] == 2).all()
    original, _ = read_class_raster(path)
    assert (original == 2).all()


def test_edited_path():
    from pathlib import Path
    r = Path("/w/terrain_class.tif")
    assert edited_path(r, None, overwrite=True) == r
    assert edited_path(r, Path("/x/out.tif"), overwrite=False) == Path("/x/out.tif")
    assert edited_path(r, None, overwrite=False) == Path("/w/terrain_class_edited.tif")
