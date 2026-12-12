"""
Utilities kept for later stages (flood fill, invert, dissolve) and the class
raster writer/reader.

tests/test_utils_geo.py
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
from affine import Affine
from shapely.geometry import box

from mapcreator.geo.gdf_tools import dissolve
from mapcreator.geo.rasters import hex_to_rgb, palette, read_class_raster, value_counts, write_class_raster
from mapcreator.utils.image_ops import flood_fill, invert


def test_flood_fill_removes_the_region_connected_to_the_seed():
    water = np.zeros((10, 10), np.uint8)
    water[:, :2] = 255            # ocean along the left edge
    water[4:6, 5:7] = 255         # a lake, not connected
    out = flood_fill(water, seed=(0, 0), value=0)
    assert not out[:, :2].any() and out[4:6, 5:7].all()
    assert water[:, :2].all()     # the input is not changed


def test_invert():
    assert invert(np.array([[0, 255, 10]], np.uint8)).tolist() == [[255, 0, 245]]


def test_dissolve_merges_by_column():
    provinces = gpd.GeoDataFrame(
        {"state": ["A", "A", "B"]}, geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(5, 5, 6, 6)], crs="EPSG:3857",
    )
    states = dissolve(provinces, "state")
    assert sorted(states["state"]) == ["A", "B"]
    assert states.set_index("state").geometry["A"].area == 2


def test_class_raster_round_trip(tmp_path):
    arr = np.array([[0, 1], [1, 2]], np.uint8)
    path = write_class_raster(tmp_path / "x" / "r.tif", arr, crs="EPSG:3857",
                              transform=Affine(1, 0, 0, 0, -1, 2), colors={0: "#000000", 2: "#ff0000", -1: "#ffffff"})
    back, profile = read_class_raster(path)
    assert np.array_equal(back, arr) and str(profile["crs"]) == "EPSG:3857"
    assert value_counts(back) == {0: 1, 1: 2, 2: 1}


def test_palette_skips_ids_outside_0_255():
    assert palette({-1: "#fff", 3: "#abc"}) == {3: hex_to_rgb("#aabbcc")}
