"""
Sketch extraction on synthetic land masks: class rasters are an exact lookup
on the mask, and the polygon sets have the right counts and holes.

The masks (True: land):
- island:            one island in water
- lake:              an island with a lake in it
- nested:            an island, a lake in it, an islet in the lake
- touching:          two islands touching at one corner pixel

tests/test_extract.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio

from mapcreator.config.models import ExtractConfig, SketchOutputs, build_class_registry, build_class_resolver, build_run_scheme_config
from mapcreator.extract.sketch import workflow

SIZE = 60


def island() -> np.ndarray:
    m = np.zeros((SIZE, SIZE), bool)
    m[10:50, 10:50] = True
    return m


def lake() -> np.ndarray:
    m = island()
    m[20:40, 20:40] = False
    return m


def nested() -> np.ndarray:
    m = lake()
    m[27:33, 27:33] = True
    return m


def touching() -> np.ndarray:
    m = np.zeros((SIZE, SIZE), bool)
    m[10:20, 10:20] = True
    m[20:30, 20:30] = True          # shares only the corner at (19,19)/(20,20)
    return m


CLASSES = {
    "base": {"defines": {0: {"name": "Water", "color": "#0000ff"}, 1: {"name": "Land", "color": "#00ff00"}}},
    "terrain": {"defines": {0: {"name": "Waterbody", "color": "#1155aa"}, 2: {"name": "Plains", "color": "#88aa44"},
                            10: {"name": "Mountain", "color": "#777777", "role": "mountain"}}},
}
SCHEME = {"base": {"odd": 0, "even": 1, "none": -1}, "terrain": {"odd": 0, "even": 2, "none": -1}}


def config(tmp_path: Path | None = None, **kw) -> ExtractConfig:
    registry = build_class_registry({"classes": CLASSES})
    scheme = build_run_scheme_config({"run_scheme": SCHEME})
    outputs = None
    if tmp_path is not None:
        outputs = SketchOutputs(
            outline=tmp_path / "masks" / "s_outline.png", land_mask=tmp_path / "masks" / "s_land.png",
            even_vectors=tmp_path / "vectors" / "even.geojson", odd_vectors=tmp_path / "vectors" / "odd.geojson",
            steps=tmp_path / "steps" / "s",
            labeled_vectors_dir=tmp_path / "vectors" / "labeled", labeled_vectors_name="{schema}.geojson",
            class_raster_dir=tmp_path / "rasters", class_raster_name="{schema}_class.tif",
        )
    base = dict(
        outputs=outputs,
        class_config=build_class_resolver(registry=registry, scheme=scheme, validate=True),
        xmin=0, ymin=0, xmax=600, ymax=600, crs="EPSG:3857", min_points=3, min_area=1,
        compute_extent_polygons=True, add_parity=True,
    )
    base.update(kw)
    return ExtractConfig(**base)


# -- class rasters -----------------------------------------------------------

@pytest.mark.parametrize("make", [island, lake, nested, touching])
def test_class_rasters_are_the_mask_lookup(make):
    mask = make()
    rasters = workflow.class_rasters(mask, config())
    assert set(rasters) == {"base", "terrain"}
    assert np.array_equal(rasters["base"], np.where(mask, 1, 0))
    assert np.array_equal(rasters["terrain"], np.where(mask, 2, 0))
    assert rasters["base"].dtype == np.uint8


def test_class_rasters_sets_and_checks_image_shape():
    cfg = config()
    workflow.class_rasters(island(), cfg)
    assert cfg.image_shape == (SIZE, SIZE)
    with pytest.raises(ValueError, match="image_shape"):
        workflow.class_rasters(np.zeros((10, 20), bool), cfg)


def test_add_parity_off_only_changes_the_vectors_column():
    cfg = config(add_parity=False)
    assert np.array_equal(workflow.class_rasters(lake(), cfg)["terrain"], np.where(lake(), 2, 0))
    even, odd = workflow.polygon_sets(lake(), cfg)
    assert set(even["parity"]) == set(odd["parity"]) == {"none"}


def test_written_rasters_carry_grid_and_colors(tmp_path):
    cfg = config(tmp_path)
    paths = workflow.write_class_rasters(workflow.class_rasters(lake(), cfg), cfg)
    assert paths == {"base": tmp_path / "rasters" / "base_class.tif", "terrain": tmp_path / "rasters" / "terrain_class.tif"}
    with rasterio.open(paths["terrain"]) as src:
        assert np.array_equal(src.read(1), np.where(lake(), 2, 0))
        assert src.bounds == (0, 0, 600, 600) and str(src.crs) == "EPSG:3857"
        assert src.colormap(1)[10][:3] == (0x77, 0x77, 0x77)


def test_nothing_written_without_outputs():
    assert workflow.write_class_rasters(workflow.class_rasters(island(), config()), config()) == {}


# -- polygon sets ------------------------------------------------------------

def holes(gdf) -> int:
    return sum(len(g.interiors) for g in gdf.geometry)


@pytest.mark.parametrize("make,land,land_holes,water", [
    (island, 1, 0, 1),        # land; water = the open water around it
    (lake, 1, 1, 2),          # land with one hole; water = the lake and the open water
    (nested, 2, 1, 2),        # land with a hole, plus the islet
])
def test_polygon_sets(make, land, land_holes, water):
    even, odd = workflow.polygon_sets(make(), config())
    assert len(even) == land and holes(even) == land_holes and len(odd) == water
    assert set(even["parity"]) == {"even"} and set(odd["parity"]) == {"odd"}
    assert even.geometry.is_valid.all() and odd.geometry.is_valid.all()


def test_touching_islands_stay_valid():
    """Two islands sharing one corner pixel: today's contour tracing needs repair here (see TODOS)."""
    even, odd = workflow.polygon_sets(touching(), config())
    assert even.geometry.is_valid.all()
    assert abs(even.geometry.area.sum() - 2 * 10 * 10 * 100) / (2 * 10 * 10 * 100) < 0.25


def test_labeled_vectors_attach_each_schema_class():
    even, odd = workflow.polygon_sets(lake(), config())
    labeled = workflow.labeled_vectors(even, odd, config())
    assert set(labeled) == {"base", "terrain"}
    terrain = labeled["terrain"]
    assert set(terrain.loc[terrain.parity == "even", "name"]) == {"Plains"}
    assert set(terrain.loc[terrain.parity == "odd", "name"]) == {"Waterbody"}


def test_parse_point():
    from mapcreator.config.models import parse_point
    assert parse_point(None) is None and parse_point("") is None
    assert parse_point([1100, 900]) == (1100, 900) and parse_point("1100, 900") == (1100, 900)
    with pytest.raises(ValueError, match="two numbers"):
        parse_point("1100")


def test_land_share_is_reported():
    share = workflow.check_land_share(island(), config())
    assert share == pytest.approx(island().mean())


def test_channel_rule_from_tuning():
    from mapcreator.config.models import channel_rule
    from mapcreator.environ import InputConfig

    off = InputConfig({"sketch": {"JOIN_CHANNELS": False, "CHANNEL_MAX_WIDTH": 30, "CHANNEL_MAX_GAP": 40}})
    on = InputConfig({"sketch": {"JOIN_CHANNELS": True, "CHANNEL_MAX_WIDTH": 12, "CHANNEL_MAX_GAP": 25,
                                 "CHANNEL_MIN_LENGTH_RATIO": 6}})
    assert channel_rule(off) is None
    rule = channel_rule(on)
    assert rule is not None and (rule.max_width, rule.max_gap, rule.min_length_ratio) == (12, 25, 6)
