"""
End-to-end: init_pipeline_config() with the repo's own stage files and a
temporary world folder whose config/ was filled from the repo's defaults, the
way `mapc initialize` fills it. Writes only under tmp_path.

tests/test_pipeline.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from mapcreator.environ import build_run_values, init_pipeline_config, stage_path
from mapcreator.world.settings import MISSING_HINT, check_world_settings, plan_world_settings, write_world_settings

STAGES = Path(__file__).resolve().parents[1] / "mapcreator" / "config" / "stages"


def make_world(root: Path, *, settings: bool = True) -> None:
    """A world folder with two sketches and, optionally, its settings (defaults plus a few changes)."""
    sketches = root / "sources" / "sketches"
    sketches.mkdir(parents=True)
    (sketches / "baseland_12182025_1.jpg").write_bytes(b"")
    (sketches / "baseland_10282025.jpg").write_bytes(b"")
    if settings:
        (root / "config" / "settings").mkdir(parents=True)
        (root / "config" / "settings" / "world.yml").write_text(
            "world:\n  NAME: Testworld\n"
            "grid:\n  XMAX: 3800\n  YMAX: 3800\n"
            "sources:\n  SKETCH_GLOB: 'baseland_*.jpg'\n"
        )
        (root / "config" / "settings" / "tuning.yml").write_text("vectorize:\n  MIN_AREA: 4.0\n")
        write_world_settings(plan_world_settings(root / "config", "Testworld"))


@pytest.fixture(autouse=True)
def clear_log_handlers():
    yield
    logging.getLogger("mapcreator").handlers.clear()


@pytest.fixture
def world_root(tmp_path):
    root = tmp_path / "Testworld"
    make_world(root)
    return root


def test_build_end_to_end(world_root):
    root = world_root
    p = init_pipeline_config("extract_sketch", process="extract-all", world_root=root,
                             validate=check_world_settings)

    assert p.world == "Testworld" and p.process == "extract-all"   # from <root>/config/world.yml
    assert p.dirs.world.root == root
    assert p.dirs.world.generated == root / "generated" and p.dirs.world.generated.is_dir()
    assert p.dirs.sources.root == p.dirs.world.sources
    assert p.transfers.fetchables.sketch_image.path == root / "sources" / "sketches" / "baseland_12182025_1.jpg"
    assert p.cfg.get_float("vectorize.MIN_AREA") == 4.0             # the world's value, kept by the fill
    assert p.cfg.get_int("vectorize.MIN_POINTS") == 3               # added by the fill
    assert p.cfg.get_int("grid.XMAX") == 3800 and p.cfg.get_str("grid.CRS") == "EPSG:3857"
    assert p.log_path.parent == root / "logs" / "extract-all"
    assert p.log_path.name.startswith("Testworld-extract-all_")
    assert "Run initialized" in p.log_path.read_text()


def test_runs_read_only_the_world(world_root):
    """A key the world doesn't have is not filled in from the repo."""
    tuning = world_root / "config" / "settings" / "tuning.yml"
    tuning.write_text(tuning.read_text().replace("  MIN_POINTS: 3", "  # MIN_POINTS removed"))
    p = init_pipeline_config("extract_sketch", process="extract-all", world_root=world_root)
    assert "MIN_POINTS" not in p.cfg.raw("vectorize")


def test_missing_setting_fails_and_names_it(world_root):
    tuning = world_root / "config" / "settings" / "tuning.yml"
    tuning.write_text(tuning.read_text().replace("  MIN_POINTS: 3", "  # MIN_POINTS removed"))
    with pytest.raises(KeyError, match=r"vectorize\.MIN_POINTS.*mapc initialize"):
        init_pipeline_config("extract_sketch", process="extract-all", world_root=world_root,
                             validate=check_world_settings)
    assert not (world_root / "generated").exists()                  # failed before writing anything


def test_only_the_stage_files_are_checked(world_root):
    """edit doesn't read tuning.yml, so a key missing there doesn't stop it."""
    tuning = world_root / "config" / "settings" / "tuning.yml"
    tuning.write_text("vectorize:\n  MIN_AREA: 4.0\n")
    p = init_pipeline_config("edit", process="paint", world_root=world_root, validate=check_world_settings)
    assert "vectorize" not in p.cfg and p.cfg.sources[0].name == "edit.yml"
    assert not any(s.name == "tuning.yml" for s in p.cfg.sources)


def test_missing_world_file_points_at_initialize(world_root):
    (world_root / "config" / "settings" / "run.yml").unlink()
    with pytest.raises(FileNotFoundError, match="run.yml.*mapc initialize"):
        init_pipeline_config("extract_sketch", process="extract-all", world_root=world_root,
                             missing_hint=MISSING_HINT)


def test_no_world_fails_clearly():
    with pytest.raises(KeyError, match="No world chosen"):
        init_pipeline_config("extract_sketch", process="extract-all")


def test_local_file_can_set_world_root(world_root, tmp_path, yaml_writer):
    """A local inputs file that sets WORLD_ROOT wins over the chosen world."""
    stage = yaml_writer(tmp_path, "stage.yml", (
        f"include: {(STAGES / 'extract_sketch.yml').as_posix()}\n"
        f"WORLD_ROOT: '{world_root.as_posix()}'\n"
    ))
    p = init_pipeline_config(stage, process="extract-all", world_root=tmp_path / "elsewhere")
    assert p.dirs.world.root == world_root


def test_extract_config_from_pipeline(world_root):
    from mapcreator.config.models import extract_config_from_pipeline

    root = world_root
    p = init_pipeline_config("extract_sketch", process="extract-vector", world_root=root)
    ex = extract_config_from_pipeline(p)
    assert ex.image.name == "baseland_12182025_1.jpg"
    out = root / "generated" / "extract-sketch"
    assert ex.outputs.outline == out / "masks" / "baseland_12182025_1_outline.png"
    assert ex.outputs.land_mask == out / "masks" / "baseland_12182025_1_land.png"
    assert ex.outputs.even_vectors == out / "vectors" / "even.geojson"
    assert ex.outputs.labeled_vectors("terrain") == out / "vectors" / "labeled" / "terrain.geojson"
    assert ex.outputs.class_raster("climate") == out / "rasters" / "climate_class.tif"
    assert ex.steps_dir() is None and ex.outputs.steps == out / "steps" / "baseland_12182025_1"
    assert ex.crs == "EPSG:3857" and ex.add_parity is True and ex.xmax == 3800
    assert set(ex.class_config.get_run_scheme_sections()) == {"base", "terrain", "climate"}


def test_missing_source_fails_before_any_stage_code(world_root):
    root = world_root
    for f in (root / "sources" / "sketches").iterdir():
        f.unlink()
    with pytest.raises(FileNotFoundError, match="sketch_image"):
        init_pipeline_config("extract_sketch", process="extract-all", world_root=root)


class TestRunValues:

    def test_values(self):
        values = build_run_values("paint")
        assert set(values) == {"PROCESS", "RUN_TIMESTAMP"} and values["PROCESS"] == "paint"

    @pytest.mark.parametrize("process", ["../up", "a b", "x/y", ""])
    def test_unusable_process_name_raises(self, process):
        with pytest.raises(ValueError, match="must be letters"):
            build_run_values(process)


def test_stage_names_resolve_to_package_files():
    assert stage_path("extract_sketch").name == "extract_sketch.yml"
    with pytest.raises(FileNotFoundError, match="known"):
        stage_path("nope")
