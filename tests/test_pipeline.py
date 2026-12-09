"""
End-to-end: init_pipeline_config() with the repo's own stage and shared config
files, and WORLD_ROOT pointed at a temporary folder. Writes only under tmp_path.

tests/test_pipeline.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from mapcreator.environ import build_run_values, init_pipeline_config, stage_path

STAGES = Path(__file__).resolve().parents[1] / "mapcreator" / "config" / "stages"


@pytest.fixture
def run_setup(tmp_path, yaml_writer):
    """A world root with two sketches, and a stage file that includes the real
    extract_sketch.yml and points WORLD_ROOT at it."""
    root = tmp_path / "Testworld"
    (root / "sources").mkdir(parents=True)
    (root / "sources" / "baseland_12182025_1.jpg").write_bytes(b"")
    (root / "sources" / "baseland_10282025.jpg").write_bytes(b"")

    stage = yaml_writer(tmp_path, "stage.yml", (
        f"include: {(STAGES / 'extract_sketch.yml').as_posix()}\n"
        f"WORLD_ROOT: '{root.as_posix()}'\n"
    ))
    yield root, stage
    logging.getLogger("mapcreator").handlers.clear()


def test_build_end_to_end(run_setup):
    root, stage = run_setup
    p = init_pipeline_config(stage, process="extract-all")

    assert p.world == "Ettrial" and p.process == "extract-all"     # world.NAME from config/world.yml
    assert p.dirs.world.root == root
    assert p.dirs.world.generated == root / "generated" and p.dirs.world.generated.is_dir()
    assert p.transfers.fetchables.sketch_image.path == root / "sources" / "baseland_12182025_1.jpg"
    assert p.cfg.get_float("vectorize.MIN_AREA") == 4.0              # world override of the default
    assert p.log_path.parent == root / "logs" / "extract-all"
    assert p.log_path.name.startswith("Ettrial-extract-all_")
    assert "Run initialized" in p.log_path.read_text()


def test_extract_config_from_pipeline(run_setup):
    from mapcreator.config.models import extract_config_from_pipeline

    root, stage = run_setup
    p = init_pipeline_config(stage, process="extract-vector")
    ex = extract_config_from_pipeline(p)
    assert ex.image.name == "baseland_12182025_1.jpg"
    assert ex.out_dir == root / "generated"
    assert ex.crs == "EPSG:3857" and ex.add_parity is True and ex.xmax == 3800
    assert set(ex.class_config.get_run_scheme_sections()) == {"base", "terrain", "climate"}


def test_missing_source_fails_before_any_stage_code(run_setup):
    root, stage = run_setup
    for f in (root / "sources").iterdir():
        f.unlink()
    with pytest.raises(FileNotFoundError, match="sketch_image"):
        init_pipeline_config(stage, process="extract-all")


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
