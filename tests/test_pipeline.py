"""
End-to-end: init_pipeline_config() with the repo's own shared config files and
a temporary world, data root and stage file. Writes only under tmp_path.

tests/test_pipeline.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from mapcreator.environ import init_pipeline_config, stage_path
from mapcreator.environ.runtime_env import DATA_ROOT_VAR, WORLD_VAR, build_runtime_env

SHARED = Path(__file__).resolve().parents[1] / "mapcreator" / "config" / "shared"


@pytest.fixture
def run_setup(tmp_path, monkeypatch, yaml_writer):
    """A data root with one sketch, a world config, and a stage file whose
    layout lives under tmp_path (so nothing is written into the repo)."""
    data = tmp_path / "data"
    (data / "testworld" / "legacy").mkdir(parents=True)
    (data / "testworld" / "legacy" / "baseland_12182025_1.jpg").write_bytes(b"")
    (data / "testworld" / "legacy" / "baseland_10282025.jpg").write_bytes(b"")
    monkeypatch.setenv(DATA_ROOT_VAR, str(data))
    monkeypatch.setenv(WORLD_VAR, "testworld")

    world = yaml_writer(tmp_path / "worldcfg", "world.yml", (
        "world:\n  NAME: Testworld\n"
        "sources:\n"
        "  SKETCH_DIR: '${env.DATA_ROOT}/${env.WORLD}/legacy'\n"
        "  SKETCH_GLOB: 'baseland_*.jpg'\n"
    ))
    stage = yaml_writer(tmp_path, "stage.yml", (
        "include:\n"
        f"  - {(SHARED / 'directories.yml').as_posix()}\n"
        f"  - {(SHARED / 'defaults.yml').as_posix()}\n"
        f"  - {(SHARED / 'class_registry.yml').as_posix()}\n"
        f"  - {(SHARED / 'class_run_scheme.yml').as_posix()}\n"
        f"  - {world.as_posix()}\n"
        "dirs:\n"
        f"  world:\n    - {{name: root, dir: '{(tmp_path / 'worlds').as_posix()}/${{env.WORLD}}'}}\n"
        "fetchables:\n"
        "  - {name: sketch_image, glob: '${sources.SKETCH_GLOB}', location: '${sources.SKETCH_DIR}'}\n"
    ))
    yield tmp_path, stage
    logging.getLogger("mapcreator").handlers.clear()


def test_build_end_to_end(run_setup):
    tmp_path, stage = run_setup
    p = init_pipeline_config(stage, process="extract-all")

    assert p.world == "testworld" and p.process == "extract-all"
    assert p.dirs.world.generated == tmp_path / "worlds" / "testworld" / "generated"
    assert p.dirs.world.generated.is_dir()
    assert p.transfers.fetchables.sketch_image.path.name == "baseland_12182025_1.jpg"
    assert p.cfg.get_float("vectorize.MIN_AREA") == 2.0             # shared default
    assert p.log_path.parent == tmp_path / "worlds" / "testworld" / "logs" / "extract-all"
    assert p.log_path.name.startswith("Testworld-extract-all_")
    assert "Run initialized" in p.log_path.read_text()


def test_extract_config_from_pipeline(run_setup):
    from mapcreator.config.models import extract_config_from_pipeline

    _, stage = run_setup
    p = init_pipeline_config(stage, process="extract-vector")
    ex = extract_config_from_pipeline(p)
    assert ex.image.name == "baseland_12182025_1.jpg"
    assert ex.out_dir == p.dirs.world.generated
    assert ex.crs == "EPSG:3857" and ex.add_parity is True
    assert set(ex.class_config.get_run_scheme_sections()) == {"base", "terrain", "climate"}


def test_missing_source_fails_before_any_stage_code(run_setup, monkeypatch, tmp_path):
    empty = tmp_path / "empty"
    (empty / "testworld" / "legacy").mkdir(parents=True)
    monkeypatch.setenv(DATA_ROOT_VAR, str(empty))
    _, stage = run_setup
    with pytest.raises(FileNotFoundError, match="sketch_image"):
        init_pipeline_config(stage, process="extract-all")


class TestRuntimeEnv:

    def test_world_argument_overrides_variable(self, run_setup):
        assert build_runtime_env("paint", world="other")["WORLD"] == "other"

    def test_missing_world_raises(self, run_setup, monkeypatch):
        monkeypatch.delenv(WORLD_VAR)
        with pytest.raises(KeyError, match=WORLD_VAR):
            build_runtime_env("paint")

    def test_missing_data_root_raises(self, run_setup, monkeypatch):
        monkeypatch.delenv(DATA_ROOT_VAR)
        with pytest.raises(KeyError, match=DATA_ROOT_VAR):
            build_runtime_env("paint")

    @pytest.mark.parametrize("world", ["../up", "a b", "x/y"])
    def test_unusable_world_name_raises(self, run_setup, world):
        with pytest.raises(ValueError, match="must be letters"):
            build_runtime_env("paint", world=world)


def test_stage_names_resolve_to_package_files():
    assert stage_path("extract_sketch").name == "extract_sketch.yml"
    with pytest.raises(FileNotFoundError, match="known"):
        stage_path("nope")
