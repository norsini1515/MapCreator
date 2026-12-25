"""
Worlds: the worlds file (registry), filling a world's settings from the repo's
defaults, checking its definitions, `initialize_world()`, and the world
commands. Writes only under tmp_path; the worlds file is a temporary one.

tests/test_world.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mapcreator.world import registry as reg
from mapcreator.world.initialize import initialize_world
from mapcreator.world.registry import (
    ENV_VAR,
    load_registry,
    register_world,
    resolve_world,
    set_current,
    yaml_round_trip,
)
from mapcreator.world.settings import (
    TEMPLATE_DIR,
    check_definitions,
    extra_keys,
    fill_missing,
    plan_world_settings,
    required_keys,
    sync_world_settings,
    template_files,
    template_for,
    template_keys,
    write_world_settings,
)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """A temporary worlds file as the default, no MAPC_WORLD, no leftover log handlers."""
    worlds = tmp_path / "worlds.yml"
    worlds.write_text(f"# my worlds\nMAP_DATA: '{(tmp_path / 'map_data').as_posix()}'\n")
    monkeypatch.setattr(reg, "WORLDS_FILE", worlds)
    monkeypatch.delenv(ENV_VAR, raising=False)
    yield worlds
    logging.getLogger("mapcreator").handlers.clear()


def load(text: str):
    return yaml_round_trip().load(text)


def dump(doc) -> str:
    import io
    buf = io.StringIO()
    yaml_round_trip().dump(doc, buf)
    return buf.getvalue()


# --- registry ----------------------------------------------------------------

class TestRegistry:

    def test_empty_file_has_no_worlds(self, isolated):
        r = load_registry()
        assert r.worlds == {} and r.current is None and r.map_data.name == "map_data"

    def test_register_and_find_any_case(self, tmp_path):
        register_world("Ettrial", tmp_path / "E")
        r = load_registry()
        assert r.find("ettrial").name == "Ettrial" and r.find("ETTRIAL").root == tmp_path / "E"
        assert r.find("nope") is None

    def test_register_same_folder_twice_is_fine(self, tmp_path):
        register_world("Ettrial", tmp_path / "E")
        assert register_world("ettrial", tmp_path / "E").name == "Ettrial"
        assert list(load_registry().worlds) == ["Ettrial"]

    def test_register_other_folder_fails(self, tmp_path):
        register_world("Ettrial", tmp_path / "E")
        with pytest.raises(ValueError, match="already registered"):
            register_world("Ettrial", tmp_path / "other")

    def test_relative_path_is_under_map_data(self, isolated, tmp_path):
        isolated.write_text(isolated.read_text() + "worlds:\n  Sandbox: Sandbox\n")
        assert load_registry().worlds["Sandbox"] == tmp_path / "map_data" / "Sandbox"

    def test_set_current_keeps_comments(self, isolated, tmp_path):
        register_world("Ettrial", tmp_path / "E")
        assert set_current("ETTRIAL").name == "Ettrial"
        text = isolated.read_text()
        assert "# my worlds" in text and "CURRENT: Ettrial" in text

    def test_unknown_world_fails_listing_known(self, tmp_path):
        register_world("Ettrial", tmp_path / "E")
        with pytest.raises(KeyError, match=r"known: \['Ettrial'\].*mapc initialize"):
            set_current("Nope")


class TestResolveWorld:

    @pytest.fixture(autouse=True)
    def two_worlds(self, tmp_path):
        register_world("Ettrial", tmp_path / "E")
        register_world("Sandbox", tmp_path / "S")
        set_current("Ettrial")

    def test_current_by_default(self):
        assert resolve_world().name == "Ettrial"

    def test_env_beats_current(self, monkeypatch):
        monkeypatch.setenv(ENV_VAR, "sandbox")
        assert resolve_world().name == "Sandbox"

    def test_flag_beats_env(self, monkeypatch):
        monkeypatch.setenv(ENV_VAR, "sandbox")
        assert resolve_world("ETTRIAL").name == "Ettrial"

    def test_nothing_chosen_is_none(self, isolated):
        isolated.write_text("worlds: {}\n")
        assert resolve_world() is None


# --- filling settings ----------------------------------------------------------

class TestFillMissing:

    DEFAULT = (
        "grid:\n"
        "  CRS: 'EPSG:3857'   # stand-in\n"
        "  XMIN: 0\n"
        "  XMAX: 1000\n"
        "\n"
        "sketch:\n"
        "  ADD_PARITY: true\n"
    )

    def test_adds_only_missing_keys_and_keeps_values(self):
        world = load("# mine\ngrid:\n  XMAX: 3800   # square\n")
        added = fill_missing(world, load(self.DEFAULT))
        assert added == ["grid.CRS", "grid.XMIN", "sketch"]
        assert world["grid"]["XMAX"] == 3800
        text = dump(world)
        assert "# mine" in text and "# square" in text and "# stand-in" in text

    def test_new_keys_follow_the_default_order(self):
        world = load("grid:\n  XMAX: 3800\n")
        fill_missing(world, load(self.DEFAULT))
        assert list(world["grid"]) == ["CRS", "XMIN", "XMAX"]

    def test_keeps_the_blank_line_between_sections(self):
        world = load("grid:\n  XMAX: 3800\n\nwind:\n  WIND_SHEAR: 0.3\n")
        fill_missing(world, load(self.DEFAULT))
        assert "ADD_PARITY: true\n\nwind:" in dump(world)

    def test_world_keys_are_kept_and_reported(self):
        world = load("grid:\n  XMAX: 3800\nwind:\n  WIND_SHEAR: 0.3\n")
        default = load(self.DEFAULT)
        fill_missing(world, default)
        assert world["wind"]["WIND_SHEAR"] == 0.3
        assert extra_keys(world, default) == ["wind"]

    def test_lists_are_not_merged(self):
        world = load("dirs:\n  world:\n    - {name: root, dir: x}\n")
        assert fill_missing(world, load("dirs:\n  world:\n    - {name: root, dir: y}\n    - {name: logs}\n")) == []
        assert len(world["dirs"]["world"]) == 1

    def test_second_fill_adds_nothing(self):
        world = load("grid:\n  XMAX: 3800\n")
        fill_missing(world, load(self.DEFAULT))
        assert fill_missing(world, load(self.DEFAULT)) == []


class TestSyncWorldSettings:
    """sync_world_settings: what a run does before it starts, for its stage's files only."""

    STAGE = Path(__file__).resolve().parents[1] / "mapcreator" / "config" / "stages" / "edit.yml"

    def world(self, tmp_path) -> Path:
        root = tmp_path / "W"
        write_world_settings(plan_world_settings(root / "config", "W"))
        return root

    def test_up_to_date_world_changes_nothing(self, tmp_path):
        assert sync_world_settings(self.STAGE, self.world(tmp_path), "W") == []

    def test_missing_key_is_added_and_reported(self, tmp_path):
        root = self.world(tmp_path)
        world = root / "config" / "settings" / "world.yml"
        world.write_text("world:\n  NAME: Mine\ncustom:\n  KEEP: 1\n")
        notes = sync_world_settings(self.STAGE, root, "W")
        assert len(notes) == 1 and notes[0].startswith("settings/world.yml: added grid")
        text = world.read_text()
        assert "NAME: Mine" in text and "XMAX" in text and "KEEP: 1" in text

    def test_missing_file_is_copied(self, tmp_path):
        root = self.world(tmp_path)
        (root / "config" / "definitions" / "class_registry.yml").unlink()
        notes = sync_world_settings(self.STAGE, root, "W")
        assert notes == ["definitions/class_registry.yml: was missing; copied from the template"]
        assert (root / "config" / "definitions" / "class_registry.yml").is_file()

    def test_files_the_stage_does_not_list_are_left_alone(self, tmp_path):
        root = self.world(tmp_path)
        tuning = root / "config" / "settings" / "tuning.yml"     # edit.yml doesn't list it
        tuning.write_text("vectorize:\n  MIN_AREA: 4.0\n")
        assert sync_world_settings(self.STAGE, root, "W") == []
        assert tuning.read_text() == "vectorize:\n  MIN_AREA: 4.0\n"

    def test_new_world_folder_gets_the_stage_files(self, tmp_path):
        root = tmp_path / "Empty"
        notes = sync_world_settings(self.STAGE, root, "Empty")
        assert len(notes) == 4 and all("was missing" in n for n in notes)
        assert "NAME: Empty" in (root / "config" / "settings" / "world.yml").read_text()
        assert not (root / "config" / "settings" / "tuning.yml").exists()


class TestPlanWorldSettings:

    def test_new_world_mirrors_the_template(self, tmp_path):
        config = tmp_path / "config"
        plans = plan_world_settings(config, "Fresh")
        assert all(p.created for p in plans)
        write_world_settings(plans)
        written = sorted(f.relative_to(config).as_posix() for f in config.rglob("*.yml"))
        assert written == sorted(f.relative_to(TEMPLATE_DIR).as_posix() for f in template_files())
        assert "NAME: Fresh" in (config / "settings" / "world.yml").read_text()
        registry = TEMPLATE_DIR / "definitions" / "class_registry.yml"
        assert (config / "definitions" / "class_registry.yml").read_text() == registry.read_text()

    def test_existing_name_is_not_replaced(self, tmp_path):
        (tmp_path / "config" / "settings").mkdir(parents=True)
        (tmp_path / "config" / "settings" / "world.yml").write_text("world:\n  NAME: Mine\n")
        write_world_settings(plan_world_settings(tmp_path / "config", "Other"))
        assert "NAME: Mine" in (tmp_path / "config" / "settings" / "world.yml").read_text()

    def test_flat_layout_files_are_moved_and_kept(self, tmp_path):
        config = tmp_path / "config"
        config.mkdir()
        (config / "tuning.yml").write_text("vectorize:\n  MIN_AREA: 4.0   # mine\n")
        plans = plan_world_settings(config, "W")
        tuning = next(p for p in plans if p.name == "tuning.yml")
        assert tuning.moved_from == config / "tuning.yml" and "vectorize.MIN_POINTS" in tuning.added
        write_world_settings(plans)
        assert not (config / "tuning.yml").exists()
        text = (config / "settings" / "tuning.yml").read_text()
        assert "MIN_AREA: 4.0   # mine" in text and "MIN_POINTS" in text

    def test_up_to_date_world_writes_nothing(self, tmp_path):
        write_world_settings(plan_world_settings(tmp_path / "config", "W"))
        assert not any(p.changed for p in plan_world_settings(tmp_path / "config", "W"))


def test_template_keys_cover_every_file():
    keys = template_keys(template_files())
    assert {"vectorize.MIN_AREA", "grid.CRS", "run.LOG_DIR", "dirs.world", "dirs.sources",
            "classes.terrain", "run_scheme.base"} <= keys


def test_required_keys_follow_the_files_read(tmp_path):
    root = tmp_path / "W"
    tuning = root / "config" / "settings" / "tuning.yml"
    assert template_for(tuning, root) == TEMPLATE_DIR / "settings" / "tuning.yml"
    assert template_for(root / "config" / "mine.yml", root) is None
    assert template_for(tmp_path / "elsewhere.yml", root) is None
    keys = required_keys([tuning, tmp_path / "stage.yml"], root)
    assert "vectorize.MIN_AREA" in keys and "grid.CRS" not in keys


# --- definitions ---------------------------------------------------------------

class TestCheckDefinitions:

    def world_config(self, tmp_path) -> dict:
        import yaml
        write_world_settings(plan_world_settings(tmp_path, "W"))
        data: dict = {}
        for name in ("class_registry.yml", "class_run_scheme.yml"):
            data.update(yaml.safe_load((tmp_path / "definitions" / name).read_text()))
        return data

    def test_repo_definitions_pass(self, tmp_path):
        assert check_definitions(self.world_config(tmp_path)) == []

    def test_run_scheme_id_not_in_registry(self, tmp_path):
        cfg = self.world_config(tmp_path)
        cfg["run_scheme"]["base"]["odd"] = 99
        assert any("missing ids" in p for p in check_definitions(cfg))

    def test_removed_role(self, tmp_path):
        cfg = self.world_config(tmp_path)
        for spec in cfg["classes"]["terrain"]["defines"].values():
            spec.pop("role", None)
        assert any("classes.terrain" in p and "mountain" in p for p in check_definitions(cfg))


# --- initialize ------------------------------------------------------------------

def make_sketch(root: Path) -> None:
    (root / "sources" / "sketches").mkdir(parents=True, exist_ok=True)
    (root / "sources" / "sketches" / "sketch_20261211.png").write_bytes(b"")


class TestInitializeWorld:

    def test_dry_run_writes_nothing(self, isolated, tmp_path):
        report = initialize_world("Fresh", dry_run=True)
        assert report.world.root == tmp_path / "map_data" / "Fresh"
        assert not report.world.root.exists() and load_registry().worlds == {}
        assert any("would create" in line for line in report.lines())

    def test_new_world_under_map_data(self, tmp_path):
        report = initialize_world("Fresh")
        root = tmp_path / "map_data" / "Fresh"
        assert report.world.root == root and load_registry().find("fresh").root == root
        for sub in ("config/settings", "config/definitions", "sources/sketches", "sources/wonderdraft",
                    "edits", "generated", "logs/initialize"):
            assert (root / sub).is_dir()
        assert report.pipeline.world == "Fresh" and report.problems == []
        assert "is ready" in report.pipeline.log_path.read_text()

    def test_path_option(self, tmp_path):
        report = initialize_world("Elsewhere", path=tmp_path / "other" / "E")
        assert report.world.root == tmp_path / "other" / "E" and (tmp_path / "other" / "E" / "config").is_dir()

    def test_existing_world_gets_only_missing_keys(self, tmp_path):
        root = tmp_path / "map_data" / "Ettrial"
        (root / "config" / "settings").mkdir(parents=True)
        (root / "config" / "settings" / "tuning.yml").write_text("vectorize:\n  MIN_AREA: 4.0\nwind:\n  WIND_SHEAR: 0.3\n")
        report = initialize_world("Ettrial", to_file=False)
        tuning = next(f for f in report.files if f.name == "tuning.yml")
        assert "vectorize.MIN_POINTS" in tuning.added and tuning.extra == ["wind"]
        assert report.pipeline.cfg.get_float("vectorize.MIN_AREA") == 4.0
        assert report.pipeline.cfg.get_float("wind.WIND_SHEAR") == 0.3

    def test_rerun_changes_nothing(self):
        initialize_world("Fresh", to_file=False)
        report = initialize_world("FRESH", to_file=False)
        assert report.world.name == "Fresh" and not report.changed

    def test_bad_definitions_fail_after_writing(self, tmp_path):
        root = tmp_path / "map_data" / "Broken"
        (root / "config" / "definitions").mkdir(parents=True)
        (root / "config" / "definitions" / "class_run_scheme.yml").write_text(
            "run_scheme:\n  base: {odd: 99, even: 1, none: -1}\n  terrain: {odd: 0, even: 1, none: -1}\n"
            "  climate: {odd: 0, even: 1, none: -1}\n"
        )
        with pytest.raises(ValueError, match="problem"):
            initialize_world("Broken", to_file=False)
        assert (root / "config" / "settings" / "world.yml").is_file()

    def test_name_must_be_plain(self):
        with pytest.raises(ValueError, match="plain name"):
            initialize_world("a/b", dry_run=True)

    def test_no_map_data_needs_path(self, isolated):
        isolated.write_text("worlds: {}\n")
        with pytest.raises(ValueError, match="MAP_DATA"):
            initialize_world("Fresh", dry_run=True)


# --- commands ----------------------------------------------------------------------

class TestCommands:

    runner = CliRunner()

    def invoke(self, *args: str):
        from mapcreator.cli.__main__ import app
        return self.runner.invoke(app, list(args))

    def test_initialize_worlds_use(self, tmp_path):
        assert self.invoke("initialize", "Ettrial").exit_code == 0
        assert self.invoke("initialize", "Sandbox").exit_code == 0
        result = self.invoke("use", "sandbox")
        assert result.exit_code == 0 and "Default world: Sandbox" in result.output
        listing = self.invoke("worlds").output
        assert "* Sandbox" in listing and "  Ettrial" in listing

    def test_dry_run_prints_plan(self):
        result = self.invoke("initialize", "Fresh", "--dry-run")
        assert result.exit_code == 0 and "would create" in result.output and "nothing written" in result.output

    def test_command_runs_on_current_world(self, tmp_path):
        self.invoke("initialize", "Ettrial")
        self.invoke("use", "Ettrial")
        make_sketch(tmp_path / "map_data" / "Ettrial")
        from mapcreator.cli.app import start_run
        p = start_run("extract_sketch", "extract-image", resolve_fetchables=True)
        assert p.dirs.world.root == tmp_path / "map_data" / "Ettrial"
        assert p.transfers.fetchables.sketch_image.path.name == "sketch_20261211.png"

    def test_command_updates_outdated_world_and_warns(self, tmp_path):
        self.invoke("initialize", "Ettrial")
        root = tmp_path / "map_data" / "Ettrial"
        make_sketch(root)
        tuning = root / "config" / "settings" / "tuning.yml"
        tuning.write_text("vectorize:\n  MIN_AREA: 4.0   # mine\nwind:\n  WIND_SHEAR: 0.3\n")
        (root / "config" / "settings" / "run.yml").unlink()
        from mapcreator.cli.app import start_run
        p = start_run("extract_sketch", "extract-image", world="ettrial")
        text = tuning.read_text()
        assert "MIN_AREA: 4.0   # mine" in text and "MIN_POINTS" in text and "WIND_SHEAR: 0.3" in text
        assert p.cfg.get_float("vectorize.MIN_AREA") == 4.0 and p.cfg.get_bool("sketch.SAVE_STEPS") is False
        assert (root / "config" / "settings" / "run.yml").is_file()
        log = p.log_path.read_text()
        assert "settings/tuning.yml: added" in log and "settings/run.yml: was missing" in log

    def test_extract_all_writes_the_stage_layout(self, tmp_path):
        """Every output goes where stages/extract_sketch.yml says, with no timestamps."""
        import cv2
        import numpy as np
        self.invoke("initialize", "Ettrial")
        root = tmp_path / "map_data" / "Ettrial"
        img = np.full((160, 160), 225, dtype=np.uint8)
        cv2.circle(img, (80, 80), 50, 40, 2)            # an island
        cv2.circle(img, (80, 80), 18, 40, 2)            # a lake in it
        img[5, 5] = 200
        (root / "sources" / "sketches").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / "sources" / "sketches" / "sketch_1.png"), img)
        out = root / "generated" / "extract-sketch"
        result = self.invoke("extract-all", "--world", "ettrial")
        assert result.exit_code == 0, result.output
        files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
        assert files == [
            "masks/sketch_1_land.png", "masks/sketch_1_outline.png",
            "rasters/base_class.tif", "rasters/climate_class.tif", "rasters/terrain_class.tif",
            "vectors/even.geojson",
            "vectors/labeled/base.geojson", "vectors/labeled/climate.geojson", "vectors/labeled/terrain.geojson",
            "vectors/odd.geojson",
        ]
        assert not [p for p in (root / "generated").iterdir() if p.is_file()]    # nothing loose in generated/
        again = self.invoke("extract-all", "--world", "ettrial")    # a second run overwrites
        assert again.exit_code == 0 and sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == files

    def test_extract_all_without_outputs_writes_nothing(self, tmp_path):
        import cv2
        import numpy as np
        from mapcreator.cli.app import start_run
        from mapcreator.config.models import extract_config_from_pipeline
        from mapcreator.extract.sketch import workflow
        self.invoke("initialize", "Ettrial")
        root = tmp_path / "map_data" / "Ettrial"
        img = np.full((120, 120), 225, dtype=np.uint8)
        cv2.circle(img, (60, 60), 35, 40, 2)
        img[5, 5] = 200
        (root / "sources" / "sketches").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / "sources" / "sketches" / "sketch_1.png"), img)
        cfg = extract_config_from_pipeline(start_run("extract_sketch", "extract-all", world="ettrial"))
        cfg.outputs = None
        assert workflow.extract_all(cfg.image, cfg) == {}
        assert not (root / "generated" / "extract-sketch").exists()

    def test_save_steps_flag(self, tmp_path):
        import cv2
        import numpy as np
        self.invoke("initialize", "Ettrial")
        self.invoke("use", "Ettrial")
        root = tmp_path / "map_data" / "Ettrial"
        img = np.full((120, 120), 225, dtype=np.uint8)
        cv2.circle(img, (60, 60), 35, 40, 2)
        img[5, 5] = 200
        (root / "sources" / "sketches").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / "sources" / "sketches" / "sketch_20261212.png"), img)
        result = self.invoke("extract-image", "--save-steps")
        assert result.exit_code == 0, result.output
        steps = root / "generated" / "extract-sketch" / "steps" / "sketch_20261212"
        assert (steps / "01_grayscale.png").is_file()


    def test_edited_outline_replaces_tracing(self, tmp_path):
        """A gap in the sketch floods the land; closing it in the edited outline fixes it."""
        import cv2
        import numpy as np
        self.invoke("initialize", "Ettrial")
        self.invoke("use", "Ettrial")
        root = tmp_path / "map_data" / "Ettrial"
        img = np.full((160, 160), 225, dtype=np.uint8)
        cv2.circle(img, (80, 80), 50, 40, 2)
        img[25:40, 75:86] = 225                                      # a gap in the coast
        img[5, 5] = 200
        (root / "sources" / "sketches").mkdir(parents=True, exist_ok=True)
        sketch = root / "sources" / "sketches" / "sketch_1.png"
        cv2.imwrite(str(sketch), img)
        masks = root / "generated" / "extract-sketch" / "masks"
        edited = root / "edits" / "outlines" / "sketch_1_outline.png"

        assert self.invoke("extract-image").exit_code == 0
        assert (cv2.imread(str(masks / "sketch_1_land.png"), 0) > 127).mean() < 0.05   # flooded

        assert self.invoke("edit-outline").exit_code == 0             # traces, then copies
        assert edited.is_file()
        outline = cv2.imread(str(edited), 0)
        cv2.circle(outline, (80, 30), 12, 255, -1)                    # close the gap, as in GIMP
        cv2.imwrite(str(edited), outline)
        import os
        os.utime(sketch, (1, 1))                                      # the sketch is older than the edit

        result = self.invoke("extract-image")
        assert result.exit_code == 0, result.output
        assert "Using your edited outline" in result.output and "changed after" not in result.output
        assert (cv2.imread(str(masks / "sketch_1_land.png"), 0) > 127).mean() > 0.2

        assert self.invoke("extract-image", "--trace").exit_code == 0  # --trace ignores the edit
        assert (cv2.imread(str(masks / "sketch_1_land.png"), 0) > 127).mean() < 0.05
        assert self.invoke("edit-outline").exit_code != 0             # won't clobber an edit
        assert self.invoke("edit-outline", "--overwrite").exit_code == 0


    def test_each_command_writes_its_own_products(self, tmp_path):
        import cv2
        import numpy as np
        self.invoke("initialize", "Ettrial")
        self.invoke("use", "Ettrial")
        root = tmp_path / "map_data" / "Ettrial"
        img = np.full((120, 120), 225, dtype=np.uint8)
        cv2.circle(img, (60, 60), 35, 40, 2)
        img[5, 5] = 200
        (root / "sources" / "sketches").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / "sources" / "sketches" / "sketch_1.png"), img)
        out = root / "generated" / "extract-sketch"

        def produced(*args: str) -> list[str]:
            import shutil
            shutil.rmtree(out, ignore_errors=True)
            result = self.invoke(*args)
            assert result.exit_code == 0, result.output
            return sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())

        rasters = ["rasters/base_class.tif", "rasters/climate_class.tif", "rasters/terrain_class.tif"]
        vectors = ["vectors/even.geojson", "vectors/labeled/base.geojson", "vectors/labeled/climate.geojson",
                   "vectors/labeled/terrain.geojson", "vectors/odd.geojson"]
        assert produced("extract-outline") == ["masks/sketch_1_outline.png"]
        assert produced("extract-image") == ["masks/sketch_1_land.png", "masks/sketch_1_outline.png"]
        assert produced("extract-vector") == ["masks/sketch_1_land.png", *vectors]
        assert produced("extract-raster") == ["masks/sketch_1_land.png", *rasters]
        everything = ["masks/sketch_1_land.png", "masks/sketch_1_outline.png", *rasters, *vectors]
        assert produced("extract-all") == sorted(everything)

    def test_extract_outline_passes_an_edited_outline_through(self, tmp_path):
        import cv2
        import numpy as np
        self.invoke("initialize", "Ettrial")
        self.invoke("use", "Ettrial")
        root = tmp_path / "map_data" / "Ettrial"
        img = np.full((120, 120), 225, dtype=np.uint8)
        cv2.circle(img, (60, 60), 35, 40, 2)
        img[5, 5] = 200
        (root / "sources" / "sketches").mkdir(parents=True, exist_ok=True)
        sketch = root / "sources" / "sketches" / "sketch_1.png"
        cv2.imwrite(str(sketch), img)
        edited = root / "edits" / "outlines" / "sketch_1_outline.png"
        edited.parent.mkdir(parents=True)
        mine = np.zeros((120, 120), np.uint8)
        cv2.rectangle(mine, (20, 20), (100, 100), 255, 1)
        cv2.imwrite(str(edited), mine)
        import os
        os.utime(sketch, (1, 1))
        assert self.invoke("extract-outline").exit_code == 0
        written = cv2.imread(str(root / "generated" / "extract-sketch" / "masks" / "sketch_1_outline.png"), 0)
        assert (written == mine).all()                                  # outline of an outline: itself


    def test_outline_input_needs_the_flag(self, tmp_path):
        """Hard-edged line art reads as a land mask unless marked with --outline."""
        import cv2
        import numpy as np
        self.invoke("initialize", "Ettrial")
        self.invoke("use", "Ettrial")
        root = tmp_path / "map_data" / "Ettrial"
        art = np.full((200, 200), 255, np.uint8)
        cv2.circle(art, (100, 100), 60, 0, 2)                         # pure black line on white
        (root / "sources" / "sketches").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / "sources" / "sketches" / "sketch_1.png"), art)
        masks = root / "generated" / "extract-sketch" / "masks"

        def land_share() -> float:
            return float((cv2.imread(str(masks / "sketch_1_land.png"), 0) > 127).mean())

        assert self.invoke("extract-image").exit_code == 0
        assert land_share() > 0.9                                      # the paper reads as land
        result = self.invoke("extract-image", "--outline")
        assert result.exit_code == 0, result.output
        assert "Reading the input as an outline" in result.output
        assert 0.2 < land_share() < 0.35                               # the circle is the land

        warned = self.invoke("extract-outline")                        # no flag: no outline, a hint
        assert warned.exit_code == 0 and "--outline" in warned.output
        assert self.invoke("extract-outline", "--outline").exit_code == 0
        written = cv2.imread(str(masks / "sketch_1_outline.png"), 0)
        assert ((written > 127) == (art < 128)).all()                  # the lines, passed through

        assert self.invoke("edit-outline", "--outline").exit_code == 0
        edited = root / "edits" / "outlines" / "sketch_1_outline.png"
        assert ((cv2.imread(str(edited), 0) > 127) == (art < 128)).all()

        tuning = root / "config" / "settings" / "tuning.yml"
        tuning.write_text(tuning.read_text().replace("INPUT_IS_OUTLINE: false", "INPUT_IS_OUTLINE: true"))
        edited.unlink()
        assert self.invoke("extract-image").exit_code == 0             # the setting does the same
        assert 0.2 < land_share() < 0.35
