"""
Tests for finding the newest input file and for fetchables/deliverables.

tests/test_files.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mapcreator.environ import DirectoryConfig, FilesConfig, InputConfig
from mapcreator.environ.files_config import TransferableNotResolved
from mapcreator.utils.files import identify_latest, identify_latest_file, rank_key


class TestLatest:

    def test_date_in_name_wins(self):
        names = ["baseland_10282025.jpg", "baseland_12182025_1.jpg"]
        assert identify_latest(names, "baseland_*.jpg") == "baseland_12182025_1.jpg"

    def test_version_beats_date(self):
        names = ["Ettrial_v1_20261206.png", "Ettrial_v2_20261201.png"]
        assert identify_latest(names, "Ettrial_*.png") == "Ettrial_v2_20261201.png"

    def test_long_digits_after_v_are_a_date(self):
        assert rank_key("map_v20260728_1357.png")[0] == 0

    def test_no_match_raises(self):
        with pytest.raises(FileNotFoundError):
            identify_latest(["a.png"], "*.jpg")

    def test_mtime_breaks_ties(self, tmp_path):
        old, new = tmp_path / "sketch_a.png", tmp_path / "sketch_b.png"
        old.write_bytes(b""), new.write_bytes(b"")
        os.utime(old, (1_000, 1_000))
        os.utime(new, (2_000, 2_000))
        assert identify_latest_file(tmp_path, "sketch_*.png") == "sketch_b.png"

    def test_folders_are_ignored(self, tmp_path):
        (tmp_path / "sketch_20991231.png").mkdir()
        with pytest.raises(FileNotFoundError):
            identify_latest_file(tmp_path, "sketch_*.png")


def files_config(tmp_path: Path, fetchables: list, deliverables: list | None = None, *, resolve: bool = True) -> FilesConfig:
    cfg = InputConfig({
        "dirs": {"world": [
            {"name": "root", "dir": tmp_path.as_posix()},
            {"name": "generated", "parent": "root", "dir": "generated"},
        ]},
        "fetchables": fetchables,
        "deliverables": deliverables or [],
    })
    return FilesConfig(cfg, DirectoryConfig(cfg), resolve_fetchables=resolve)


class TestFetchables:

    def test_resolves_newest_at_build(self, tmp_path):
        src = tmp_path / "art"
        src.mkdir()
        for n in ("baseland_10282025.jpg", "baseland_12182025_1.jpg"):
            (src / n).write_bytes(b"")
        files = files_config(tmp_path, [{"name": "sketch_image", "glob": "baseland_*.jpg", "location": src.as_posix()}])
        assert files.fetchables.sketch_image.path == src / "baseland_12182025_1.jpg"

    def test_every_miss_is_reported_together(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="2 unresolved") as info:
            files_config(tmp_path, [
                {"name": "a", "glob": "*.png", "location": tmp_path.as_posix()},
                {"name": "b", "glob": "*.jpg", "location": tmp_path.as_posix()},
            ])
        assert "'a'" in str(info.value) and "'b'" in str(info.value)

    def test_location_can_use_the_layout(self, tmp_path):
        (tmp_path / "generated").mkdir()
        (tmp_path / "generated" / "land_mask.png").write_bytes(b"")
        files = files_config(tmp_path, [{"name": "mask", "glob": "*.png", "location": "${dirs.world.generated}"}])
        assert files.fetchables.mask.path == tmp_path / "generated" / "land_mask.png"

    def test_unresolved_path_raises(self, tmp_path):
        files = files_config(tmp_path, [{"name": "a", "glob": "*.png", "location": tmp_path.as_posix()}], resolve=False)
        with pytest.raises(TransferableNotResolved):
            _ = files.fetchables.a.path


class TestDeliverables:

    def test_templated_deliverable(self, tmp_path):
        files = files_config(tmp_path, [], [
            {"name": "class_raster", "filename": "{schema}_class_map.tif", "location": "${dirs.world.generated}"},
        ])
        raster = files.deliverables.class_raster
        raster.format_filename(schema="terrain")
        assert raster.target_path == tmp_path / "generated" / "terrain_class_map.tif"
        assert not raster.resolved
        raster.produced(raster.target_path)
        assert raster.path == raster.target_path and files.deliverables.resolved

    def test_spec_fields_are_fixed(self, tmp_path):
        files = files_config(tmp_path, [], [{"name": "d", "filename": "d.tif", "location": tmp_path.as_posix()}])
        with pytest.raises(AttributeError, match="fixed after construction"):
            files.deliverables.d.location = tmp_path / "elsewhere"
