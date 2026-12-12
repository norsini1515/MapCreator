"""
Tests for the directory layout: DirectoryConfig (pure) and build_directories (disk).

tests/test_directories.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mapcreator.environ import ConfigParser, DirectoryBuildError, DirectoryConfig, InputConfig


def layout(root: Path, *extra: str) -> InputConfig:
    entries = [
        {"name": "root", "dir": root.as_posix()},
        {"name": "generated", "parent": "root", "dir": "generated"},
        {"name": "rasters", "parent": "generated", "dir": "rasters"},
        {"name": "logs", "parent": "root", "dir": "logs"},
    ]
    entries += [{"name": e, "parent": "root", "dir": e} for e in extra]
    return InputConfig({"dirs": {"world": entries}})


class TestModel:

    def test_paths_resolve_parents_first(self, tmp_path):
        dirs = DirectoryConfig(layout(tmp_path))
        assert dirs.world.rasters == tmp_path / "generated" / "rasters"
        assert [e.id for e in dirs.roots] == ["world.root"]
        assert len(dirs) == 4

    def test_child_listed_before_parent_still_resolves(self, tmp_path):
        cfg = InputConfig({"dirs": {"world": [
            {"name": "leaf", "parent": "mid", "dir": "leaf"},
            {"name": "mid", "parent": "root", "dir": "mid"},
            {"name": "root", "dir": tmp_path.as_posix()},
        ]}})
        assert DirectoryConfig(cfg).world.leaf == tmp_path / "mid" / "leaf"

    def test_resolve_references(self, tmp_path):
        dirs = DirectoryConfig(layout(tmp_path))
        assert dirs.resolve("${dirs.world.logs}/run.log") == f"{(tmp_path / 'logs').as_posix()}/run.log"
        assert dirs.resolve("${world.generated}") == (tmp_path / "generated").as_posix()

    def test_unknown_reference_raises(self, tmp_path):
        with pytest.raises(KeyError, match="names no declared directory"):
            DirectoryConfig(layout(tmp_path)).resolve("${dirs.world.nope}")

    @pytest.mark.parametrize("entry, message", [
        ({"name": "x", "dir": "relative"}, "absolute path"),
        ({"name": "x", "parent": "missing", "dir": "x"}, "unknown parent"),
        ({"name": "x", "parent": "root", "dir": "a/b"}, "single folder name"),
        ({"name": "x", "parent": "root", "dir": "x", "permission": "2775"}, "unknown key"),
        ({"name": "1x", "parent": "root", "dir": "x"}, "identifier"),
        ({"name": "x", "parent": "root"}, "'dir' is required"),
    ])
    def test_bad_entries_raise(self, tmp_path, entry, message):
        cfg = InputConfig({"dirs": {"world": [{"name": "root", "dir": tmp_path.as_posix()}, entry]}})
        with pytest.raises(ValueError, match=message):
            DirectoryConfig(cfg)

    def test_parent_cycle_raises(self, tmp_path):
        cfg = InputConfig({"dirs": {"world": [
            {"name": "a", "parent": "b", "dir": "a"},
            {"name": "b", "parent": "a", "dir": "b"},
        ]}})
        with pytest.raises(ValueError, match="Parent cycle"):
            DirectoryConfig(cfg)

    def test_missing_dirs_section_raises(self):
        with pytest.raises(KeyError, match="no 'dirs'"):
            DirectoryConfig(InputConfig({}))

    def test_layout_from_yaml_with_root_variable(self, tmp_path, yaml_writer):
        path = yaml_writer(tmp_path, "dirs.yml", (
            f"WORLD_ROOT: '{(tmp_path / 'Ettrial').as_posix()}'\n"
            "dirs:\n"
            "  world:\n"
            "    - {name: root, dir: '${WORLD_ROOT}'}\n"
            "    - {name: logdir, parent: root, dir: '${env.PROCESS}'}\n"
        ))
        cfg = ConfigParser(env={"PROCESS": "paint"}).parse(path)
        assert DirectoryConfig(cfg).world.logdir == tmp_path / "Ettrial" / "paint"


class TestBuild:

    def test_build_creates_then_is_idempotent(self, tmp_path):
        root = tmp_path / "map_data" / "Ettrial"    # map_data/ doesn't exist yet
        dirs = DirectoryConfig(layout(root))
        changes = dirs.build_directories()
        assert len(changes) == 4
        assert (root / "generated" / "rasters").is_dir()
        assert dirs.build_directories() == []

    def test_dry_run_changes_nothing(self, tmp_path):
        dirs = DirectoryConfig(layout(tmp_path / "w"))
        changes = dirs.build_directories(dry_run=True)
        assert len(changes) == 4 and all(c.startswith("[dry-run]") for c in changes)
        assert not (tmp_path / "w").exists()

    def test_file_in_the_way_raises_and_skips_children(self, tmp_path):
        (tmp_path / "generated").write_text("not a folder")
        dirs = DirectoryConfig(layout(tmp_path))
        with pytest.raises(DirectoryBuildError) as info:
            dirs.build_directories()
        assert len(info.value.failures) == 1          # rasters is skipped, not reported twice
        assert "world.generated" in info.value.failures[0]
        assert (tmp_path / "logs").is_dir()           # the rest still built


class TestSectionRootFromAnotherSection:
    """A section's root can be a folder of an earlier section: ${section.name}."""

    def two_sections(self, root: Path, sources_root: str) -> InputConfig:
        return InputConfig({"dirs": {
            "world": [
                {"name": "root", "dir": root.as_posix()},
                {"name": "sources", "parent": "root", "dir": "sources"},
            ],
            "sources": [
                {"name": "root", "dir": sources_root},
                {"name": "sketches", "parent": "root", "dir": "sketches"},
            ],
        }})

    @pytest.mark.parametrize("ref", ["${world.sources}", "${dirs.world.sources}"])
    def test_root_is_the_named_folder(self, tmp_path, ref):
        dirs = DirectoryConfig(self.two_sections(tmp_path, ref))
        assert dirs.sources.root == dirs.world.sources == tmp_path / "sources"
        assert dirs.sources.sketches == tmp_path / "sources" / "sketches"
        assert dirs.resolve("${dirs.sources.sketches}/a.png") == (tmp_path / "sources" / "sketches" / "a.png").as_posix()

    def test_reference_with_more_path(self, tmp_path):
        dirs = DirectoryConfig(self.two_sections(tmp_path, "${world.sources}/art"))
        assert dirs.sources.root == tmp_path / "sources" / "art"

    def test_later_section_is_unknown(self, tmp_path):
        cfg = InputConfig({"dirs": {
            "sources": [{"name": "root", "dir": "${world.sources}"}],
            "world": [{"name": "root", "dir": tmp_path.as_posix()}, {"name": "sources", "parent": "root", "dir": "sources"}],
        }})
        with pytest.raises(KeyError, match="earlier section"):
            DirectoryConfig(cfg)

    def test_own_section_is_refused(self, tmp_path):
        cfg = InputConfig({"dirs": {"world": [
            {"name": "root", "dir": "${world.other}"},
            {"name": "other", "parent": "root", "dir": "x"},
        ]}})
        with pytest.raises(ValueError, match="own section"):
            DirectoryConfig(cfg)

    def test_only_a_root_may_use_a_reference(self, tmp_path):
        cfg = self.two_sections(tmp_path, "${world.sources}")
        cfg.raw("dirs")["sources"][1]["dir"] = "${world.sources}"
        with pytest.raises(ValueError, match="only a root's dir"):
            DirectoryConfig(cfg)

    def test_shared_folder_is_built_once(self, tmp_path):
        dirs = DirectoryConfig(self.two_sections(tmp_path, "${world.sources}"))
        changes = dirs.build_directories()
        assert sum("sources:" in c or c.endswith("/sources") for c in changes) == 1
        assert (tmp_path / "sources" / "sketches").is_dir()

    def test_parser_leaves_the_reference_for_the_layout(self, tmp_path):
        stage = tmp_path / "stage.yml"
        stage.write_text(
            f"WORLD_ROOT: {tmp_path.as_posix()}\n"
            "world:\n  NAME: x\n"
            "dirs:\n"
            "  world:\n    - {name: root, dir: '${WORLD_ROOT}'}\n    - {name: sources, parent: root, dir: sources}\n"
            "  sources:\n    - {name: root, dir: '${world.sources}'}\n    - {name: sketches, parent: root, dir: sketches}\n"
        )
        dirs = DirectoryConfig(ConfigParser().parse(stage))
        assert dirs.sources.sketches == tmp_path / "sources" / "sketches"
