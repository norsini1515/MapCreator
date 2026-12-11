"""
Tests for the config layer: ConfigParser (read -> include-merge -> ${...}
interpolation -> InputConfig) and InputConfig's typed accessors.

Independent of the machine by construction: every test writes YAML to tmp_path
and passes the runtime values as a plain dict. No os.environ, no network.

tests/test_config.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mapcreator.environ.config_parser import ConfigParser
from mapcreator.environ.input_config import (
    ConfigKeyError,
    ConfigTypeError,
    InputConfig,
)


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def write_yaml(directory: Path, name: str, content: str) -> Path:
    """Write a YAML file into `directory` and return its path."""
    path = directory / name
    path.write_text(content, encoding="utf-8")
    return path


@pytest.fixture
def parse(tmp_path):
    """
    Return a helper: parse(content, *, env=None, name=...) -> InputConfig.
    Writes `content` to tmp_path and parses it.
    """
    def _parse(content: str, *, env=None, name: str = "inputs.yml") -> InputConfig:
        path = write_yaml(tmp_path, name, content)
        return ConfigParser(env=env).parse(path)

    return _parse


# ===========================================================================
# InputConfig: typed accessors
# ===========================================================================

class TestInputConfigAccessors:

    def test_get_str(self):
        cfg = InputConfig({"NAME": "mapcreator", "EPOCH": 2607})
        assert cfg.get_str("NAME") == "mapcreator"
        assert cfg.get_str("EPOCH") == "2607"        # coerced to str

    def test_get_int(self):
        cfg = InputConfig({"N": "1000", "M": 5})
        assert cfg.get_int("N") == 1000
        assert cfg.get_int("M") == 5

    def test_get_float(self):
        cfg = InputConfig({"TOL": "0.49", "X": 1})
        assert cfg.get_float("TOL") == pytest.approx(0.49)
        assert cfg.get_float("X") == pytest.approx(1.0)

    @pytest.mark.parametrize("truthy", ["true", "True", "1", "yes", "on", True])
    def test_get_bool_true(self, truthy):
        assert InputConfig({"F": truthy}).get_bool("F") is True

    @pytest.mark.parametrize("falsy", ["false", "False", "0", "no", "off", "", False])
    def test_get_bool_false(self, falsy):
        assert InputConfig({"F": falsy}).get_bool("F") is False

    def test_get_bool_rejects_string_false_correctly(self):
        # The footgun get_bool exists to prevent: bool("False") is True.
        assert InputConfig({"F": "False"}).get_bool("F") is False

    def test_get_path(self):
        cfg = InputConfig({"P": "/data/mapcreator/logs"})
        assert cfg.get_path("P") == Path("/data/mapcreator/logs")

    def test_get_path_already_path(self):
        cfg = InputConfig({"P": Path("/data/mapcreator")})
        assert cfg.get_path("P") == Path("/data/mapcreator")

    def test_get_list_native(self):
        cfg = InputConfig({"R": ["navy", "steelblue"]})
        assert cfg.get_list("R") == ["navy", "steelblue"]

    def test_get_list_delimited(self):
        cfg = InputConfig({"R": "navy; steelblue ;teal"})
        assert cfg.get_list("R", sep=";") == ["navy", "steelblue", "teal"]

    def test_get_list_delimited_drops_empties(self):
        cfg = InputConfig({"R": "navy;;steelblue;"})
        assert cfg.get_list("R", sep=";") == ["navy", "steelblue"]

    def test_get_list_single_int_with_sep(self):
        # YAML reads a lone `WORLD_EPOCH: 2611` as an int.
        cfg = InputConfig({"P": 2611})
        assert cfg.get_list("P", sep=" ") == ["2611"]

    def test_get_list_multi_epoch_string_with_sep(self):
        cfg = InputConfig({"P": "2609a 2609b 2609c"})
        assert cfg.get_list("P", sep=" ") == ["2609a", "2609b", "2609c"]

    def test_get_list_int_without_sep_still_raises(self):
        with pytest.raises(ConfigTypeError):
            InputConfig({"P": 2611}).get_list("P")

    def test_get_list_bool_with_sep_still_raises(self):
        with pytest.raises(ConfigTypeError):
            InputConfig({"P": True}).get_list("P", sep=" ")


class TestInputConfigDefaultsAndMissing:

    def test_missing_key_raises(self):
        cfg = InputConfig({})
        with pytest.raises(ConfigKeyError):
            cfg.get_str("NOPE")

    def test_missing_key_with_default(self):
        cfg = InputConfig({})
        assert cfg.get_str("NOPE", "fallback") == "fallback"

    def test_default_none_is_honored(self):
        # The _MISSING sentinel must distinguish "no default" from "default=None".
        cfg = InputConfig({})
        assert cfg.get_str("NOPE", None) == ""      # None -> "" in get_str
        assert cfg.raw("NOPE", None) is None

    def test_contains(self):
        cfg = InputConfig({"A": 1})
        assert "A" in cfg
        assert "B" not in cfg

    def test_require_passes(self):
        InputConfig({"A": 1, "B": 2}).require(["A", "B"])   # no raise

    def test_require_raises_listing_all_misses(self):
        cfg = InputConfig({"A": 1})
        with pytest.raises(ConfigKeyError) as exc:
            cfg.require(["A", "B", "C"])
        assert "B" in str(exc.value) and "C" in str(exc.value)

    def test_require_resolves_like_raw(self):
        # dotted and unique bare names count as present, the same as for raw()
        cfg = InputConfig({"world": {"EPOCH": 2611}, "notes": {"CC": ""}})
        cfg.require(["world.EPOCH", "EPOCH", "CC"])          # no raise
        with pytest.raises(ConfigKeyError, match="world.MISSING"):
            cfg.require(["world.EPOCH", "world.MISSING"])

    def test_require_ambiguous_bare_name_raises(self):
        cfg = InputConfig({"a": {"X": 1}, "b": {"X": 2}})
        with pytest.raises(ConfigKeyError, match="Ambiguous"):
            cfg.require(["X"])

    def test_as_dict_is_a_copy(self):
        cfg = InputConfig({"A": 1})
        d = cfg.as_dict()
        d["A"] = 999
        assert cfg.raw("A") == 1        # mutating the copy doesn't touch cfg


class TestInputConfigTypeErrors:

    def test_get_int_bad_value(self):
        with pytest.raises(ConfigTypeError):
            InputConfig({"N": "not-a-number"}).get_int("N")

    def test_get_float_bad_value(self):
        with pytest.raises(ConfigTypeError):
            InputConfig({"X": "abc"}).get_float("X")

    def test_get_bool_bad_value(self):
        with pytest.raises(ConfigTypeError):
            InputConfig({"F": "maybe"}).get_bool("F")

    def test_get_list_bad_value(self):
        # A bare string with no sep can't become a list.
        with pytest.raises(ConfigTypeError):
            InputConfig({"R": "navy"}).get_list("R")


# ===========================================================================
# ConfigParser: basic parsing
# ===========================================================================

class TestParseBasics:

    def test_flat_values(self, parse):
        cfg = parse(
            """
            world:
              WORLD_EPOCH: "2607"
              MONTH_YEAR: "July 2026"
            notes:
              AUTHOR: "someone@example.com"
            """
        )
        print(cfg)
        # print(cfg.get_str("world.WORLD_EPOCH"))
        print("!", cfg.raw("world")["WORLD_EPOCH"])
        assert cfg.get_str("world.WORLD_EPOCH") == "2607" or \
               cfg.raw("world")["WORLD_EPOCH"] == "2607"

    def test_native_types_preserved(self, parse):
        # No os.environ round-trip -> YAML types survive to the accessor.
        cfg = parse(
            """
            terrain:
              MAX_PASSES: 1000
              SMOOTH_PX: 0.49
              SAVE_POCEAN: true
            """
        )
        proc = cfg.raw("terrain")
        assert proc["MAX_PASSES"] == 1000
        assert proc["SMOOTH_PX"] == pytest.approx(0.49)
        assert proc["SAVE_POCEAN"] is True

    def test_list_survives(self, parse):
        cfg = parse(
            """
            notes:
              AUTHORS:
                - a@example.com
                - b@example.com
            """
        )
        assert cfg.raw("notes")["AUTHORS"] == ["a@example.com", "b@example.com"]

    def test_empty_file(self, parse):
        cfg = parse("")
        assert cfg.as_dict() == {}


class TestParsePathValidation:

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            ConfigParser().parse(tmp_path / "does_not_exist.yml")

    def test_directory_not_file(self, tmp_path):
        with pytest.raises(ValueError):
            ConfigParser().parse(tmp_path)

    def test_wrong_extension(self, tmp_path):
        bad = tmp_path / "inputs.txt"
        bad.write_text("A: 1")
        with pytest.raises(ValueError):
            ConfigParser().parse(bad)

    def test_malformed_yaml(self, tmp_path):
        bad = write_yaml(tmp_path, "bad.yml", "A: [unclosed\n")
        with pytest.raises(ValueError):
            ConfigParser().parse(bad)

    def test_top_level_not_mapping(self, tmp_path):
        bad = write_yaml(tmp_path, "list.yml", "- a\n- b\n")
        with pytest.raises(ValueError):
            ConfigParser().parse(bad)


# ===========================================================================
# ConfigParser: interpolation
# ===========================================================================

class TestInterpolationConfigScope:

    def test_simple_ref(self, parse):
        cfg = parse(
            """
            world:
              EPOCH: "2607"
            paths:
              DIR: "mapcreator/${world.EPOCH}/data"
            """
        )
        assert cfg.raw("paths")["DIR"] == "mapcreator/2607/data"

    def test_chained_ref_order_independent(self, parse):
        # LOG -> LOGDIR -> ROOT, declared out of dependency order on purpose.
        # This is the fixed-point property: single-pass would fail here.
        cfg = parse(
            """
            p:
              LOG: "${p.LOGDIR}/run.log"
              LOGDIR: "${p.ROOT}/logs"
              ROOT: "/data/mapcreator"
            """
        )
        assert cfg.raw("p")["LOG"] == "/data/mapcreator/logs/run.log"

    def test_unresolved_ref_is_strict(self, parse):
        with pytest.raises(KeyError):
            parse(
                """
                p:
                  X: "${p.DOES_NOT_EXIST}/foo"
                """
            )

    def test_cycle_detected(self, parse):
        with pytest.raises(KeyError):
            parse(
                """
                p:
                  A: "${p.A}"
                  B: "${p.B}"
                """
            )
        with pytest.raises(ValueError):
            parse(
                """
                p:
                    A: "${p.A}x"
                    B: "${p.B}"
                """
            )


class TestInterpolationEnvScope:

    def test_env_ref_resolves(self, parse):
        cfg = parse(
            """
            paths:
              LOGDIR: "${env.LOGDIR}/${env.USER}"
            """,
            env={"LOGDIR": "/data/logs", "USER": "builder"},
        )
        assert cfg.raw("paths")["LOGDIR"] == "/data/logs/builder"

    def test_env_ref_missing_is_strict(self, parse):
        with pytest.raises(KeyError):
            parse(
                """
                paths:
                  X: "${env.NOT_INJECTED}/foo"
                """,
                env={"USER": "builder"},
            )

    def test_env_ref_with_no_env_raises(self, parse):
        with pytest.raises(KeyError):
            parse(
                """
                paths:
                  X: "${env.USER}"
                """,
            )

    def test_env_and_cfg_mixed(self, parse):
        # ${env.*} (env) and ${cfg.key} (self) resolve together.
        cfg = parse(
            """
            world:
              EPOCH: "2607"
            paths:
              DIR: "${env.DATADIR}/${world.EPOCH}/out"
            """,
            env={"DATADIR": "/data/data"},
        )
        assert cfg.raw("paths")["DIR"] == "/data/data/2607/out"

    def test_two_users_same_config(self, parse):
        # The runner-independence property: identical config, different env,
        # correct per-context result. No branching in the config itself.
        template = """
        paths:
          HOME: "${env.USER}/mapcreator"
        """
        builder = parse(template, env={"USER": "builder"})
        local = parse(template, env={"USER": "nick"})
        assert builder.raw("paths")["HOME"] == "builder/mapcreator"
        assert local.raw("paths")["HOME"] == "nick/mapcreator"


class TestInterpolationInLists:

    def test_refs_resolve_inside_lists(self, parse):
        cfg = parse(
            """
            world:
              EPOCH: "2607"
            notes:
              SUBJECTS:
                - "Ettrial ${world.EPOCH} ready"
                - "static subject"
            """
        )
        assert cfg.raw("notes")["SUBJECTS"] == [
            "Ettrial 2607 ready",
            "static subject",
        ]


# ===========================================================================
# ConfigParser: include
# ===========================================================================

class TestInclude:

    def test_child_overrides_base(self, tmp_path):
        write_yaml(tmp_path, "defaults.yml", "terrain:\n  SMOOTH_PX: 1e-6\n  MAX_PASSES: 1000\n")
        child = write_yaml(
            tmp_path, "stage.yml",
            "include: ./defaults.yml\nterrain:\n  SMOOTH_PX: 0.49\n",
        )
        proc = ConfigParser().parse(child).raw("terrain")
        assert proc["SMOOTH_PX"] == pytest.approx(0.49)     # child wins
        assert proc["MAX_PASSES"] == 1000               # base preserved

    def test_deep_merge_across_sections(self, tmp_path):
        write_yaml(tmp_path, "base.yml", "a:\n  X: 1\n  Y: 2\nb:\n  Z: 3\n")
        child = write_yaml(tmp_path, "child.yml", "include: ./base.yml\na:\n  Y: 20\n")
        cfg = ConfigParser().parse(child)
        assert cfg.raw("a") == {"X": 1, "Y": 20}    # merged, not replaced
        assert cfg.raw("b") == {"Z": 3}

    def test_multi_level_chain(self, tmp_path):
        write_yaml(tmp_path, "grand.yml", "p:\n  ROOT: /data\n")
        write_yaml(tmp_path, "parent.yml", "include: ./grand.yml\np:\n  SUB: sub\n")
        child = write_yaml(tmp_path, "child.yml", "include: ./parent.yml\np:\n  LEAF: leaf\n")
        assert ConfigParser().parse(child).raw("p") == {"ROOT": "/data", "SUB": "sub", "LEAF": "leaf"}

    def test_list_of_includes_later_wins(self, tmp_path):
        write_yaml(tmp_path, "one.yml", "p:\n  A: one\n  B: one\n")
        write_yaml(tmp_path, "two.yml", "p:\n  B: two\n  C: two\n")
        child = write_yaml(tmp_path, "child.yml", "include:\n  - ./one.yml\n  - ./two.yml\np:\n  C: child\n")
        assert ConfigParser().parse(child).raw("p") == {"A": "one", "B": "two", "C": "child"}

    def test_lists_outside_dirs_are_replaced(self, tmp_path):
        write_yaml(tmp_path, "base.yml", "notes:\n  TO: [a, b]\n")
        child = write_yaml(tmp_path, "child.yml", "include: ./base.yml\nnotes:\n  TO: [c]\n")
        assert ConfigParser().parse(child).raw("notes")["TO"] == ["c"]

    def test_dirs_lists_merge_by_name(self, tmp_path):
        write_yaml(
            tmp_path, "base.yml",
            "dirs:\n"
            "  world:\n"
            "    - {name: root, dir: /data/p}\n"
            "    - {name: logs, parent: root, dir: logs}\n"
            "  extra:\n"
            "    - {dir: notes}\n",
        )
        child = write_yaml(
            tmp_path, "child.yml",
            "include: ./base.yml\n"
            "dirs:\n"
            "  world:\n"
            "    - {name: logs, parent: root, dir: run_logs}\n"     # same name: replaces in place
            "    - {name: data, parent: root, dir: data}\n"         # new name: appended
            "  extra:\n"
            "    - {dir: more_notes}\n",
        )
        dirs = ConfigParser().parse(child).raw("dirs")
        assert dirs["world"] == [
            {"name": "root", "dir": "/data/p"},
            {"name": "logs", "parent": "root", "dir": "run_logs"},
            {"name": "data", "parent": "root", "dir": "data"},
        ]
        assert len(dirs["extra"]) == 2              # entries without a name are appended

    def test_include_then_interpolate(self, tmp_path):
        # Base provides ROOT; child references it. Resolution happens after
        # the merge, so cross-file refs work.
        write_yaml(tmp_path, "base.yml", "p:\n  ROOT: /data/mapcreator\n")
        child = write_yaml(tmp_path, "child.yml", "include: ./base.yml\np:\n  LOGDIR: ${p.ROOT}/logs\n")
        assert ConfigParser().parse(child).raw("p")["LOGDIR"] == "/data/mapcreator/logs"

    def test_same_file_by_two_routes_is_not_circular(self, tmp_path):
        write_yaml(tmp_path, "shared.yml", "p:\n  S: 1\n")
        write_yaml(tmp_path, "a.yml", "include: ./shared.yml\np:\n  A: 1\n")
        write_yaml(tmp_path, "b.yml", "include: ./shared.yml\np:\n  B: 1\n")
        child = write_yaml(tmp_path, "child.yml", "include:\n  - ./a.yml\n  - ./b.yml\n")
        assert ConfigParser().parse(child).raw("p") == {"S": 1, "A": 1, "B": 1}

    def test_missing_include_raises(self, tmp_path):
        child = write_yaml(tmp_path, "child.yml", "include: ./nonexistent.yml\nA: 1\n")
        with pytest.raises(FileNotFoundError, match="nonexistent.yml"):
            ConfigParser().parse(child)

    def test_absolute_include_merges(self, tmp_path: Path) -> None:
        # A shared file outside the including file's folder, named by absolute path.
        shared_dir = tmp_path / "shared" / "palettes"
        shared_dir.mkdir(parents=True)
        shared = write_yaml(shared_dir, "palettes.yml", "palettes:\n  OCEAN: navy;steelblue\n")
        repo_dir = tmp_path / "repo"
        repo_dir.mkdir()
        child = write_yaml(
            repo_dir, "child.yml",
            f"include: {shared}\nstyle:\n  AUTHORS: ${{palettes.OCEAN}}\n",
        )
        cfg = ConfigParser().parse(child)
        assert cfg.raw("palettes") == {"OCEAN": "navy;steelblue"}
        assert cfg.get_str("AUTHORS") == "navy;steelblue"

    def test_absolute_include_from_an_included_file(self, tmp_path: Path) -> None:
        # The defaults file includes the shared file; a stage file includes the defaults.
        shared = write_yaml(tmp_path, "palettes.yml", "palettes:\n  LAND: teal\n")
        repo_dir = tmp_path / "repo"
        repo_dir.mkdir()
        write_yaml(repo_dir, "defaults.yml", f"include: {shared}\nstyle:\n  CC: ${{palettes.LAND}}\n")
        child = write_yaml(repo_dir, "child.yml", "include: ./defaults.yml\np:\n  A: 1\n")
        assert ConfigParser().parse(child).get_str("CC") == "teal"

    def test_absolute_and_relative_includes_in_one_list(self, tmp_path: Path) -> None:
        shared = write_yaml(tmp_path, "shared.yml", "p:\n  S: shared\n  W: shared\n")
        repo_dir = tmp_path / "repo"
        repo_dir.mkdir()
        write_yaml(repo_dir, "local.yml", "p:\n  W: local\n")
        child = write_yaml(repo_dir, "child.yml", f"include:\n  - {shared}\n  - ./local.yml\n")
        assert ConfigParser().parse(child).raw("p") == {"S": "shared", "W": "local"}

    def test_including_file_wins_over_absolute_include(self, tmp_path: Path) -> None:
        shared = write_yaml(tmp_path, "palettes.yml", "palettes:\n  OCEAN: navy\n  LAND: teal\n")
        repo_dir = tmp_path / "repo"
        repo_dir.mkdir()
        child = write_yaml(repo_dir, "child.yml", f"include: {shared}\npalettes:\n  OCEAN: crimson\n")
        assert ConfigParser().parse(child).raw("palettes") == {"OCEAN": "crimson", "LAND": "teal"}

    def test_missing_absolute_include_raises(self, tmp_path: Path) -> None:
        missing = tmp_path / "nowhere" / "palettes.yml"
        child = write_yaml(tmp_path, "child.yml", f"include: {missing}\nA: 1\n")
        with pytest.raises(FileNotFoundError, match="palettes.yml"):
            ConfigParser().parse(child)

    def test_env_reference_in_include_path(self, tmp_path: Path) -> None:
        # Each machine has its own copy; DATA_ROOT picks the one for this run.
        for env, who in (("laptop", "crimson"), ("desktop", "steelblue")):
            env_dir = tmp_path / env / "shared" / "palettes"
            env_dir.mkdir(parents=True)
            write_yaml(env_dir, "palettes.yml", f"palettes:\n  OCEAN: {who}\n")
        repo_dir = tmp_path / "repo"
        repo_dir.mkdir()
        child = write_yaml(
            repo_dir, "child.yml",
            "include: ${env.DATA_ROOT}/shared/palettes/palettes.yml\n"
            "style:\n  AUTHORS: ${palettes.OCEAN}\n",
        )
        laptop = ConfigParser(env={"DATA_ROOT": str(tmp_path / "laptop")}).parse(child)
        desktop = ConfigParser(env={"DATA_ROOT": str(tmp_path / "desktop")}).parse(child)
        assert laptop.get_str("AUTHORS") == "crimson"
        assert desktop.get_str("AUTHORS") == "steelblue"

    def test_env_reference_in_relative_include_path(self, tmp_path: Path) -> None:
        write_yaml(tmp_path, "palette_test.yml", "p:\n  A: test\n")
        child = write_yaml(tmp_path, "child.yml", "include: ./palette_${env.WORLD}.yml\n")
        cfg = ConfigParser(env={"WORLD": "test"}).parse(child)
        assert cfg.raw("p") == {"A": "test"}

    def test_missing_env_key_in_include_path_raises(self, tmp_path: Path) -> None:
        child = write_yaml(tmp_path, "child.yml", "include: ${env.DATA_ROOT}/palettes.yml\nA: 1\n")
        with pytest.raises(KeyError, match="DATA_ROOT"):
            ConfigParser(env={}).parse(child)

    def test_own_value_in_include_path(self, tmp_path: Path) -> None:
        (tmp_path / "pal").mkdir()
        write_yaml(tmp_path / "pal", "palettes.yml", "COLOR: navy\n")
        child = write_yaml(
            tmp_path, "child.yml",
            f"include: ${{p.ROOT}}/palettes.yml\np:\n  ROOT: {(tmp_path / 'pal').as_posix()}\n",
        )
        assert ConfigParser().parse(child).get_str("COLOR") == "navy"


class TestIncludeByConfigValue:
    """Include paths that follow config values (e.g. a world's own folder) and globs."""

    def world(self, tmp_path: Path, **files: str) -> Path:
        root = tmp_path / "Ettrial"
        (root / "config").mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            write_yaml(root / "config", f"{name}.yml", text)
        return root

    def test_value_from_an_earlier_include(self, tmp_path: Path) -> None:
        root = self.world(tmp_path, world="world:\n  NAME: Ettrial\n")
        write_yaml(tmp_path, "world_root.yml", f"WORLD_ROOT: {root.as_posix()}\n")
        stage = write_yaml(tmp_path, "stage.yml", (
            "include:\n  - ./world_root.yml\n  - ${WORLD_ROOT}/config/*.yml\n"
        ))
        assert ConfigParser().parse(stage).get_str("world.NAME") == "Ettrial"

    def test_base_value_reaches_include_paths(self, tmp_path: Path) -> None:
        root = self.world(tmp_path, world="world:\n  NAME: Ettrial\n")
        stage = write_yaml(tmp_path, "stage.yml", "include: ${WORLD_ROOT}/config/*.yml\n")
        cfg = ConfigParser().parse(stage, base={"WORLD_ROOT": root.as_posix()})
        assert cfg.get_str("world.NAME") == "Ettrial" and cfg.get_str("WORLD_ROOT") == root.as_posix()

    def test_file_value_beats_base_value(self, tmp_path: Path) -> None:
        root = self.world(tmp_path, world="world:\n  NAME: Ettrial\n")
        stage = write_yaml(tmp_path, "stage.yml", (
            f"include: ${{WORLD_ROOT}}/config/*.yml\nWORLD_ROOT: {root.as_posix()}\n"
        ))
        cfg = ConfigParser().parse(stage, base={"WORLD_ROOT": (tmp_path / "other").as_posix()})
        assert cfg.get_str("world.NAME") == "Ettrial" and cfg.get_str("WORLD_ROOT") == root.as_posix()

    def test_glob_merges_in_name_order_and_world_wins_over_defaults(self, tmp_path: Path) -> None:
        root = self.world(
            tmp_path,
            a_world="grid:\n  XMAX: 3800\n",
            b_tuning="grid:\n  XMAX: 4000\nvectorize:\n  MIN_AREA: 4.0\n",
        )
        (tmp_path / "defaults").mkdir()
        write_yaml(tmp_path / "defaults", "tuning.yml", "grid:\n  XMAX: 1000\n  YMAX: 1000\nvectorize:\n  MIN_AREA: 2\n")
        stage = write_yaml(tmp_path, "stage.yml", (
            "include:\n  - ./defaults/*.yml\n  - ${WORLD_ROOT}/config/*.yml\n"
            f"WORLD_ROOT: {root.as_posix()}\n"
        ))
        cfg = ConfigParser().parse(stage)
        assert cfg.get_int("grid.XMAX") == 4000          # b_tuning after a_world
        assert cfg.get_int("grid.YMAX") == 1000          # default kept
        assert cfg.get_float("vectorize.MIN_AREA") == 4.0

    def test_glob_with_no_matches_is_fine(self, tmp_path: Path) -> None:
        root = self.world(tmp_path)                      # empty config/ folder
        stage = write_yaml(tmp_path, "stage.yml", (
            f"include: ${{WORLD_ROOT}}/config/*.yml\nWORLD_ROOT: {root.as_posix()}\nA: 1\n"
        ))
        assert ConfigParser().parse(stage).get_int("A") == 1

    def test_outer_file_value_reaches_nested_include(self, tmp_path: Path) -> None:
        """A local file that includes the stage can point WORLD_ROOT elsewhere."""
        repo_world = self.world(tmp_path / "repo_default", world="world:\n  NAME: Default\n")
        local_world = self.world(tmp_path / "local", world="world:\n  NAME: Local\n")
        write_yaml(tmp_path, "world_root.yml", f"WORLD_ROOT: {repo_world.as_posix()}\n")
        write_yaml(tmp_path, "stage.yml", (
            "include:\n  - ./world_root.yml\n  - ${WORLD_ROOT}/config/*.yml\n"
        ))
        local = write_yaml(tmp_path, "local.yml", (
            f"include: ./stage.yml\nWORLD_ROOT: {local_world.as_posix()}\n"
        ))
        cfg = ConfigParser().parse(local)
        assert cfg.get_str("world.NAME") == "Local"
        assert cfg.get_str("WORLD_ROOT") == local_world.as_posix()

    def test_value_that_refers_to_another_value(self, tmp_path: Path) -> None:
        root = self.world(tmp_path, world="world:\n  NAME: Ettrial\n")
        stage = write_yaml(tmp_path, "stage.yml", (
            "include: ${WORLD_ROOT}/config/world.yml\n"
            f"BASE: {tmp_path.as_posix()}\nWORLD_ROOT: ${{BASE}}/Ettrial\n"
        ))
        assert ConfigParser().parse(stage).get_str("world.NAME") == "Ettrial"

    def test_later_include_value_is_not_visible_to_earlier_entry(self, tmp_path: Path) -> None:
        root = self.world(tmp_path, world="A: 1\n")
        write_yaml(tmp_path, "world_root.yml", f"WORLD_ROOT: {root.as_posix()}\n")
        stage = write_yaml(tmp_path, "stage.yml", (
            "include:\n  - ${WORLD_ROOT}/config/*.yml\n  - ./world_root.yml\n"
        ))
        with pytest.raises(KeyError, match="WORLD_ROOT"):
            ConfigParser().parse(stage)

    def test_unknown_value_in_include_path_raises(self, tmp_path: Path) -> None:
        stage = write_yaml(tmp_path, "stage.yml", "include: ${NOPE}/x.yml\nA: 1\n")
        with pytest.raises(KeyError, match="NOPE"):
            ConfigParser().parse(stage)

    def test_dirs_reference_in_include_path_raises(self, tmp_path: Path) -> None:
        stage = write_yaml(tmp_path, "stage.yml", (
            "include: ${dirs.world.root}/x.yml\n"
            f"dirs:\n  world:\n    - {{name: root, dir: {tmp_path.as_posix()}}}\n"
        ))
        with pytest.raises(KeyError, match="Directory references"):
            ConfigParser().parse(stage)

    def test_missing_plain_path_still_raises(self, tmp_path: Path) -> None:
        root = self.world(tmp_path)
        stage = write_yaml(tmp_path, "stage.yml", (
            f"include: ${{WORLD_ROOT}}/config/world.yml\nWORLD_ROOT: {root.as_posix()}\n"
        ))
        with pytest.raises(FileNotFoundError, match="not found"):
            ConfigParser().parse(stage)

    def test_same_file_through_glob_and_path_is_listed_once_per_entry(self, tmp_path: Path) -> None:
        root = self.world(tmp_path, world="world:\n  NAME: Ettrial\n")
        stage = write_yaml(tmp_path, "stage.yml", (
            "include:\n  - ${WORLD_ROOT}/config/*.yml\n  - ${WORLD_ROOT}/config/world.yml\n"
            f"WORLD_ROOT: {root.as_posix()}\n"
        ))
        assert ConfigParser().parse(stage).get_str("world.NAME") == "Ettrial"

    def test_missing_file_after_env_fill_names_both_paths(self, tmp_path: Path) -> None:
        child = write_yaml(tmp_path, "child.yml", "include: ${env.DATA_ROOT}/palettes.yml\nA: 1\n")
        with pytest.raises(FileNotFoundError, match=r"\$\{env.DATA_ROOT\}.*nowhere"):
            ConfigParser(env={"DATA_ROOT": str(tmp_path / "nowhere")}).parse(child)

    def test_circular_include_raises(self, tmp_path):
        write_yaml(tmp_path, "a.yml", "include: ./b.yml\nA: 1\n")
        write_yaml(tmp_path, "b.yml", "include: ./a.yml\nB: 2\n")
        with pytest.raises(ValueError, match="Circular include"):
            ConfigParser().parse(tmp_path / "a.yml")

    def test_duplicate_include_entry_raises(self, tmp_path):
        write_yaml(tmp_path, "base.yml", "A: 1\n")
        child = write_yaml(tmp_path, "child.yml", "include:\n  - ./base.yml\n  - ./base.yml\n")
        with pytest.raises(ValueError, match="more than once"):
            ConfigParser().parse(child)

    def test_retired_extends_key_raises(self, tmp_path):
        write_yaml(tmp_path, "base.yml", "A: 1\n")
        child = write_yaml(tmp_path, "child.yml", "extends: base.yml\nB: 2\n")
        with pytest.raises(ValueError, match="'extends:' in 'child.yml' was removed; use 'include:' instead"):
            ConfigParser().parse(child)

    def test_deprecated_key_in_an_included_file_raises(self, tmp_path, monkeypatch):
        # every loaded file is checked, and DEPRECATED drives it: a new entry needs no parser change
        from mapcreator.environ import keywords
        monkeypatch.setitem(keywords.DEPRECATED, "old_key", "new_key")
        write_yaml(tmp_path, "base.yml", "old_key: 1\n")
        child = write_yaml(tmp_path, "child.yml", "include: ./base.yml\nB: 2\n")
        with pytest.raises(ValueError, match="'old_key:' in 'base.yml' was removed; use 'new_key:' instead"):
            ConfigParser().parse(child)
