"""
A world's own settings, and keeping them in step with the repo's defaults.

The repo ships the settings every world starts from: definitions in
config/global/ (class registry, run scheme) and defaults in config/defaults/
(layout, run, world, tuning). `mapc initialize` copies each of them into
<world>/config/. On a world that already has a file, it only adds the keys the
file lacks: nothing the world set is overwritten, and keys the world added
itself are kept and reported. Runs read only the world's files; the repo's
copies are where new keys come from, and the list of keys a run checks for.

mapcreator.world.settings
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml
from ruamel.yaml.comments import CommentedMap
from ruamel.yaml.error import CommentMark
from ruamel.yaml.tokens import CommentToken

from mapcreator import log
from mapcreator.utils.errors import fail
from .registry import yaml_round_trip

logger = log.getLogger(__name__)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
GLOBAL_DIR = CONFIG_DIR / "global"
DEFAULTS_DIR = CONFIG_DIR / "defaults"

WORLD_FILE = "world.yml"
REGISTRY_FILE = "class_registry.yml"


@dataclass
class SettingsFile:
    """What initialize does to one of the world's settings files."""
    name: str
    default: Path
    target: Path
    created: bool = False
    added: list[str] = field(default_factory=list)   # dotted keys copied in from the default
    extra: list[str] = field(default_factory=list)   # dotted keys the default doesn't have
    document: CommentedMap = field(default_factory=CommentedMap)
    text: str | None = None                          # a new file copied as is (keeps its layout)

    @property
    def changed(self) -> bool:
        return self.created or bool(self.added)


def default_files() -> list[Path]:
    """Every file a world gets: global definitions, then defaults, by name."""
    files = sorted(GLOBAL_DIR.glob("*.yml")) + sorted(DEFAULTS_DIR.glob("*.yml"))
    names = [f.name for f in files]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        fail(logger, f"config/global and config/defaults both have {dupes}; a world folder holds one of each.", ValueError)
    return files


def load_settings_document(path: Path) -> CommentedMap:
    """A settings file as an editable document (comments kept)."""
    doc = yaml_round_trip().load(path.read_text(encoding="utf-8"))
    if doc is None:
        return CommentedMap()
    if not isinstance(doc, dict):
        fail(logger, f"{path} must be a mapping at the top level.", ValueError)
    return doc


def save_settings_document(path: Path, doc: CommentedMap) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml_round_trip().dump(doc, fh)


def join_key(prefix: str, key: Any) -> str:
    return f"{prefix}.{key}" if prefix else str(key)


def fill_missing(target: CommentedMap, default: Mapping[str, Any], prefix: str = "") -> list[str]:
    """
    Copy into `target` every key of `default` it lacks, at any depth, and
    return their dotted names. Values `target` already has are never changed;
    lists are values, so they are not merged. A copied key lands after the
    keys that come before it in `default`, and keeps its comment.
    """
    added: list[str] = []
    default_order = list(default.keys())
    for index, (key, value) in enumerate(default.items()):
        here = join_key(prefix, key)
        if key not in target:
            insert_key(target, key, copy.deepcopy(value), insert_position(target, default_order[:index]))
            copy_key_comment(default, target, key)
            added.append(here)
        elif isinstance(value, dict) and isinstance(target[key], dict):
            added.extend(fill_missing(target[key], value, here))
    return added


def insert_position(target: Mapping[str, Any], keys_before: list[Any]) -> int:
    """Where a new key goes: just after the last of `keys_before` that `target` has, else first."""
    order = list(target.keys())
    present = [order.index(k) for k in keys_before if k in target]
    return max(present) + 1 if present else 0


def insert_key(target: Mapping[str, Any], key: Any, value: Any, position: int) -> None:
    """
    Put `key` at `position`, keeping the file's spacing: appended at the end,
    it takes over the blank lines that followed the old last key; put between
    two keys, it is followed by as many blank lines as the key before it.
    """
    if not isinstance(target, CommentedMap):
        target[key] = value  # type: ignore[index]
        return
    order = list(target.keys())
    at_end = position >= len(order)
    target.insert(position, key, value)
    if not order or position == 0:
        return
    before = trailing_owner(target, order[position - 1])
    if at_end:
        move_trailing_blank_lines(before, trailing_owner(target, key))
    else:
        add_blank_lines(trailing_owner(target, key), trailing_blank_lines(before))


def trailing_blank_lines(owner: tuple[CommentedMap, Any]) -> str:
    """The blank lines after a key's own line and comment ('' if none)."""
    owner_map, owner_key = owner
    token = owner_map.ca.items.get(owner_key, [None, None, None, None])[2]
    if token is None:
        return ""
    first_newline = token.value.find("\n")
    blank = token.value[first_newline + 1:] if first_newline >= 0 else ""
    return blank if blank and not blank.strip() else ""


def add_blank_lines(owner: tuple[CommentedMap, Any], blank: str) -> None:
    """Put `blank` (newlines) after a key's own line and comment."""
    if not blank:
        return
    owner_map, owner_key = owner
    slot = owner_map.ca.items.setdefault(owner_key, [None, None, None, None])
    if slot[2] is None:
        slot[2] = CommentToken("\n" + blank, CommentMark(0), None)
    elif not trailing_blank_lines(owner):
        slot[2].value += blank


def trailing_owner(parent: CommentedMap, key: Any) -> tuple[CommentedMap, Any]:
    """The map and key whose comment holds what follows `parent[key]`: the deepest last key."""
    value = parent[key]
    while isinstance(value, CommentedMap) and len(value):
        parent, key = value, list(value.keys())[-1]
        value = parent[key]
    return parent, key


def move_trailing_blank_lines(src: tuple[CommentedMap, Any], dst: tuple[CommentedMap, Any]) -> None:
    """Move the blank lines after src's key (keeping its own comment) to after dst's key."""
    blank = trailing_blank_lines(src)
    if not blank:
        return
    src_map, src_key = src
    token = src_map.ca.items[src_key][2]
    token.value = token.value[: len(token.value) - len(blank)]
    add_blank_lines(dst, blank)


def copy_key_comment(default: Mapping[str, Any], target: Mapping[str, Any], key: Any) -> None:
    """Give `target[key]` the end-of-line comment `default[key]` has, without its blank lines."""
    if not (isinstance(default, CommentedMap) and isinstance(target, CommentedMap)):
        return
    slot = default.ca.items.get(key)
    if not slot or slot[2] is None or not slot[2].value.lstrip(" ").startswith("#"):
        return
    token = copy.deepcopy(slot[2])
    token.value = token.value.split("\n", 1)[0] + "\n"
    existing = target.ca.items.get(key)
    if existing and existing[2] is not None:    # keep blank lines the insert gave it
        token.value += existing[2].value[1:] if existing[2].value.strip() == "" else ""
    target.ca.items.setdefault(key, [None, None, None, None])[2] = token


def extra_keys(target: Mapping[str, Any], default: Mapping[str, Any], prefix: str = "") -> list[str]:
    """Dotted names of keys in `target` that `default` doesn't have (the world's own, or dropped defaults)."""
    extra: list[str] = []
    for key, value in target.items():
        here = join_key(prefix, key)
        if key not in default:
            extra.append(here)
        elif isinstance(value, dict) and isinstance(default[key], dict):
            extra.extend(extra_keys(value, default[key], here))
    return extra


def default_document(path: Path, world_name: str) -> CommentedMap:
    """A default file as the world gets it: world.yml carries the world's name."""
    doc = load_settings_document(path)
    if path.name == WORLD_FILE and isinstance(doc.get("world"), dict):
        doc["world"]["NAME"] = world_name
    return doc


def plan_world_settings(config_dir: Path, world_name: str) -> list[SettingsFile]:
    """What initialize would do to each settings file in `config_dir`; writes nothing."""
    plans: list[SettingsFile] = []
    for default_path in default_files():
        default = default_document(default_path, world_name)
        target_path = config_dir / default_path.name
        plan = SettingsFile(name=default_path.name, default=default_path, target=target_path)
        if not target_path.is_file():
            plan.created = True
            plan.document = default
            if default_path.name != WORLD_FILE:      # world.yml gets the world's name, so it is rewritten
                plan.text = default_path.read_text(encoding="utf-8")
        else:
            plan.document = load_settings_document(target_path)
            plan.added = fill_missing(plan.document, default)
            plan.extra = extra_keys(plan.document, default)
        plans.append(plan)
    return plans


def write_world_settings(plans: list[SettingsFile]) -> list[SettingsFile]:
    """Write every file that is new or gained keys; return those written."""
    written = [p for p in plans if p.changed]
    for plan in written:
        if plan.text is not None:
            plan.target.parent.mkdir(parents=True, exist_ok=True)
            plan.target.write_text(plan.text, encoding="utf-8")
        else:
            save_settings_document(plan.target, plan.document)
    return written


def mapping_keys(data: Mapping[Any, Any], prefix: str = "") -> set[str]:
    """Every dotted key in a nested mapping (lists are values: not walked)."""
    keys: set[str] = set()
    for key, value in data.items():
        here = join_key(prefix, key)
        keys.add(here)
        if isinstance(value, dict):
            keys |= mapping_keys(value, here)
    return keys


def default_keys() -> set[str]:
    """Every dotted key the repo's settings files define: what a world must have."""
    keys: set[str] = set()
    for path in default_files():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        keys |= mapping_keys(data)
    return keys


def missing_default_keys(config: Mapping[str, Any]) -> list[str]:
    """Keys the repo's defaults define that a run's resolved config lacks."""
    return sorted(default_keys() - mapping_keys(config))


def expected_roles() -> dict[str, set[str]]:
    """Class roles per schema in the repo's registry: the code looks classes up by these."""
    data = yaml.safe_load((GLOBAL_DIR / REGISTRY_FILE).read_text(encoding="utf-8")) or {}
    return registry_roles(data.get("classes") or {})


def registry_roles(classes: Mapping[str, Any]) -> dict[str, set[str]]:
    """Class roles per schema in a `classes` section."""
    roles: dict[str, set[str]] = {}
    for schema, spec in classes.items():
        defines = (spec or {}).get("defines") or {}
        roles[str(schema)] = {str(d["role"]) for d in defines.values() if isinstance(d, dict) and d.get("role")}
    return roles


def check_definitions(config: Mapping[str, Any]) -> list[str]:
    """
    Problems with a world's definitions, checked against what the code
    expects: the registry and run scheme must build and agree (every id the
    run scheme names is defined), and every class role the repo's registry
    uses in a schema must still be there.
    """
    from mapcreator.config.models import build_class_registry, build_class_resolver, build_run_scheme_config

    problems: list[str] = []
    classes = config.get("classes") or {}
    try:
        registry = build_class_registry({"classes": classes})
        scheme = build_run_scheme_config({"run_scheme": config.get("run_scheme") or {}})
        build_class_resolver(registry=registry, scheme=scheme, validate=True)
    except (ValueError, KeyError, TypeError) as exc:
        problems.append(str(exc))

    have = registry_roles(classes)
    for schema, roles in sorted(expected_roles().items()):
        missing = sorted(roles - have.get(schema, set()))
        if missing:
            problems.append(f"classes.{schema} has no class with role {missing}")
    return problems
