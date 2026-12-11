"""
The worlds file: which worlds this checkout knows, where they live, and which
one commands use when none is named.

    # mapcreator/config/worlds.yml
    MAP_DATA: "C:/.../map_data"          # where `mapc initialize <name>` puts new worlds
    CURRENT: Ettrial                     # the default world (set with `mapc use`)
    worlds:
      Ettrial: "C:/.../map_data/Ettrial"

A command's world is, in order: --world, the MAPC_WORLD environment variable,
then CURRENT. Names match without regard to case. Writes go through
ruamel.yaml so the file keeps its comments.

mapcreator.world.registry
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap

from mapcreator import log
from mapcreator.utils.errors import fail

logger = log.getLogger(__name__)

WORLDS_FILE = Path(__file__).resolve().parents[1] / "config" / "worlds.yml"
ENV_VAR = "MAPC_WORLD"


@dataclass(frozen=True)
class World:
    """A known world: its name as registered, and its folder."""
    name: str
    root: Path

    @property
    def config_dir(self) -> Path:
        """The world's own settings: <root>/config, fixed by convention."""
        return self.root / "config"


@dataclass
class WorldRegistry:
    """The worlds file, read. `worlds` maps registered name -> folder."""
    path: Path
    map_data: Path | None = None
    current: str | None = None
    worlds: dict[str, Path] = field(default_factory=dict)

    def find(self, name: str) -> World | None:
        """The world registered as `name`, matched without regard to case."""
        for registered, root in self.worlds.items():
            if registered.lower() == name.lower():
                return World(registered, root)
        return None

    def get(self, name: str) -> World:
        """Like find(), but an unknown name fails, listing the known ones."""
        world = self.find(name)
        if world is None:
            fail(
                logger,
                f"No world named {name!r} in {self.path} (known: {sorted(self.worlds) or 'none'}). "
                f"Create it with `mapc initialize {name}`.",
                KeyError,
            )
        return world


def yaml_round_trip() -> YAML:
    """A ruamel.yaml reader/writer that keeps comments and key order."""
    y = YAML()
    y.preserve_quotes = True
    y.indent(mapping=2, sequence=4, offset=2)
    y.width = 4096
    return y


def load_document(path: Path) -> CommentedMap:
    """The worlds file as an editable document (empty if the file is missing)."""
    if not path.is_file():
        return CommentedMap()
    doc = yaml_round_trip().load(path.read_text(encoding="utf-8"))
    if doc is None:
        return CommentedMap()
    if not isinstance(doc, dict):
        fail(logger, f"{path} must be a mapping (MAP_DATA, CURRENT, worlds).", ValueError)
    return doc


def save_document(path: Path, doc: CommentedMap) -> None:
    """Write the worlds file back, comments kept."""
    with path.open("w", encoding="utf-8") as fh:
        yaml_round_trip().dump(doc, fh)


def resolve_world_path(value: Any, map_data: Path | None) -> Path:
    """A world's folder: absolute as written, or relative to MAP_DATA."""
    p = Path(str(value)).expanduser()
    if not p.is_absolute() and map_data is not None:
        p = map_data / p
    return p


def worlds_file(path: Path | None = None) -> Path:
    """The worlds file to use: `path`, else config/worlds.yml."""
    return path if path is not None else WORLDS_FILE


def load_registry(path: Path | None = None) -> WorldRegistry:
    """Read the worlds file. A missing file is an empty registry."""
    path = worlds_file(path)
    doc = load_document(path)
    map_data = Path(str(doc["MAP_DATA"])).expanduser() if doc.get("MAP_DATA") else None
    current = str(doc["CURRENT"]) if doc.get("CURRENT") else None
    worlds_raw = doc.get("worlds") or {}
    if not isinstance(worlds_raw, dict):
        fail(logger, f"'worlds' in {path} must map world names to folders.", ValueError)
    worlds = {str(name): resolve_world_path(root, map_data) for name, root in worlds_raw.items()}
    return WorldRegistry(path=path, map_data=map_data, current=current, worlds=worlds)


def selected_world_name(name: str | None) -> tuple[str | None, str]:
    """The world name a command asked for and where it came from: --world, then MAPC_WORLD."""
    if name:
        return name, "--world"
    env = os.environ.get(ENV_VAR, "").strip()
    if env:
        return env, ENV_VAR
    return None, ""


def resolve_world(name: str | None = None, registry_path: Path | None = None) -> World | None:
    """
    The world a command runs on: --world (`name`), then MAPC_WORLD, then
    CURRENT in the worlds file. None when nothing names one; a name that is
    not registered fails.
    """
    registry = load_registry(registry_path)
    chosen, source = selected_world_name(name)
    if chosen is None and registry.current:
        chosen, source = registry.current, "CURRENT"
    if chosen is None:
        return None
    world = registry.get(chosen)
    logger.debug(f"World {world.name!r} from {source}: {world.root}")
    return world


def register_world(name: str, root: Path, registry_path: Path | None = None) -> World:
    """
    Add `name` -> `root` to the worlds file. Already registered with the same
    folder: nothing changes. Registered with a different folder: fails.
    """
    registry = load_registry(registry_path)
    existing = registry.find(name)
    if existing is not None:
        if existing.root.resolve() != root.resolve():
            fail(
                logger,
                f"World {existing.name!r} is already registered at {existing.root}, not {root}. "
                f"Edit {worlds_file(registry_path)} to move it.",
                ValueError,
            )
        return existing

    doc = load_document(worlds_file(registry_path))
    if doc.get("worlds") is None:
        doc["worlds"] = CommentedMap()
    doc["worlds"][name] = root.as_posix()
    save_document(worlds_file(registry_path), doc)
    return World(name, root)


def set_current(name: str, registry_path: Path | None = None) -> World:
    """Make `name` (any case) the default world, CURRENT in the worlds file."""
    world = load_registry(registry_path).get(name)
    doc = load_document(worlds_file(registry_path))
    doc["CURRENT"] = world.name
    save_document(worlds_file(registry_path), doc)
    return world


def new_world_root(name: str, path: Path | None, registry_path: Path | None = None) -> Path:
    """
    Where `mapc initialize <name>` puts a world: the registered folder if the
    name is known, else --path, else <MAP_DATA>/<name>.
    """
    registry = load_registry(registry_path)
    existing = registry.find(name)
    if existing is not None:
        if path is not None and existing.root.resolve() != path.expanduser().resolve():
            fail(logger, f"World {existing.name!r} is registered at {existing.root}, not {path}.", ValueError)
        return existing.root
    if path is not None:
        return path.expanduser()
    if registry.map_data is None:
        fail(logger, f"Set MAP_DATA in {worlds_file(registry_path)}, or pass --path, to create world {name!r}.", ValueError)
    return registry.map_data / name
