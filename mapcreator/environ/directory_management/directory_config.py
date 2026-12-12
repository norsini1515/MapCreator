"""
The world directory layout as a resolved, typed object. Built from the `dirs`
section of an InputConfig (composition, not inheritance). Construction
validates and resolves everything but never touches the filesystem; the code
that changes disk lives in builder.py.

    dirs = DirectoryConfig(cfg)
    dirs.world.generated        # Path: <WORLD_ROOT>/generated
    dirs.world.logdir           # Path: <WORLD_ROOT>/logs/<process>
    dirs.resolve("${dirs.world.generated}/rasters/base.tif")
    dirs.build_directories()    # make disk match the layout

The `dirs` section holds sections (world, sources, ...): lists of entries
with a name, a dir and an optional parent in the same list. No parent means
a root; otherwise `dir` is one folder name under the parent. A section
becomes `dirs.<section>`; each entry becomes an attribute on it.

A root's `dir` is an absolute path, or a folder of an earlier section, so a
section can hang off another without repeating its path:

    dirs:
      world:
        - {name: root,    dir: "${WORLD_ROOT}"}
        - {name: sources, parent: root, dir: sources}
      sources:
        - {name: root,     dir: "${world.sources}"}     # dirs.sources.root == dirs.world.sources
        - {name: sketches, parent: root, dir: sketches}

The reference may be followed by more path ("${world.sources}/art"), and may
be written in full (${dirs.world.sources}). Sections are built in file order.

mapcreator.environ.directory_management.directory_config
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

from mapcreator import log
from mapcreator.utils.errors import fail
from ..input_config import InputConfig
from .. import keywords as kw
from .builder import build_directories

logger = log.getLogger(__name__)


_IDENT = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_REF = re.compile(r"\$\{(?:dirs\.)?([A-Za-z]\w*)\.([A-Za-z]\w*)\}")   # ${section.name} or ${dirs.section.name}
_ROOT_REF = re.compile(r"^" + _REF.pattern + r"(?P<rest>(?:[/\\].*)?)$")      # a root dir: a reference, then optional path


class Entry(NamedTuple):
    """One directory the layout declares."""
    section: str     # the YAML list it came from: "world"
    name: str        # "generated"
    path: Path

    @property
    def id(self) -> str:
        return f"{self.section}.{self.name}"


class DirectoryConfig:

    def __init__(self, config: InputConfig) -> None:
        if kw.DIRS not in config:
            fail(logger, "InputConfig has no 'dirs' section.", KeyError)
        section = config.raw(kw.DIRS)
        if not isinstance(section, dict):
            fail(logger, f"'dirs' must be a mapping (got {type(section).__name__}).")

        self._entries: list[Entry] = []            # parents before children
        self._roots: list[Entry] = []              # one per section: the entry with no parent
        self._paths: dict[str, Path] = {}          # "<section>.<name>" -> Path

        for key, value in section.items():
            if not isinstance(value, list):
                fail(logger, f"'dirs.{key}' must be a list of entries.")
            self.add_section(str(key), value)

    # -- read-only views (what builder.py works from) ----------------------------

    @property
    def entries(self) -> tuple[Entry, ...]:
        return tuple(self._entries)

    @property
    def roots(self) -> tuple[Entry, ...]:
        """Each section's root entry, e.g. world.root."""
        return tuple(self._roots)

    # -- building the model (no disk access) -----------------------------------

    def check_entries(self, section: str, entries: list) -> dict[str, dict]:
        """Validate each entry's shape on its own. Returns them by name."""
        by_name: dict[str, dict] = {}
        for i, e in enumerate(entries):
            where = f"dirs.{section}[{i}]"
            if not isinstance(e, dict):
                fail(logger, f"{where} must be a mapping.")
            if set(e) - kw.ENTRY_KEYS:
                fail(logger, f"{where} has unknown key(s) {sorted(set(e) - kw.ENTRY_KEYS)}; allowed: {sorted(kw.ENTRY_KEYS)}.")
            for k in kw.ENTRY_REQUIRED:
                if not isinstance(e.get(k), str) or not e[k]:
                    fail(logger, f"{where}: '{k}' is required and must be a string.")
            if not _IDENT.match(e["name"]):
                fail(logger, f"{where}: name '{e['name']}' must be an identifier (it becomes dirs.{section}.<name>).")
            if e["name"] in by_name:
                fail(logger, f"Duplicate entry name '{e['name']}' in dirs.{section}.")
            if "${" in e["dir"] and (e.get("parent") is not None or not _ROOT_REF.match(e["dir"])):
                fail(
                    logger,
                    f"{where}: unresolved placeholder in dir {e['dir']!r} "
                    f"(only a root's dir may name another section's folder, as ${{section.name}}).",
                )
            by_name[e["name"]] = e
        return by_name

    def add_section(self, section: str, entries: list) -> None:
        """Resolve one section's entries to paths and expose them as dirs.<section>."""
        if not _IDENT.match(section) or hasattr(self, section) or hasattr(type(self), section):
            fail(logger, f"dirs.{section}: '{section}' is not usable as dirs.{section} (not an identifier, or already taken).")
        by_name = self.check_entries(section, entries)
        built: dict[str, Path] = {}

        def path_of(name: str, chain: tuple[str, ...] = ()) -> Path:
            """A root is its absolute dir; a child is its parent's path / its dir. Parents first."""
            if name in built:
                return built[name]
            if name in chain:
                fail(logger, f"Parent cycle in dirs.{section}: {' -> '.join((*chain, name))}")
            e = by_name[name]
            is_root = e.get("parent") is None
            if is_root:
                path = self.root_path(section, name, e["dir"])
            else:
                if e["parent"] not in by_name:
                    fail(logger, f"{section}.{name}: unknown parent '{e['parent']}' (parents must be in dirs.{section}).")
                if "/" in e["dir"] or "\\" in e["dir"] or e["dir"] in (".", ".."):
                    fail(logger, f"{section}.{name}: dir {e['dir']!r} must be a single folder name when a parent is given.")
                path = path_of(e["parent"], (*chain, name)) / e["dir"]
            built[name] = path
            self._paths[f"{section}.{name}"] = path
            entry = Entry(section, name, path)
            self._entries.append(entry)
            if is_root:
                self._roots.append(entry)
            return path

        for name in by_name:
            path_of(name)
        setattr(self, section, SimpleNamespace(**built))

    def root_path(self, section: str, name: str, dir_value: str) -> Path:
        """
        A root's path: its absolute dir, or the folder of an earlier section it
        names (${section.name}, optionally followed by more path).
        """
        m = _ROOT_REF.match(dir_value)
        if m is None:
            path = Path(dir_value)
            if not path.is_absolute():
                fail(logger, f"{section}.{name}: a root entry's dir must be an absolute path or ${{section.name}} (got {dir_value!r}).")
            return path
        key = f"{m.group(1)}.{m.group(2)}"
        if m.group(1) == section:
            fail(logger, f"{section}.{name}: a root can't hang off its own section ({dir_value!r}); use parent: instead.")
        if key not in self._paths:
            fail(
                logger,
                f"{section}.{name}: {dir_value!r} names no folder of an earlier section "
                f"(sections are built in file order; known: {sorted(self._paths)}).",
                KeyError,
            )
        rest = m.group("rest").lstrip("/\\")
        return self._paths[key] / rest if rest else self._paths[key]

    # -- references ------------------------------------------------------------

    def resolve(self, text: str) -> str:
        """Substitute ${section.name} / ${dirs.section.name} with the entry's path."""
        def one(m: re.Match) -> str:
            key = f"{m.group(1)}.{m.group(2)}"
            if key not in self._paths:
                fail(logger, f"'{m.group(0)}' names no declared directory.", KeyError)
            return self._paths[key].as_posix()

        out = _REF.sub(one, text)
        if "${" in out:
            fail(logger, f"unresolved placeholder in {out!r}.", KeyError)
        return out

    # -- disk (see builder.py) -------------------------------------------------

    def build_directories(self, *, dry_run: bool = False) -> list[str]:
        """Make disk match the layout. See builder.build_directories."""
        return build_directories(self, dry_run=dry_run)

    # -- display ---------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._entries)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({len(self._entries)} dirs, {len(self._roots)} section(s))"

    def __str__(self) -> str:
        lines = [f"{type(self).__name__}:"]
        w = max((len(e.id) for e in self._entries), default=0)
        lines += [f"  {e.id:<{w}}  {e.path}" for e in self._entries]
        return "\n".join(lines)
