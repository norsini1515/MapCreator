"""
Parse a MapCreator inputs YAML into an InputConfig. Reads a single YAML path,
resolves an optional `include` (a file, a glob, or a list of them, each
relative to the including file or absolute), deep-merges them (later entries
and the including file win), interpolates ${...} placeholders to a fixed
point, and returns an InputConfig.

An include path can use ${env.*} references and config values known when it
is read: values from files earlier in the same include list, from the
including file itself, and from every file that includes it (those win, as in
the merge). That is how a stage reaches a world's own settings:

    include:
      - ${WORLD_ROOT}/config/settings/world.yml
      - ${WORLD_ROOT}/config/definitions/class_registry.yml

WORLD_ROOT itself comes from `base`, the values handed to parse() under
everything else (the CLI passes the chosen world's root), or from any file.
A path with *, ? or [ is a glob (every match, in name order; none is fine).

The returned InputConfig lists every file read, in order, as `.sources`.

Interpolation handles three kinds of reference:
  - ${env.KEY}  -> the run values: PROCESS, RUN_TIMESTAMP (strict: missing -> error)
  - ${KEY}      -> the merged config itself (dotted keys walk nested sections)
  - tree refs   -> a reference into a `dirs` entry list is left for
                   DirectoryConfig to resolve: `${world.logs}` inside the
                   `dirs` section, `${dirs.world.logs}` anywhere else.

Performs no os.environ mutation and reads only the values handed in via
env, so it resolves the same way from the CLI, a script or a test.

    parser = ConfigParser(env={"PROCESS": "extract-all", "RUN_TIMESTAMP": "20261208_2100"})
    cfg    = parser.parse("mapcreator/config/stages/extract_sketch.yml")

mapcreator.environ.config_parser
"""

from __future__ import annotations

import glob
import re
from pathlib import Path
from typing import Any, Mapping

import yaml

from mapcreator import log
from mapcreator.utils.errors import fail
from .input_config import InputConfig
from . import keywords as kw

logger = log.getLogger(__name__)

_MAX_INTERP_PASSES = 25


class MissingIncludeError(FileNotFoundError):
    """An included file that doesn't exist; `path` is where it was looked for."""

    def __init__(self, msg: str, path: Path) -> None:
        super().__init__(msg)
        self.path = path

_ENV_REF = re.compile(r"\$\{" + kw.ENV_NAMESPACE + r"\.([A-Za-z_][A-Za-z0-9_]*)\}")
_CFG_REF = re.compile(r"\$\{(?!" + kw.ENV_NAMESPACE + r"\.)([A-Za-z_][A-Za-z0-9_.]*)\}")
_ANY_REF = re.compile(r"\$\{[^}]+\}")


class ConfigParser:
    """
    Resolves an inputs YAML into an InputConfig.

    Parameters
    ----------
    env : Mapping[str, str] | None
        The run values that ${env.KEY} refs resolve against (built by
        pipeline_config.build_run_values: PROCESS, RUN_TIMESTAMP). If None,
        no ${env.*} refs are permitted and any will raise.
    """

    def __init__(
        self,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.env: dict[str, str] = dict(env or {})
        self.files_read: list[Path] = []   # the files the last parse() read, in order

    def __repr__(self) -> str:
        """Compact and unambiguous, for logs and tracebacks."""
        return (
            f"{type(self).__name__}"
            f"(env={len(self.env)} keys)"
        )

    def __str__(self) -> str:
        """Human-readable view of the parser's configuration."""
        lines = [
            f"{type(self).__name__}:",
            f"  env ({len(self.env)} key(s)):",
        ]
        if not self.env:
            lines.append("    (none; ${env.*} references will error)")
        else:
            width = max(len(k) for k in self.env)
            for key in sorted(self.env):
                val = self.env[key]
                shown = val if len(val) <= 60 else val[:57] + "..."
                lines.append(f"    {key:<{width}} = {shown}")
        return "\n".join(lines)
    
    # -- public surface --------------------------------------------------------

    def parse(self, inputs_path: str | Path, base: Mapping[str, Any] | None = None) -> InputConfig:
        """
        Read `inputs_path`, resolve include + interpolation, return InputConfig.

        base : values merged under everything else, so any file can override
               them; include paths can use them. The CLI passes the chosen
               world's root here as {"WORLD_ROOT": ...}.

        Raises
        ------
        FileNotFoundError : missing inputs file or referenced include.
        ValueError        : malformed YAML, circular include, non-convergence.
        KeyError          : an unresolved ${...} or ${env.*} placeholder.
        """
        yaml_path = self._validate_path(inputs_path)
        logger.section(f"Resolving config from YAML: {yaml_path}")

        raw = self._load_raw_yaml(yaml_path)
        self.files_read = []
        below = dict(base or {})
        merged = self._resolve_include(yaml_path, raw, ancestors=(yaml_path,), below=below, above={})
        merged = self._deep_merge(below, merged, _source=yaml_path.name)
        resolved = self._interpolate(merged)

        if logger.isEnabledFor(log.DEBUG):
            n = sum(len(v) if isinstance(v, dict) else 1 for v in resolved.values())
            logger.setting_config(f"Resolved {n} value(s) across {len(resolved)} section(s)")
        logger.success(f"Resolved config from '{yaml_path.name}'")

        return InputConfig(resolved, sources=self.files_read)

    def included_files(self, inputs_path: str | Path, base: Mapping[str, Any] | None = None) -> list[Path]:
        """
        Every file parse() would read for `inputs_path`, in order, without
        resolving the config itself: includes are followed, but values are
        not interpolated, so a missing setting doesn't stop it. A missing
        include raises MissingIncludeError, whose `.path` is the file.
        """
        yaml_path = self._validate_path(inputs_path)
        raw = self._load_raw_yaml(yaml_path)
        self.files_read = []
        self._resolve_include(yaml_path, raw, ancestors=(yaml_path,), below=dict(base or {}), above={})
        return list(self.files_read)

    # -- path / load -----------------------------------------------------------

    @staticmethod
    def _validate_path(inputs_path: str | Path) -> Path:
        p = Path(inputs_path).resolve()
        if not p.exists():
            msg = f"Inputs YAML file not found: {p}"
            fail(logger, msg, FileNotFoundError)
        if not p.is_file():
            msg = f"Inputs YAML path is not a file: {p}"
            fail(logger, msg, ValueError)
        if p.suffix.lower() not in {".yml", ".yaml"}:
            msg = f"File extension '{p.suffix}' is not .yml/.yaml: {p}"
            fail(logger, msg, ValueError)
        return p

    @staticmethod
    def _load_raw_yaml(yaml_path: Path) -> dict[str, Any]:
        with yaml_path.open("r", encoding="utf-8") as f:
            try:
                data = yaml.safe_load(f) or {}
            except yaml.YAMLError as exc:
                msg = f"Failed to parse YAML file '{yaml_path}': {exc}"
                fail(logger, msg, ValueError, cause=exc)
        if not isinstance(data, dict):
            msg = (
                f"Expected a top-level mapping in '{yaml_path.name}', "
                f"got {type(data).__name__}"
            )
            fail(logger, msg, ValueError)
        ConfigParser._check_unique_names(data, yaml_path)
        return data

    @staticmethod
    def _check_unique_names(raw: Mapping[str, Any], yaml_path: Path) -> None:
        """
        Within one file, every entry `name` in a list under the `dirs` section
        is unique within that list (world.logs and data.logs may coexist; two
        `logs` entries in world may not). Across files a
        repeat is an override, handled by the merge; within a file it is a
        mistake.
        """
        dirs = raw.get(kw.DIRS)
        if not isinstance(dirs, dict):
            return
        for group, items in dirs.items():
            if isinstance(items, list):
                ConfigParser._assert_unique_names(items, f"'{kw.DIRS}.{group}' of '{yaml_path.name}'")

    @staticmethod
    def _entry_name(entry: Any) -> str | None:
        """An entry's `name` as a string, or None for an entry without one."""
        if isinstance(entry, dict) and kw.NAME in entry:
            return str(entry[kw.NAME])
        return None

    @staticmethod
    def _assert_unique_names(items: list, where: str) -> None:
        """Raise if two entries in `items` share a name. `where` names the list in the message."""
        seen: set[str] = set()
        for entry in items:
            name = ConfigParser._entry_name(entry)
            if name is None:
                continue
            if name in seen:
                fail(logger, f"Duplicate entry name '{name}' in {where}: names must be unique within a list.")
            seen.add(name)

    # -- include (deep-merge, child wins) --------------------------------------

    def _resolve_include(
        self,
        yaml_path: Path,
        raw: dict[str, Any],
        ancestors: tuple[Path, ...],
        below: dict[str, Any],
        above: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Merge this file over the file(s) it includes. `include:` is one path or
        glob, or a list of them. A relative path is taken from this file's
        folder; an absolute path is used as is. With a list, later entries
        override earlier ones, and this file overrides them all.

        `ancestors` is the chain of files that led here: a file reached twice
        by different routes is fine, one that includes itself is circular.

        `below` and `above` are what include paths may refer to besides this
        file's own values: `below` is what was merged before this file was
        reached (it loses to this file), `above` is the values of the files
        that include this one (they win over it). See include_paths().
        """
        for old, new in kw.DEPRECATED.items():
            if old in raw:
                fail(logger, f"'{old}:' in '{yaml_path.name}' was removed; use '{new}:' instead.")

        if yaml_path not in self.files_read:
            self.files_read.append(yaml_path)
        own = {k: v for k, v in raw.items() if k != kw.INCLUDE}
        merged: dict[str, Any] = {}
        for include in self._include_list(yaml_path, raw.get(kw.INCLUDE)):
            context = self.merge_context(below, merged, own, above)
            for base_path in self.include_paths(yaml_path, include, context):
                if base_path in ancestors:
                    chain = " -> ".join(p.name for p in ancestors) + f" -> {base_path.name}"
                    fail(logger, f"Circular include detected: {chain}", ValueError)

                logger.info(f"Resolving include: '{yaml_path.name}' includes '{base_path}'")
                base_raw = self._resolve_include(
                    base_path,
                    self._load_raw_yaml(base_path),
                    (*ancestors, base_path),
                    below=self.merge_context(below, merged),
                    above=self.merge_context(own, above),
                )
                merged = self._deep_merge(merged, base_raw, _source=base_path.name)

        return self._deep_merge(merged, own, _source=yaml_path.name)

    def merge_context(self, *layers: dict[str, Any]) -> dict[str, Any]:
        """Deep-merge `layers`, later ones winning: the values an include path can see."""
        out: dict[str, Any] = {}
        for layer in layers:
            if layer:
                out = self._deep_merge(out, layer, _source="include context")
        return out

    def include_paths(self, yaml_path: Path, include: str, context: dict[str, Any]) -> list[Path]:
        """
        The file(s) an `include:` entry names.

        References are filled in first: `${env.*}` from the run values, then
        `${KEY}` / `${section.KEY}` from `context` (values merged so far, see
        _resolve_include). A reference that can't be filled yet fails and names
        itself. Path joining then keeps an absolute path as is and takes a
        relative one from this file's folder.

        A path with a glob character (* ? [) may match any number of files,
        none included; they are returned in name order. A plain path must exist.
        """
        filled = self._interp_env(include)
        if _ANY_REF.search(filled):
            scope = self._flatten_scope(self.interpolate_lenient(context))
            filled = self._interp_cfg(filled, scope)
        leftover = _ANY_REF.findall(filled)
        if leftover:
            msg = (
                f"'{kw.INCLUDE}: {include}' in '{yaml_path.name}' uses {leftover}, which "
                f"is not set by any file read before this include (earlier entries in the "
                f"list, '{yaml_path.name}' itself, or the files that include it). "
                f"Directory references (${{dirs.*}}) are not available in include paths."
            )
            fail(logger, msg, KeyError)

        path = yaml_path.parent / filled
        if any(ch in filled for ch in "*?["):
            matches = sorted(Path(m).resolve() for m in glob.glob(str(path)) if Path(m).is_file())
            logger.info(f"Include glob '{filled}' matched {len(matches)} file(s)")
            return matches

        resolved = path.resolve()
        if not resolved.exists():
            msg = (
                f"'include: {include}' referenced in '{yaml_path.name}' "
                f"not found at '{resolved}'"
            )
            logger.error(msg)
            raise MissingIncludeError(msg, resolved)
        return [resolved]

    def interpolate_lenient(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """Interpolate `cfg` as far as it goes, leaving unresolved references in place."""
        current = cfg
        for _ in range(_MAX_INTERP_PASSES):
            nxt = self._interp_value(current, self._flatten_scope(current))
            if nxt == current:
                return nxt
            current = nxt
        return current

    @staticmethod
    def _include_list(yaml_path: Path, value: Any) -> list[str]:
        """The `include:` value as a list of paths: absent -> [], a string -> [it], a list -> its strings."""
        if value in (None, "", []):
            return []
        items = [value] if isinstance(value, str) else value
        if not isinstance(items, list) or not all(isinstance(i, str) and i.strip() for i in items):
            msg = (
                f"'{kw.INCLUDE}:' in '{yaml_path.name}' must be a path or a list of paths "
                f"(got {value!r}). In a YAML list, put a space after each dash: '- ./file.yml'."
            )
            fail(logger, msg, ValueError)
        items = [i.strip() for i in items]
        dupes = sorted({i for i in items if items.count(i) > 1})
        if dupes:
            msg = f"'{kw.INCLUDE}:' in '{yaml_path.name}' lists {dupes} more than once."
            fail(logger, msg, ValueError)
        return items

    @staticmethod
    def _deep_merge(
        base: dict,
        override: dict,
        _level: int = 0,
        _path: str = "",
        _source: str = "",
    ) -> dict:
        """
        Recursively merge two mappings; `override` (the including file) wins on
        key conflicts at every level. Lists are replaced wholesale, except in
        the top-level `dirs` section: there, lists merge by entry `name`. An
        override entry replaces the base entry of the same name (whole entry,
        in the base entry's position); new names are appended; entries without
        a name are appended.
        """
        marked = _level == 1 and _path == kw.DIRS  # base/override ARE the dirs section

        merged = dict(base)
        for key, value in override.items():
            here = f"{_path}.{key}" if _path else str(key)
            current = merged.get(key)
            if key in merged and isinstance(current, dict) and isinstance(value, dict):
                merged[key] = ConfigParser._deep_merge(
                    current, value, _level + 1, here, _source
                )
            elif marked and isinstance(current, list) and isinstance(value, list):
                merged[key] = ConfigParser._merge_named_lists(current, value, here, _source)
            else:
                merged[key] = value
        return merged

    @staticmethod
    def _merge_named_lists(
        base: list, override: list, where: str, source: str = ""
    ) -> list:
        # Per-file load checks already ran; this re-checks each side of the
        # merge so a duplicate can never silently collapse into one entry.
        ConfigParser._assert_unique_names(base, f"'{where}' of an included file")
        ConfigParser._assert_unique_names(override, f"'{where}' of {source or 'the including file'}")
        merged = list(base)
        pos = {
            name: i
            for i, e in enumerate(merged)
            if (name := ConfigParser._entry_name(e)) is not None
        }
        for entry in override:
            name = ConfigParser._entry_name(entry)
            if name is not None and name in pos:
                logger.info(f"'{where}': entry '{name}' overridden by the including file")
                merged[pos[name]] = entry
            else:
                merged.append(entry)
                if name is not None:
                    pos[name] = len(merged) - 1
        return merged

    # -- interpolation (fixed point) -------------------------------------------

    def _interpolate(self, cfg: dict[str, Any]) -> dict[str, Any]:
        logger.process_step("Interpolating ${...} placeholders to fixed point . . .")
        current = cfg
        for i in range(_MAX_INTERP_PASSES):
            scope = self._flatten_scope(current)
            nxt = self._interp_value(current, scope)
            if nxt == current:
                if logger.isEnabledFor(log.DEBUG):
                    logger.info(f"Interpolation converged after {i + 1} pass(es)")
                self._assert_resolved(nxt)
                return nxt
            current = nxt

        leftovers = self._collect_unresolved(current)
        msg = (
            f"Interpolation did not converge after {_MAX_INTERP_PASSES} passes "
            f"(likely a reference cycle). Unresolved: {sorted(leftovers)[:10]}"
        )
        fail(logger, msg, ValueError)

    def _interp_value(self, value: Any, scope: Mapping[str, str]) -> Any:
        if isinstance(value, str):
            return self._interp_cfg(self._interp_env(value), scope)
        if isinstance(value, dict):
            return {k: self._interp_value(v, scope) for k, v in value.items()}
        if isinstance(value, list):
            return [self._interp_value(v, scope) for v in value]
        return value

    def _interp_env(self, text: str) -> str:
        def _sub(m: re.Match) -> str:
            name = m.group(1)
            if name not in self.env:
                msg = (
                    f"Unresolved reference '${{{kw.ENV_NAMESPACE}.{name}}}': "
                    f"'{name}' is not a run value (known: {sorted(self.env)})."
                )
                fail(logger, msg, KeyError)
            return self.env[name]
        return _ENV_REF.sub(_sub, text)

    @staticmethod
    def _interp_cfg(text: str, scope: Mapping[str, str]) -> str:
        # Leave unknown refs intact for a later pass; strictness is asserted
        # once, after the fixed point.
        return _CFG_REF.sub(lambda m: scope.get(m.group(1), m.group(0)), text)

    @staticmethod
    def _flatten_scope(cfg: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
        """
        Build the interpolation lookup from the merged config.

        Registers every scalar leaf under BOTH its dotted path (world.NAME)
        and (when unambiguous) its bare name (NAME), so config-scope refs
        can be written either way, matching InputConfig.raw()'s access rules.
        A bare name that occurs in more than one section is ambiguous and is
        NOT registered bare (only dotted resolves it), so ${NAME} for such a
        key stays unresolved and trips the strict check rather than silently
        picking a section.
        """
        dotted: dict[str, str] = {}
        bare_counts: dict[str, int] = {}
        bare_vals: dict[str, str] = {}

        def _walk(node: Any, prefix: str) -> None:
            for key, value in node.items():
                path = f"{prefix}{key}"
                if isinstance(value, dict):
                    _walk(value, f"{path}.")
                elif isinstance(value, (list, tuple)):
                    continue
                else:
                    s = "" if value is None else str(value)
                    dotted[path] = s
                    bare_counts[key] = bare_counts.get(key, 0) + 1
                    bare_vals[key] = s

        _walk(cfg, prefix)

        scope = dict(dotted)
        for name, count in bare_counts.items():
            if count == 1 and name not in scope:   # unambiguous, no dotted clash
                scope[name] = bare_vals[name]
        return scope

    @staticmethod
    def _collect_unresolved(cfg: Any, found: set[str] | None = None) -> set[str]:
        found = set() if found is None else found
        if isinstance(cfg, str):
            found.update(_ANY_REF.findall(cfg))
        elif isinstance(cfg, dict):
            for v in cfg.values():
                ConfigParser._collect_unresolved(v, found)
        elif isinstance(cfg, list):
            for v in cfg:
                ConfigParser._collect_unresolved(v, found)
        return found

    @staticmethod
    def _is_tree_ref(ref: str, groups: set[str], in_dirs: bool) -> bool:
        """
        True for a reference into a `dirs` entry list, which DirectoryConfig
        resolves once the tree paths exist. Inside the `dirs` section the
        reference is relative (`world.logs`); anywhere else it must be
        written in full (`dirs.world.logs`).
        """
        parts = ref[2:-1].split(".")   # ref is the full "${...}" match
        if parts[0] == kw.DIRS:
            return len(parts) >= 3 and parts[1] in groups
        return in_dirs and len(parts) >= 2 and parts[0] in groups

    def _assert_resolved(self, cfg: Any) -> None:
        dirs = cfg.get(kw.DIRS) if isinstance(cfg, dict) else None
        groups = (
            {g for g, v in dirs.items() if isinstance(v, list)}
            if isinstance(dirs, dict) else set()
        )
        leftovers: set[str] = set()
        for key, val in (cfg.items() if isinstance(cfg, dict) else []):
            for ref in self._collect_unresolved(val):
                if not self._is_tree_ref(ref, groups, key == kw.DIRS):
                    leftovers.add(ref)
        if leftovers:
            msg = (
                f"Unresolved placeholder(s) after interpolation: "
                f"{sorted(leftovers)}. Every ${{...}} must resolve; check for "
                f"missing keys or typos."
            )
            fail(logger, msg, KeyError)
