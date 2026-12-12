"""
The resolved config the parser produces. Holds a fully resolved
(include-merged, interpolated) mapping and exposes typed, strict accessors over
it. Carries no fixed schema of its own (each stage's inputs have different
keys), so values are reached through get_* accessors that check the type at
the point of access.

Typed views over parts of it (DirectoryConfig for `dirs`, FilesConfig for
`deliverables` / `fetchables`) take an InputConfig and wrap it; they do not
subclass it.

mapcreator.environ.input_config
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, NoReturn

from mapcreator import log
from mapcreator.utils.errors import fail

logger = log.getLogger(__name__)


class ConfigKeyError(KeyError):
    """Raised when a required config key is absent."""


class ConfigTypeError(ValueError):
    """Raised when a config value can't be coerced to the requested type."""


# Strings that count as True / False for get_bool. YAML usually yields real
# bools, but interpolated values arrive as strings, so both are handled.
_TRUE = {"true", "1", "yes", "y", "on"}
_FALSE = {"false", "0", "no", "n", "off", ""}

_MISSING = object()  # sentinel: distinguishes "no default given" from default=None


class InputConfig:
    """
    A resolved config mapping with typed, strict access.

    Construct from the parser's output:
        cfg = ConfigParser(env=...).parse(path)

    Access is explicit about expected type; a mismatch raises rather than
    silently returning a wrong-typed value:
        cfg.get_float("vectorize.MIN_AREA")
        cfg.get_bool("VERBOSE")
        cfg.get_str("world.NAME")
        cfg.get_int("vectorize.MIN_POINTS")
        cfg.get_path("SOURCE_DIR")
        cfg.get_list("SCHEMAS", sep=";")

    A missing key raises ConfigKeyError unless a default is supplied.
    """

    def __init__(self, data: Mapping[str, Any], sources: Iterable[Path] = ()) -> None:
        # Shallow-copy the top level; nested dicts/lists are kept as-is
        # (already resolved by the parser).
        self._data: dict[str, Any] = dict(data)
        # Every YAML file the parser read for this config, in the order reached.
        self.sources: tuple[Path, ...] = tuple(sources)

    def __getitem__(self, key: str) -> Any:
        """Bracket access, delegates to raw() (supports dotted + bare keys)."""
        return self.raw(key)
    
    def __str__(self) -> str:
        """
        Human-readable tree of the resolved config. Nested sections are
        indented; long scalar values are truncated for readability.
        """
        lines: list[str] = [f"{type(self).__name__}:"]

        def _render(node: Any, indent: int) -> None:
            pad = "  " * indent
            if isinstance(node, dict):
                for k, v in node.items():
                    if isinstance(v, dict):
                        lines.append(f"{pad}{k}:")
                        _render(v, indent + 1)
                    elif isinstance(v, list):
                        lines.append(f"{pad}{k}: [{len(v)} item(s)]")
                        for item in v:
                            s = str(item)
                            s = s if len(s) <= 60 else s[:57] + "..."
                            lines.append(f"{pad}  - {s}")
                    else:
                        s = "" if v is None else str(v)
                        s = s if len(s) <= 60 else s[:57] + "..."
                        lines.append(f"{pad}{k}: {s}")

        _render(self._data, 1)
        return "\n".join(lines)

    
    # -- existence / raw access ------------------------------------------------

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def raw(self, key: str, default: Any = _MISSING) -> Any:
        """
        Return the stored value untyped. Raises if absent and no default.

        Resolution order:
          1. Exact top-level key match (bare name or a literal dotted key).
          2. Dotted-path walk into nested sections ("world.CRS").
          3. Unique bare-name search anywhere in the tree ("CRS" found in
             exactly one section). Ambiguous bare names (present in more than
             one section) raise; qualify with the dotted path instead.

        Dotted access is the preferred style (self-documenting about which
        section owns a value); bare-name is supported as a fallback.
        """
        value = self._lookup(key)
        if value is not _MISSING:
            return value
        if default is not _MISSING:
            return default
        msg = f"Required config key '{key}' is not present."
        fail(logger, msg, ConfigKeyError)

    def _lookup(self, key: str) -> Any:
        """
        The value for `key` by raw()'s resolution order, or _MISSING if absent.
        Raises (logged) only for an ambiguous bare name; a miss is not logged,
        so raw() and require() each report it their own way.
        """
        # 1. Exact top-level match: preserves bare access to top-level keys
        #    and any key that literally contains a dot.
        if key in self._data:
            return self._data[key]

        # 2. Dotted-path walk into nested sections.
        if "." in key:
            node: Any = self._data
            for part in key.split("."):
                if isinstance(node, dict) and part in node:
                    node = node[part]
                else:
                    node = _MISSING
                    break
            if node is not _MISSING:
                return node

        # 3. Unique bare-name search across all sections.
        else:
            matches = self._find_bare(key)
            if len(matches) == 1:
                return matches[0][1]
            if len(matches) > 1:
                sections = ", ".join(sorted(path for path, _ in matches))
                msg = (
                    f"Ambiguous config key '{key}': found in multiple sections "
                    f"({sections}). Qualify it with a dotted path, "
                    f"e.g. '{sorted(p for p, _ in matches)[0]}'."
                )
                fail(logger, msg, ConfigKeyError)

        return _MISSING

    def _find_bare(self, name: str) -> list[tuple[str, Any]]:
        """
        Find every occurrence of a bare key `name` anywhere in the nested
        config. Returns a list of (dotted_path, value) pairs, one per section
        the name appears in. Used by raw() for unambiguous bare-name access and
        for reporting the qualified paths when a name is ambiguous.
        """
        found: list[tuple[str, Any]] = []

        def _walk(node: Any, prefix: str) -> None:
            if not isinstance(node, dict):
                return
            for k, v in node.items():
                dotted = f"{prefix}{k}"
                if k == name:
                    found.append((dotted, v))
                if isinstance(v, dict):
                    _walk(v, f"{dotted}.")

        _walk(self._data, "")
        return found

    def as_dict(self) -> dict[str, Any]:
        """A shallow copy of the underlying resolved mapping."""
        return dict(self._data)

    # -- typed accessors -------------------------------------------------------

    def get_str(self, key: str, default: Any = _MISSING) -> str:
        val = self.raw(key, default)
        return "" if val is None else str(val)

    def get_int(self, key: str, default: Any = _MISSING) -> int:
        val = self.raw(key, default)
        try:
            return int(val)
        except (TypeError, ValueError):
            self._type_error(key, val, "int")

    def get_float(self, key: str, default: Any = _MISSING) -> float:
        val = self.raw(key, default)
        try:
            return float(val)
        except (TypeError, ValueError):
            self._type_error(key, val, "float")

    def get_bool(self, key: str, default: Any = _MISSING) -> bool:
        val = self.raw(key, default)
        if isinstance(val, bool):
            return val
        s = str(val).strip().lower()
        if s in _TRUE:
            return True
        if s in _FALSE:
            return False
        self._type_error(key, val, "bool")

    def get_path(self, key: str, default: Any = _MISSING) -> Path:
        val = self.raw(key, default)
        if isinstance(val, Path):
            return val
        if val is None or str(val).strip() == "":
            self._type_error(key, val, "path (empty)")
        return Path(str(val))

    def get_list(
        self,
        key: str,
        default: Any = _MISSING,
        *,
        sep: str | None = None,
    ) -> list:
        """
        Return a list value. If already a list, returned as-is. If it's a
        string and `sep` is given, split on `sep`, strip whitespace, drop
        empties, for ';'-delimited fields.

        When `sep` is given, a lone number is a one-item list of its string form.
        YAML reads a bare `2611` as an int, so a delimited field holding a single
        number would otherwise fail.
        """
        val = self.raw(key, default)
        if isinstance(val, list):
            return list(val)
        if sep is not None and isinstance(val, (int, float)) and not isinstance(val, bool):
            return [str(val)]
        if isinstance(val, str) and sep is not None:
            return [item.strip() for item in val.split(sep) if item.strip()]
        self._type_error(key, val, "list")

    # -- helpers ---------------------------------------------------------------

    def require(self, keys: Iterable[str]) -> None:
        """
        Assert every named key is present; raise listing all misses. Keys
        resolve the way raw() resolves them: top-level, dotted, or a bare name
        that is unique across sections.
        """
        missing = [k for k in keys if self._lookup(k) is _MISSING]
        if missing:
            msg = f"Missing required config key(s): {sorted(missing)}"
            fail(logger, msg, ConfigKeyError)

    def _type_error(self, key: str, val: Any, expected: str) -> NoReturn:
        msg = (
            f"Config key '{key}' = {val!r} ({type(val).__name__}) "
            f"could not be read as {expected}."
        )
        fail(logger, msg, ConfigTypeError)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({len(self._data)} keys)"