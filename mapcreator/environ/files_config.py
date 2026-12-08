"""
Typed view over the resolved `deliverables` and `fetchables` sections of an
InputConfig. Each section is a list of item dicts; each item becomes a
Transferable, grouped name-keyed into a TransferGroup. FilesConfig holds the
two groups and is the file-facing peer of DirectoryConfig.

Resolution is direction-split. Fetchables (inputs that already exist, such as
a Wonderdraft export on this machine) resolve eagerly at construction: their
glob is matched against `location` and bound to the newest file, so a missing
input fails the build. Deliverables (outputs not yet written) are left
unresolved; the stage marks each one produced once it has written the file.
Resolution is always an explicit act: resolve() (glob) or produced() (written),
never a side effect of attribute access.

mapcreator.environ.files_config
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from mapcreator import log
from mapcreator.utils.errors import fail
from mapcreator.utils.files import identify_latest_file  # newest file matching a glob (Transferable.resolve)
from .directory_management import DirectoryConfig
from .input_config import InputConfig
from . import keywords as kw
from .keywords import SectionType

logger = log.getLogger(__name__)

_ALLOWED_SECTIONS: set[SectionType] = {kw.DELIVERABLES, kw.FETCHABLES}

class TransferableNotResolved(RuntimeError):
    """Raised when .path/.filename is accessed before the item is resolved.

    Distinct from FileNotFoundError (which resolve() raises when the glob
    matches nothing): 'not resolved' means resolution was never attempted, not
    that the input is missing.
    """


@dataclass
class Transferable:
    """One file to move or produce.

    - Fetchables specify `glob` (searched on disk).
    - Deliverables specify `filename` template (formatted at runtime, resolved when written).

    A static deliverable (no '{}' tokens) has its target_path right away:

        land = files.deliverables.land_mask
        write_image(land.target_path, mask)
        land.produced(land.target_path)

    A templated one is formatted first:

        raster = files.deliverables.class_raster
        raster.format_filename(schema="terrain")
        build_class_raster(..., out_path=raster.target_path)
        raster.produced(raster.target_path)

        raster.path        # .../generated/rasters/terrain_class_map.tif
    """

    # Fixed after construction. The YAML key is `filename`; it is stored as
    # filename_template because it may hold {} tokens filled in at run time.
    _SPEC_FIELDS = ("name", "glob", "filename_template", "location")

    name: str
    location: Path
    glob: str | None = None
    filename_template: str | None = None  # Raw template from YAML 'filename'

    # resolution state: set only by resolve() (fetchable) or bind() (deliverable)
    _resolved: bool = field(default=False, init=False, repr=False)
    _filename: str | None = field(default=None, init=False, repr=False)
    _attributes: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    _result: Any = field(default=None, init=False, repr=False)   # what produced() was given

    def __post_init__(self) -> None:
        # A static deliverable (no '{}' format tokens) knows its target filename at construction.
        if self.filename_template and "{" not in self.filename_template:
            self._filename = self.filename_template

    # -- Spec Lock -------------------------------------------------------------

    def __setattr__(self, key: str, value: Any) -> None:
        if key in self._SPEC_FIELDS and key in self.__dict__:
            msg = f"{type(self).__name__}.{key} is fixed after construction."
            fail(logger, msg, AttributeError)
        super().__setattr__(key, value)

    # -- Construction ----------------------------------------------------------

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, section: SectionType) -> "Transferable":
        """Build a Transferable from a config item dict, validating strictly.

        Rejects non-mapping items, unknown fields, and missing required fields
        (name/glob/location), each with a message naming the offending item and
        section, so a malformed deliverables/fetchables entry fails at config
        load, not deep in a stage.
        """
        if not isinstance(raw, dict):
            msg = f"{section} item is not a mapping (got {type(raw).__name__}): {raw!r}"
            fail(logger, msg, ValueError)

        name = raw.get("name")
        location = raw.get("location")

        if not name:
            msg = f"{section} item missing 'name': {raw!r}"
            fail(logger, msg, ValueError)

        if not location or str(location).strip() == "":
            msg = f"{section} item {name!r}: 'location' is empty"
            fail(logger, msg, ValueError)

        # Fetchables
        if section == kw.FETCHABLES:
            if "glob" not in raw:
                msg = f"{section} item {name!r}: fetchables require a 'glob' field"
                fail(logger, msg, ValueError)
            return cls(
                name=str(name),
                glob=str(raw["glob"]),
                location=Path(str(location)),
            )

        # Deliverables section
        if section == kw.DELIVERABLES:
            if "filename" not in raw:
                msg = f"{section} item {name!r}: deliverables require a 'filename' field"
                fail(logger, msg, ValueError)
            return cls(
                name=str(name),
                filename_template=str(raw["filename"]),
                location=Path(str(location)),
            )

        msg = f"Unknown section {section!r} for item {name!r}; expected one of {sorted(_ALLOWED_SECTIONS)}."
        fail(logger, msg, ValueError)

    # -- Pre-write Formatting & Target Paths (Deliverables) -------------------------
    def format_filename(self, **kwargs: Any) -> str:
        """Fill runtime format parameters (e.g. schema="terrain").

        Updates target_path so the stage knows where to write.
        Does NOT set _resolved = True.
        """
        if not self.filename_template:
            msg = f"{self.name!r} has no filename template defined."
            fail(logger, msg, ValueError)

        formatted = self.filename_template.format(**kwargs)
        self._filename = formatted
        return formatted

    @property
    def target_path(self) -> Path:
        """The path where the stage should write this deliverable.

        Available immediately for static deliverables, or after format_filename() for templated ones.
        """
        if not self._filename:
            msg = (
                f"{self.name!r} has unformatted placeholders in template {self.filename_template!r}. "
                f"Call format_filename(...) before writing."
            )
            fail(logger, msg, RuntimeError)
        return self.location / self._filename
    
    # -- Public Lifecycle Execution --------------------------------------------

    def resolve(self) -> Path:
        """Fetchables: Globs location and binds newest match on disk."""
        if not self.glob:
            msg = f"{self.name!r} cannot be glob-resolved (no 'glob' specified)."
            fail(logger, msg, ValueError)

        self._filename = identify_latest_file(self.location, self.glob)
        self._resolved = True
        return self.path

    def produced(self, result: Any | None) -> Path | None:
        """Deliverables: Validates write result, extracts attributes, and marks resolved.

        Accepts a Path, an object with a .path (and optional .attributes), or
        None (for skipped/optional outputs).
        """
        if result is None:
            return None  # Unwritten optional output stays unresolved

        raw_path = getattr(result, "path", result)
        written_path = raw_path if isinstance(raw_path, Path) else Path(raw_path)

        # Validation: check written location against expected target
        if self._filename:
            expected = self.target_path.resolve()
            actual = written_path.resolve()
            if actual != expected:
                logger.warn(f"{self.name!r}: output written to {actual} but expected target was {expected}")
        elif written_path.parent.resolve() != self.location.resolve():
            logger.warn(f"{self.name!r}: written to {written_path.parent} but declared location is {self.location}")

        self._filename = written_path.name
        self._result = result
        self._attributes = dict(getattr(result, "attributes", {}) or {})
        self._resolved = True
        return self.path

    # -- Resolved State Accessors ----------------------------------------------

    @property
    def resolved(self) -> bool:
        """True if fetchable was found on disk or deliverable was produced."""
        return self._resolved

    def _require_resolved(self) -> None:
        """Raise TransferableNotResolved unless the item was found or produced."""
        if not self._resolved:
            msg = f"{self.name!r} is not resolved: the file has not been found (fetchable) or produced (deliverable)."
            fail(logger, msg, TransferableNotResolved)

    @property
    def path(self) -> Path:
        """Full path to the resolved file. Raises if not yet resolved."""
        self._require_resolved()
        return self.location / self._filename

    @property
    def filename(self) -> str:
        """Resolved filename (name only). Raises if not yet resolved."""
        self._require_resolved()
        return self._filename

    @property
    def attributes(self) -> dict[str, Any]:
        """Writer-captured statistics, if produced() was given an object with .attributes."""
        return dict(self._attributes)

    @property
    def result(self) -> Any:
        """What produced() was given, or None if unresolved."""
        return self._result


class TransferGroup:
    """Name-keyed collection of Transferables for one section (deliverables or fetchables).

    Supports:
        group.source_image         # attribute access by item name
        group["source_image"]      # dict/item access
        for t in group: ...        # iteration over Transferable instances

    Batch operations, one per section:
        files.fetchables.resolve_all()                        # FileNotFoundError lists every miss
        files.deliverables.format_filenames(schema="terrain")
        files.deliverables.resolved_items()                   # written to disk
        files.deliverables.unresolved_items()                 # optional outputs not produced
    """

    def __init__(self, items: list[Transferable], *, section: SectionType) -> None:
        if section not in _ALLOWED_SECTIONS:
            msg = f"Invalid group section {section!r}. Must be one of {sorted(_ALLOWED_SECTIONS)}."
            fail(logger, msg, ValueError)
        
        self._section: SectionType = section
        self._items: dict[str, Transferable] = {}

        for t in items:
            if t.name in self._items:
                msg = f"Duplicate {section} item name {t.name!r}; names must be unique within a section."
                fail(logger, msg, ValueError)
            self._items[t.name] = t

    @property
    def section(self) -> SectionType:
        """The section type of this group ('deliverables' or 'fetchables')."""
        return self._section
    
    # -- Accessors & Iteration -------------------------------------------------

    def get(self, name: str) -> Transferable:
        """Fetch item by name or raise KeyError with available options."""
        if name not in self._items:
            msg = f"No {self._section} item {name!r}. Known items: {sorted(self._items)}"
            fail(logger, msg, KeyError)
        return self._items[name]

    def as_dict(self) -> dict[str, Transferable]:
        """Return shallow copy of internal {name: Transferable} mapping."""
        return dict(self._items)

    def __getattr__(self, name: str) -> Transferable:
        # Guard internal / dunder attributes during copy, pickle, or initialization
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._items[name]
        except KeyError:
            # Not fail(): hasattr() and getattr(..., default) probe through here, and a
            # miss is not an error for them, so it must not be logged as one.
            raise AttributeError(
                f"No {self._section} item {name!r}. Known items: {sorted(self._items)}"
            )

    def __getitem__(self, name: str) -> Transferable:
        return self.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._items

    def __iter__(self) -> Iterator[Transferable]:
        return iter(self._items.values())

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"TransferGroup({self._section!r}, {len(self._items)} item(s))"

    # -- Deliverable Group Helpers ---------------------------------------------

    def format_filenames(self, **kwargs: Any) -> dict[str, str]:
        """Batch format all templated deliverables in this group with runtime parameters.

        Example:
            files.deliverables.format_filenames(schema="terrain")

        Returns a dictionary of {item_name: formatted_filename}.
        Deliverables-only operation.
        """
        if self._section != kw.DELIVERABLES:
            msg = f"Cannot call format_filenames() on '{self._section}' group; formatting is only for deliverables."
            fail(logger, msg, TypeError)
        
        formatted_names: dict[str, str] = {}
        for t in self._items.values():
            if t.filename_template:
                formatted_names[t.name] = t.format_filename(**kwargs)
        return formatted_names
    
    # -- Fetchable Group Resolution --------------------------------------------
    
    def resolve_all(self) -> dict[str, Path]:
        """Batch resolve every fetchable item in the group by globbing disk locations.

        Aggregates all missing files into a single FileNotFoundError listing
        every missing input at once.

        Returns {name: resolved Path}.
        """
        if self._section != kw.FETCHABLES:
            msg = f"Cannot call resolve_all() on '{self._section}' group; resolve_all() is only for fetchables."
            fail(logger, msg, TypeError)

        resolved: dict[str, Path] = {}
        misses: list[str] = []

        for t in self._items.values():
            try:
                resolved[t.name] = t.resolve()
            except FileNotFoundError:
                misses.append(f"{t.name!r} (glob {t.glob!r} in {t.location})")

        if misses:
            msg = f"{self._section}: {len(misses)} unresolved missing input(s):\n  - " + "\n  - ".join(misses)
            fail(logger, msg, FileNotFoundError)

        return resolved

    # -- State Queries ---------------------------------------------------------

    @property
    def resolved(self) -> bool:
        """True if ALL items in the group are resolved / produced (or if group is empty)."""
        if not self._items:
            return True
        return all(t.resolved for t in self._items.values())

    def resolved_items(self) -> list[Transferable]:
        """List of items that have been found (fetchables) or produced (deliverables)."""
        return [t for t in self._items.values() if t.resolved]

    def unresolved_items(self) -> list[Transferable]:
        """List of items that remain unfound (fetchables) or unproduced (deliverables)."""
        return [t for t in self._items.values() if not t.resolved]


class FilesConfig:
    """Typed, attribute-style access to the run's transferable files.

        files = FilesConfig(input_config, directories)
        files.deliverables.land_mask        # Transferable
        files.fetchables.source_image       # Transferable

    Both sections are optional in configuration; absent sections yield an empty group.

    Each item's `location` may reference the directory layout as
    ${dirs.<section>.<name>} (e.g. ${dirs.world.rasters}); it is resolved
    through the DirectoryConfig before the Transferable is built.

    Construction eagerly resolves fetchables (unless resolve_fetchables=False):
    each fetchable's glob is matched against its location and bound to the newest file.
    Deliverables are left unresolved: their target filenames are formatted as needed
    and marked resolved when written via produced().

    A run, start to finish:

        files = FilesConfig(input_config, dirs)              # fetchables found on disk
        image = files.fetchables.source_image.path
        target = files.deliverables.land_mask.target_path
        write_image(target, mask)
        files.deliverables.land_mask.produced(target)
        files.deliverables.resolved                          # True once every deliverable is written
    """

    def __init__(
        self,
        config: InputConfig,
        dirs: DirectoryConfig,
        resolve_fetchables: bool = True,
    ) -> None:
        self.deliverables: TransferGroup = self._build_group(
            config, dirs, kw.DELIVERABLES, resolve=False
        )
        self.fetchables: TransferGroup = self._build_group(
            config, dirs, kw.FETCHABLES, resolve=resolve_fetchables
        )

    @staticmethod
    def _locate(item: Any, dirs: DirectoryConfig) -> Any:
        """Resolve ${dirs...} references in an item's `location` (other items pass through)."""
        if isinstance(item, dict) and isinstance(item.get("location"), str):
            return {**item, "location": dirs.resolve(item["location"])}
        return item

    @staticmethod
    def _build_group(
        config: InputConfig, dirs: DirectoryConfig, section: SectionType, *, resolve: bool = False
    ) -> TransferGroup:
        raw = config.raw(section, default=[])
        if raw in (None, ""):
            raw = []
        if not isinstance(raw, (list, tuple)):
            msg = f"'{section}' must be a list of item mappings (got {type(raw).__name__})."
            fail(logger, msg, ValueError)
        
        items = [
            Transferable.from_dict(FilesConfig._locate(item, dirs), section=section)
            for item in raw
        ]
        group = TransferGroup(items, section=section)

        if resolve:
            group.resolve_all()  # Glob matches and aggregates missing input errors

        return group

    def format_deliverables(self, **kwargs: Any) -> dict[str, str]:
        """Convenience pass-through to format all templated deliverables in one call."""
        return self.deliverables.format_filenames(**kwargs)
    
    def __repr__(self) -> str:
        return (f"{type(self).__name__}("
                f"deliverables={len(self.deliverables)}, "
                f"fetchables={len(self.fetchables)})")

    def __str__(self) -> str:
        lines = [f"{type(self).__name__}:"]

        # Fetchables output section
        lines.append(f"  fetchables: [{len(self.fetchables)} item(s)]")
        for t in self.fetchables:
            if t.resolved:
                lines.append(f"    - {t.name}: {t.path}")
            else:
                lines.append(f"    - {t.name}: {t.glob} @ {t.location} (unresolved)")

        # Deliverables output section
        lines.append(f"  deliverables: [{len(self.deliverables)} item(s)]")
        for t in self.deliverables:
            if t.resolved:
                lines.append(f"    - {t.name}: {t.path} [produced]")
            elif t._filename:
                lines.append(f"    - {t.name}: {t.target_path} (unproduced)")
            else:
                lines.append(
                    f"    - {t.name}: {t.filename_template} @ {t.location} (unformatted)"
                )

        return "\n".join(lines)
