"""Typed models for the class system and the sketch extraction run.

Config files are read by mapcreator.environ (includes, references, typed
access); this module turns the resolved values into dataclasses the pipeline
works with:

- ClassRegistry, RunSchemeConfig, ClassConfig: classes and colors per schema
  (the world's definitions/class_registry.yml and class_run_scheme.yml, copied from config/world_template/)
- ExtractConfig: one sketch extraction run (config/stages/extract_sketch.yml)

Entry points: class_config_from_input(cfg) and extract_config_from_pipeline(p).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, Any, Literal, Mapping
from pathlib import Path

from mapcreator import log
from mapcreator.utils.errors import fail
from mapcreator.extract.sketch.regions import ChannelJoin

if TYPE_CHECKING:
    from mapcreator.environ import InputConfig, PipelineConfig

logger = log.getLogger(__name__)

Parity = Literal["odd", "even", "none"]

# ID used when falling back to a section's default registry entry
DEFAULT_CLASS_ID = -1

# --- Dataclasses ---------------------------------------------------------
@dataclass(frozen=True)
class ClassDef:
    """Definition of a single class ID within a section."""
    name: str
    color: str
    role: str | None = None #apples to palletete. Used for overlaying
    strength: float | None = None #applies to palette. Used for overlaying
    smooth_px: int | None = None #applies to palette. Used for overlaying

@dataclass(frozen=True)
class ClassRegistry:
    # section -> (id -> ClassDef)
    # "default" entries in the YAML are stored under id DEFAULT_CLASS_ID (-1).
    defines: Mapping[str, Mapping[int, ClassDef]] = field(default_factory=dict)

    def get(self, schema: str, class_id: int) -> ClassDef:
        try:
            return self.defines[schema][class_id]
        except KeyError as exc:
            available_sechema = sorted(self.defines)
            available_ids = sorted(self.defines.get(schema, {}).keys())
            raise KeyError(
                f"Missing class definition for section='{schema}', id={class_id}. "
                f"Schema={available_sechema}. IDs in section={available_ids}"
            ) from exc
    
    def schema(self, schema: str) -> Mapping[int, ClassDef]:
        """A schema's classes (id -> ClassDef); an unknown schema fails, listing the known ones."""
        if schema not in self.defines:
            raise KeyError(f"Unknown schema {schema!r}. Schemas: {sorted(self.defines)}")
        return self.defines[schema]

    def colors(self, schema: str) -> dict[int, str]:
        """Class id -> hex color for a schema's real classes (the default entry, id -1, is left out)."""
        return {cid: d.color for cid, d in self.schema(schema).items() if cid != DEFAULT_CLASS_ID}

    def class_id(self, schema: str, name_or_id: str | int) -> int:
        """
        The id of a class given its name (any case) or id ("Mountain", "10", 10).
        Fails, listing the schema's classes, if there is no such class.
        """
        classes = {cid: d for cid, d in self.schema(schema).items() if cid != DEFAULT_CLASS_ID}
        text = str(name_or_id).strip()
        if text.lstrip("-").isdigit() and int(text) in classes:
            return int(text)
        for cid, d in classes.items():
            if d.name.lower() == text.lower():
                return cid
        known = ", ".join(f"{cid}={d.name}" for cid, d in sorted(classes.items()))
        raise KeyError(f"No class {name_or_id!r} in schema {schema!r}. Classes: {known}")

    def get_roles(self, schema: str, role:str|None=None) -> Dict[int, str]:
        """Return a mapping of class_id to role for all classes in the given schema."""
        if role is None:
            try:
                return {class_id: str(class_def.role) for class_id, class_def in self.defines[schema].items()}
            except KeyError as exc:
                available_sections = sorted(self.defines)
                raise KeyError(
                    f"Missing section='{schema}' when getting roles. "
                    f"Available sections={available_sections}."
                ) from exc
        else:
            role_defs = {}
            for class_id, class_def in self.defines.get(schema, {}).items():
                if class_def.role == role:
                    role_defs[class_id] = class_def
            if not role_defs:
                available_roles = set(
                    class_def.role for class_def in self.defines.get(schema, {}).values()
                )
                raise KeyError(
                    f"No classes with role='{role}' found in section='{schema}'. "
                    f"Available roles in section={available_roles}."
                )
            return role_defs

@dataclass(frozen=True)
class RunSchemeConfig:
    # section -> {"odd": id, "even": id}
    run_scheme: Mapping[str, Mapping[Parity, int]] = field(default_factory=dict)

    def pick_id(self, section: str, parity: Parity) -> int:
        """Return the class id for a section/parity, with fallback.

        Behavior:
        - If the section exists and has an explicit mapping for ``parity``,
          return that id.
        - If the section exists but does not define this ``parity``, return
          ``DEFAULT_CLASS_ID`` so callers can resolve the section's default
          definition from the class registry.
        - If the section itself is missing, raise ``KeyError`` as before.
        """
        section_mapping = self.run_scheme.get(section)
        if section_mapping is None:
            raise KeyError(
                f"Missing run scheme section='{section}'. "
                f"Sections={list(self.run_scheme)}"
            )

        if parity in section_mapping:
            return int(section_mapping[parity])

        # Fallback: let callers use the section's default definition in the
        # registry, which is stored under DEFAULT_CLASS_ID (-1).
        logger.warn(
            f"Missing run scheme mapping for section='{section}', parity='{parity}'. "
            f"Falling back to DEFAULT_CLASS_ID={DEFAULT_CLASS_ID}."
        )
        return DEFAULT_CLASS_ID
    
@dataclass(frozen=True)
class ClassConfig:
    registry: ClassRegistry
    scheme: RunSchemeConfig

    def resolve(self, *, section: str, parity: Parity) -> tuple[int, ClassDef]:
        class_id = self.scheme.pick_id(section, parity)
        class_def = self.registry.get(section, class_id)
        return class_id, class_def
    
    def get_run_scheme_sections(self) -> list[str]:
        """Return all section names defined in the run scheme config."""
        return list(self.scheme.run_scheme.keys())

    
    def validate(self) -> None:
        """Validate that all IDs in the run scheme exist in the registry."""
        validate_scheme_against_registry(scheme=self.scheme, registry=self.registry)

@dataclass(frozen=True)
class SketchOutputs:
    """
    Where a sketch run writes, from the stage's deliverables (one folder and
    file name per output, in stages/extract_sketch.yml). The workflow writes
    to these paths and nothing else; each run overwrites the last.

    Paths are fixed for one sketch: {sketch} is filled with its file stem.
    Per-schema outputs ({schema}) are filled by labeled_vectors()/class_raster().
    """
    outline: Path
    land_mask: Path
    even_vectors: Path
    odd_vectors: Path
    steps: Path
    labeled_vectors_dir: Path
    labeled_vectors_name: str           # template with {schema}
    class_raster_dir: Path
    class_raster_name: str              # template with {schema}
    edited_outline: Path | None = None  # the hand-fixed outline (edits/outlines/), if the stage declares one

    REQUIRED = ("outline", "land_mask", "even_vectors", "odd_vectors", "labeled_vectors", "class_raster", "steps")

    def labeled_vectors(self, schema: str) -> Path:
        """The labeled polygons file for one schema (base, terrain, climate, ...)."""
        return self.labeled_vectors_dir / self.labeled_vectors_name.format(schema=schema)

    def class_raster(self, schema: str) -> Path:
        """The class raster for one schema."""
        return self.class_raster_dir / self.class_raster_name.format(schema=schema)

    @classmethod
    def from_deliverables(cls, deliverables: Any, sketch: str) -> SketchOutputs:
        """Build from a stage's deliverables group, filling {sketch} with the sketch's stem."""
        names = {t.name for t in deliverables}
        missing = [n for n in cls.REQUIRED if n not in names]
        if missing:
            fail(logger, f"The stage declares no deliverable(s) {missing}; add them to stages/extract_sketch.yml.", KeyError)

        def path(name: str) -> Path:
            t = deliverables.get(name)
            return t.location / t.filename_template.format(sketch=sketch)

        def template(name: str) -> tuple[Path, str]:
            t = deliverables.get(name)
            return t.location, t.filename_template.replace("{sketch}", sketch)

        edited = path("edited_outline") if "edited_outline" in names else None
        labeled_dir, labeled_name = template("labeled_vectors")
        raster_dir, raster_name = template("class_raster")
        return cls(
            outline=path("outline"),
            land_mask=path("land_mask"),
            even_vectors=path("even_vectors"),
            odd_vectors=path("odd_vectors"),
            steps=path("steps"),
            labeled_vectors_dir=labeled_dir,
            labeled_vectors_name=labeled_name,
            class_raster_dir=raster_dir,
            class_raster_name=raster_name,
            edited_outline=edited,
        )


@dataclass
class ExtractConfig:
    """Configuration for the image/vector/raster extraction pipeline.

    Built from a run's config by extract_config_from_pipeline(); the field
    defaults only apply when constructing one by hand (tests, scripts).
    """
    #input, and where outputs go (None: write nothing)
    image: Path | None = None
    outputs: SketchOutputs | None = None

    #classes and colors (registry + run scheme), resolved from the run's config
    class_config: ClassConfig | None = None

    #image data
    image_shape: tuple | None = None

    #map extent
    xmin: float | None = None
    ymin: float | None = None
    xmax: float | None = None
    ymax: float | None = None
    
    # polygon generation
    crs: str = "EPSG:3857"
    min_points: int | None = None
    min_area: float | None = None
    compute_extent_polygons: bool = True
    add_parity: bool = True

    # write each preprocessing step's image to steps_dir() (sketch.SAVE_STEPS, --save-steps)
    save_steps: bool = False

    # (x, y) of a pixel that should be land; if it is water, the gaps are reported
    # (sketch.LAND_POINT, --land-point)
    land_point: tuple[int, int] | None = None

    # the input is an outline (line art) to read as is, not a drawing to trace
    # (sketch.INPUT_IS_OUTLINE, --outline)
    input_is_outline: bool = False

    # use the hand-fixed outline (outputs.edited_outline) in place of tracing when
    # it exists (sketch.USE_EDITED_OUTLINE; --trace turns it off for one run)
    use_edited_outline: bool = True

    # join pinched-shut ravines to the open water (sketch.JOIN_CHANNELS); None: off
    channels: ChannelJoin | None = None

    def edited_outline(self) -> Path | None:
        """The hand-fixed outline to use in place of tracing: set, turned on, and on disk; else None."""
        if not self.use_edited_outline or self.outputs is None or self.outputs.edited_outline is None:
            return None
        path = self.outputs.edited_outline
        return path if path.is_file() else None

    def outline_file(self) -> Path | None:
        """
        The outline to read instead of tracing: your edited outline when there
        is one (it's the hand fix), else the input itself when it is an outline
        (input_is_outline), else None (trace the input).
        """
        edited = self.edited_outline()
        if edited is not None:
            return edited
        return self.image if self.input_is_outline else None

    def steps_dir(self) -> Path | None:
        """Where step images go (the `steps` deliverable), or None when off or not writing."""
        if not self.save_steps or self.outputs is None:
            return None
        return self.outputs.steps
  
# class_id, class_def = class_cfg.resolve(section="terrain", parity="odd")
# class_id -> 0
# class_def.name -> "Waterbody"
# class_def.color -> "#8BBBEB"

# --- Builders: resolved values -> dataclasses ------------------------------
def build_run_scheme_config(raw: Dict[str, Any]) -> RunSchemeConfig:
    rs_raw = raw.get("run_scheme") or {}
    run_scheme: Dict[str, Dict[Parity, int]] = {}

    for section, mapping in rs_raw.items():
        if not isinstance(mapping, dict):
            raise ValueError(f"run_scheme['{section}'] must be a mapping.")

        # Only coerce known parities; allow either or both to be present.
        section_mapping: Dict[Parity, int] = {}
        for key in ("odd", "even"):
            if key in mapping:
                section_mapping[key] = int(mapping[key])

        run_scheme[section] = section_mapping

    return RunSchemeConfig(run_scheme=run_scheme)

def build_class_registry(raw: Dict[str, Any]) -> ClassRegistry:
    classes_raw = raw.get("classes") or {}
    defines: Dict[str, Dict[int, ClassDef]] = {}

    for section, section_block in classes_raw.items():
        if not isinstance(section_block, dict):
            raise ValueError(f"classes['{section}'] must be a mapping.")
        defs_raw = section_block.get("defines") or {}
        if not isinstance(defs_raw, dict):
            raise ValueError(f"classes['{section}'].defines must be a mapping of id -> spec.")

        defines[section] = {}
        for class_id, spec in defs_raw.items():
            if not isinstance(spec, dict):
                raise ValueError(f"classes['{section}'].defines['{class_id}'] must be a mapping.")
            if "color" not in spec:
                raise ValueError(f"Missing 'color' for section='{section}', id={class_id}.")
            name = spec.get("name", str(class_id))
            role = spec.get("role", None)
            strength = spec.get("strength", None)
            smooth_px = spec.get("smooth_px", None)

            # Special-case "default" so each section can declare a fallback
            # definition that is used when the run scheme doesn't define a
            # parity-specific id.
            if class_id == "default":
                class_id = DEFAULT_CLASS_ID
            else:
                try:
                    class_id = int(class_id)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid class id '{class_id}' for section='{section}'. "
                        "Expected an integer id or the special key 'default'."
                    ) from exc
                    # continue

            defines[section][class_id] = ClassDef(name=name, color=str(spec["color"]), role=role, strength=strength, smooth_px=smooth_px)

    return ClassRegistry(defines=defines)

def build_class_resolver(
    *,
    registry: ClassRegistry,
    scheme: RunSchemeConfig,
    validate: bool = True,
) -> ClassConfig:
    if validate:
        validate_scheme_against_registry(scheme=scheme, registry=registry)
    return ClassConfig(registry=registry, scheme=scheme)

#--- Config validators ----------------------------------------------------
def validate_scheme_against_registry(*, scheme: RunSchemeConfig, registry: ClassRegistry) -> None:
    for section, mapping in scheme.run_scheme.items():
        if section not in registry.defines:
            raise ValueError(f"run_scheme section '{section}' missing in registry.")
        ids_defined = registry.defines[section].keys()
        missing = [cid for cid in mapping.values() if cid not in ids_defined]
        if missing:
            raise ValueError(f"run_scheme section '{section}' references missing ids: {missing}")

#--- Public API -----------------------------------------------------------
def class_config_from_input(cfg: InputConfig, *, validate: bool = True) -> ClassConfig:
    """The class registry and run scheme from a run's resolved config.

    Both come from global definition files a stage includes
    (the world's class_registry.yml and class_run_scheme.yml, which
    `mapc initialize` copies from config/world_template/definitions/).
    """
    for key in ("classes", "run_scheme"):
        if key not in cfg:
            fail(logger, f"Config has no '{key}' section; run `mapc initialize <world>` to add {'class_registry' if key == 'classes' else 'class_run_scheme'}.yml to the world's config.", KeyError)
    registry = build_class_registry({"classes": cfg.raw("classes")})
    scheme = build_run_scheme_config({"run_scheme": cfg.raw("run_scheme")})
    return build_class_resolver(registry=registry, scheme=scheme, validate=validate)


def extract_config_from_pipeline(p: PipelineConfig, *, image_fetchable: str = "sketch_image") -> ExtractConfig:
    """An ExtractConfig for a sketch run, from its PipelineConfig.

    The image is the stage's fetchable (the newest matching source file), the
    output paths are the stage's deliverables, and every tunable comes from
    the world's own settings.
    """
    cfg = p.cfg
    image = p.transfers.fetchables.get(image_fetchable).path
    return ExtractConfig(
        image=image,
        outputs=SketchOutputs.from_deliverables(p.transfers.deliverables, sketch=image.stem),
        class_config=class_config_from_input(cfg),
        xmin=cfg.get_float("grid.XMIN"),
        ymin=cfg.get_float("grid.YMIN"),
        xmax=cfg.get_float("grid.XMAX"),
        ymax=cfg.get_float("grid.YMAX"),
        crs=cfg.get_str("grid.CRS"),
        min_points=cfg.get_int("vectorize.MIN_POINTS"),
        min_area=cfg.get_float("vectorize.MIN_AREA"),
        compute_extent_polygons=cfg.get_bool("sketch.COMPUTE_EXTENT_POLYGONS"), #serves as a parity=0 (an ocean) background for the sketch
        add_parity=cfg.get_bool("sketch.ADD_PARITY"),
        save_steps=cfg.get_bool("sketch.SAVE_STEPS"),
        land_point=parse_point(cfg.raw("sketch").get("LAND_POINT")),
        use_edited_outline=bool(cfg.raw("sketch").get("USE_EDITED_OUTLINE", True)),
        input_is_outline=bool(cfg.raw("sketch").get("INPUT_IS_OUTLINE", False)),
        channels=channel_rule(cfg),
    )


def channel_rule(cfg: InputConfig) -> ChannelJoin | None:
    """The channel-joining rule from sketch.JOIN_CHANNELS and its limits; None when off."""
    if not cfg.get_bool("sketch.JOIN_CHANNELS"):
        return None
    return ChannelJoin(
        max_width=cfg.get_int("sketch.CHANNEL_MAX_WIDTH"),
        max_gap=cfg.get_int("sketch.CHANNEL_MAX_GAP"),
        min_length_ratio=float(cfg.raw("sketch").get("CHANNEL_MIN_LENGTH_RATIO", 4)),
    )


def parse_point(value: Any) -> tuple[int, int] | None:
    """A pixel position from config or the command line: [x, y], "x,y" or None."""
    if value is None or value == "" or value == []:
        return None
    parts = value.split(",") if isinstance(value, str) else list(value)
    if len(parts) != 2:
        fail(logger, f"A point is two numbers, x and y (got {value!r}).", ValueError)
    try:
        return int(float(parts[0])), int(float(parts[1]))
    except (TypeError, ValueError):
        fail(logger, f"A point is two numbers, x and y (got {value!r}).", ValueError)


def read_class_resolver_from_extract(extract: ExtractConfig) -> ClassConfig:
    """The ClassConfig an ExtractConfig carries (set by extract_config_from_pipeline)."""
    if extract.class_config is None:
        fail(logger, "ExtractConfig has no class_config; build it with extract_config_from_pipeline().", ValueError)
    return extract.class_config
