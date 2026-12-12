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
    
    def get_colors(self, schema: str, role:str|None=None) -> Dict[str, str]:
        '''
        return the defines for a given schema
        if role provided return defines within schema+role
        '''
        if schema not in self.defines:
            available_schemas = sorted(self.defines)
            raise KeyError(
                f"Missing schema='{schema}' in registry. Available schemas={available_schemas}."
            )
        
        print(schema, self.defines[schema])
        filtered_defines = {}
        for id, classdef in self.defines[schema].items():
            #role not available on classdef, skip to next one
            if role is not None and classdef.role != role:
                continue
            
            filtered_defines[classdef.name] = classdef.color
        return filtered_defines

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
    def get_sections(self) -> list[str]:
        return list(self.run_scheme.keys())
    
    def get_keys(self, section: str) -> list[str]:
        try:
            return list(self.run_scheme[section].keys())
        except KeyError as exc:
            raise KeyError(f"Unknown section='{section}'. Sections={list(self.run_scheme)}") from exc
        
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

    def get_registry_sections(self) -> list[str]:
        """Return all section names defined in the class registry config."""
        return list(self.registry.defines.keys())
    
    def validate(self) -> None:
        """Validate that all IDs in the run scheme exist in the registry."""
        validate_scheme_against_registry(scheme=self.scheme, registry=self.registry)

    def get_even_odd_configs(self) -> tuple[Dict[str, tuple[int, ClassDef]], Dict[str, tuple[int, ClassDef]]]:
        """Return two dicts mapping section names to (id, ClassDef) tuples for even and odd parities."""
        even_cfg: dict[str, tuple[int, ClassDef]] = {}
        odd_cfg: dict[str, tuple[int, ClassDef]] = {}

        for section in self.scheme.get_sections():
            even_cfg[section] = self.resolve(section=section, parity="even")
            odd_cfg[section] = self.resolve(section=section, parity="odd")

        return even_cfg, odd_cfg
    
    def get_roles(self, schema: str, role:str|None=None) -> Dict[int, str]:
        """Return a mapping of class_id to role for all classes in the given section."""
        return self.registry.get_roles(schema=schema, role=role)
    def get_registry_colors(self, schema: str, role:str|None=None):
        return self.registry.get_colors(schema=schema, role=role)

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
    )


def read_class_resolver_from_extract(extract: ExtractConfig) -> ClassConfig:
    """The ClassConfig an ExtractConfig carries (set by extract_config_from_pipeline)."""
    if extract.class_config is None:
        fail(logger, "ExtractConfig has no class_config; build it with extract_config_from_pipeline().", ValueError)
    return extract.class_config
