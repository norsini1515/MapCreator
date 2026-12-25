"""
mapcreator/extract/sketch/workflow.py

Sketch extraction. A black-and-white sketch holds two regions: inside and
outside its outlines (land and water, plug and hole, even and odd). Everything
is built from that one land mask:

    sketch --outline--> lines --land_mask--> mask --class_rasters--> one class raster per schema
                                                  \\--polygon_sets--> even/odd polygons
                                                                    \\--labeled_vectors--> per schema

- outline          the sketch traced to 1px lines, or your edited outline
                   (edits/outlines/), which is just another input
- land_mask        fill the outline into a boolean mask (True: land)
- class_rasters    per schema (base, terrain, climate), the run scheme picks
                   the class for each region: land -> its even id, water ->
                   its odd id. A lookup on the mask, so it is exact.
- polygon_sets     the mask as polygons, split by nesting depth: even depth
                   (land shells, holes for lakes) and odd depth (water)
- labeled_vectors  the even/odd polygons with each schema's classes attached

Computing and writing are separate: each write_* function writes to the
stage's deliverables (ExtractConfig.outputs) and returns what it wrote, or
nothing when outputs is None. Each run overwrites the last.

One function per command, each computing as far as it needs and writing only
its own products:

    extract_outline   outline PNG
    extract_image     outline + land mask PNGs
    extract_vectors   land mask + even/odd and labeled GeoJSON
    extract_rasters   land mask + class rasters (.tif)
    extract_all       outline + land mask + class rasters + vectors
"""

from __future__ import annotations

import shutil
from pathlib import Path

import geopandas as gpd
import numpy as np

from mapcreator import log
from mapcreator.config.models import ClassConfig, ClassDef, ExtractConfig, read_class_resolver_from_extract
from mapcreator.extract.sketch.image_utils import bool_to_u8, detect_dimensions, is_binary_image, write_image
from mapcreator.extract.sketch.preprocess import clear_steps, outline_image, process_image, read_source
from mapcreator.geo.exporters import export_gdf
from mapcreator.geo.gdf_tools import merge_gdfs
from mapcreator.geo.rasters import write_class_raster
from mapcreator.geo.transform import affine_from_meta
from mapcreator.utils.errors import fail
from mapcreator.vectorize.polygonize import extract_polygons_from_binary, polygons_to_gdf

logger = log.getLogger(__name__)


# -- the land mask ---------------------------------------------------------------

def outline(image: Path, tracing_cfg: ExtractConfig) -> np.ndarray | None:
    """
    The sketch's outline (True: line), written to the `outline` output when
    outputs are set: your edited outline when there is one, else the input
    itself when it is an outline (input_is_outline), both passed through
    unchanged; else the sketch traced. None, writing nothing, when the input
    is black and white and not marked as an outline (a land mask has no outline).
    """
    logger.process_step(f"Outlining {image.name}")
    steps = tracing_cfg.steps_dir()
    clear_steps(steps)
    gray = read_source(image, steps)
    if not tracing_cfg.input_is_outline and is_binary_image(gray):
        logger.warning(
            f"{image.name} is already black and white, so it is read as the land mask: it has no outline. "
            "If it is line art, pass --outline (or set sketch.INPUT_IS_OUTLINE: true)."
        )
        return None
    edited = tracing_cfg.edited_outline()
    if edited is not None:
        warn_if_sketch_newer(image, edited)
    lines = outline_image(image, source=gray, outline_path=tracing_cfg.outline_file(), steps_dir=steps)
    if tracing_cfg.outputs is not None:
        write_image(tracing_cfg.outputs.outline, bool_to_u8(lines), message="Wrote outline")
    return lines


def land_mask(image: Path, tracing_cfg: ExtractConfig, *, write_outline: bool = True) -> np.ndarray:
    """
    Preprocess a sketch into its land mask (True: land, False: water).

    Writes the outline and the mask to the `outline` and `land_mask` outputs
    when outputs are set (the outline only with `write_outline`), and the step images when save_steps is on. Sets
    `tracing_cfg.image_shape` from the image if it isn't set. When the world
    has a hand-fixed outline, or the input is line art (input_is_outline),
    fills that outline in place of tracing (tracing_cfg.outline_file()).
    """
    logger.process_step(f"Extracting the land mask from {image.name}")
    outputs = tracing_cfg.outputs
    if tracing_cfg.image_shape is None:
        tracing_cfg.image_shape = detect_dimensions(image)
        logger.debug(f"Image size: {tracing_cfg.image_shape}")

    edited = tracing_cfg.edited_outline()
    if edited is not None:
        warn_if_sketch_newer(image, edited)
    mask, _ = process_image(
        src_path=image,
        out_path=outputs.outline if outputs and write_outline else None,
        land_path=outputs.land_mask if outputs else None,
        land_point=tracing_cfg.land_point,
        channels=tracing_cfg.channels,
        outline_path=tracing_cfg.outline_file(),
        input_is_outline=tracing_cfg.input_is_outline,
        steps_dir=tracing_cfg.steps_dir(),
        output_file=outputs is not None,
    )
    check_land_share(mask, tracing_cfg)
    return mask


def warn_if_sketch_newer(image: Path, edited: Path) -> bool:
    """Warn when the sketch changed after its outline was edited (the edit may be out of date)."""
    newer = image.stat().st_mtime > edited.stat().st_mtime
    if newer:
        logger.warning(
            f"{image.name} changed after you edited its outline ({edited.name}); the edit may not match it. "
            "Run with --trace to see the new tracing, or mapc edit-outline --overwrite to start a fresh edit."
        )
    return newer


LOW_LAND_SHARE = 0.05


def check_land_share(mask: np.ndarray, tracing_cfg: ExtractConfig) -> float:
    """Log how much of the image is land; warn when it is so little that a coastline gap is likely."""
    share = float(mask.mean())
    logger.info(f"Land mask: {mask.shape[1]}x{mask.shape[0]}, {share:.1%} land")
    if share < LOW_LAND_SHARE:
        hint = "" if tracing_cfg.land_point else (
            " Pass --land-point X,Y (a pixel inside your land) to find the gap,"
        )
        logger.warn(
            f"Only {share:.1%} of the image is land. If you drew a large landmass, its coastline "
            f"probably has a gap that lets the open water in.{hint} --save-steps shows the regions found."
        )
    return share


def match_shape(mask: np.ndarray, tracing_cfg: ExtractConfig) -> None:
    """Set image_shape (width, height) from the mask if unset; fail if it disagrees with the mask."""
    shape = (mask.shape[1], mask.shape[0])
    if tracing_cfg.image_shape is None:
        tracing_cfg.image_shape = shape
    elif tuple(tracing_cfg.image_shape) != shape:
        fail(logger, f"Mask is {shape[0]}x{shape[1]} but image_shape is {tracing_cfg.image_shape}.", ValueError)


# -- class rasters ---------------------------------------------------------------

def region_classes(tracing_cfg: ExtractConfig, class_config: ClassConfig | None = None) -> dict[str, tuple[int, int]]:
    """
    Per schema, the class id for each region: {schema: (land_id, water_id)}.
    Land is the run scheme's even entry, water its odd entry. (add_parity only
    changes the vectors' parity column; see TODOS.md, config.)
    """
    cc = class_config or read_class_resolver_from_extract(tracing_cfg)
    classes: dict[str, tuple[int, int]] = {}
    for schema in cc.get_run_scheme_sections():
        land_id, land_def = cc.resolve(section=schema, parity="even")
        water_id, water_def = cc.resolve(section=schema, parity="odd")
        logger.debug(f"[{schema}] land -> {land_id} ({land_def.name}), water -> {water_id} ({water_def.name})")
        for cid in (land_id, water_id):
            if not 0 <= cid <= 255:
                fail(logger, f"[{schema}] class id {cid} doesn't fit a class raster (0-255).", ValueError)
        classes[schema] = (land_id, water_id)
    return classes


def class_rasters(
    mask: np.ndarray,
    tracing_cfg: ExtractConfig,
    class_config: ClassConfig | None = None,
) -> dict[str, np.ndarray]:
    """One class raster per schema: each land pixel gets the schema's land id, each water pixel its water id."""
    match_shape(mask, tracing_cfg)
    return {
        schema: np.where(mask, land_id, water_id).astype(np.uint8)
        for schema, (land_id, water_id) in region_classes(tracing_cfg, class_config).items()
    }


def write_class_rasters(
    rasters: dict[str, np.ndarray],
    tracing_cfg: ExtractConfig,
    class_config: ClassConfig | None = None,
) -> dict[str, Path]:
    """Write each schema's raster to its `class_raster` output, with the schema's colors; {} without outputs."""
    if tracing_cfg.outputs is None:
        return {}
    cc = class_config or read_class_resolver_from_extract(tracing_cfg)
    transform = affine_from_meta(tracing_cfg)
    return {
        schema: write_class_raster(
            tracing_cfg.outputs.class_raster(schema),
            array,
            crs=tracing_cfg.crs,
            transform=transform,
            colors=cc.registry.colors(schema),
        )
        for schema, array in rasters.items()
    }


# -- vectors ---------------------------------------------------------------------

def polygon_sets(mask: np.ndarray, tracing_cfg: ExtractConfig) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """
    The mask as polygons in world coordinates: (even, odd). Even-depth
    polygons are land (with lakes as holes), odd-depth ones water (with an
    extent polygon for the open water when compute_extent_polygons is on).
    Each gets a `parity` column ("even"/"odd", or "none" with add_parity off).

    Raises ValueError if either set comes out empty.
    """
    logger.process_step("Extracting even and odd polygons from the land mask")
    match_shape(mask, tracing_cfg)
    even_polys, odd_polys = extract_polygons_from_binary(bin_img=mask, tracing_cfg=tracing_cfg)
    if not even_polys or not odd_polys:
        raise ValueError("No even (land) or odd (water) polygons extracted; check the image and preprocessing settings.")

    affine_val = affine_from_meta(tracing_cfg)
    even = polygons_to_gdf(even_polys, crs=tracing_cfg.crs, affine_val=affine_val)
    odd = polygons_to_gdf(odd_polys, crs=tracing_cfg.crs, affine_val=affine_val)
    even["parity"] = "even" if tracing_cfg.add_parity else "none"
    odd["parity"] = "odd" if tracing_cfg.add_parity else "none"
    logger.debug(f"Polygons: even={len(even)} odd={len(odd)}")
    return even, odd


def write_polygon_sets(even: gpd.GeoDataFrame, odd: gpd.GeoDataFrame, tracing_cfg: ExtractConfig) -> dict[str, Path]:
    """Write the even/odd polygons to their outputs; {} without outputs."""
    out = tracing_cfg.outputs
    if out is None:
        return {}
    return {"even_vectors": export_gdf(even, out.even_vectors), "odd_vectors": export_gdf(odd, out.odd_vectors)}


def label_vectors(gdf: gpd.GeoDataFrame, class_def: ClassDef) -> gpd.GeoDataFrame:
    """A copy of `gdf` with one column per ClassDef field (name, color, role, ...)."""
    labeled = gdf.copy()
    for key, value in class_def.__dict__.items():
        labeled[key] = value
    return labeled


def labeled_vectors(
    even: gpd.GeoDataFrame,
    odd: gpd.GeoDataFrame,
    tracing_cfg: ExtractConfig,
    class_config: ClassConfig | None = None,
) -> dict[str, gpd.GeoDataFrame]:
    """Per schema, the even and odd polygons with that schema's land/water classes attached, in one frame."""
    cc = class_config or read_class_resolver_from_extract(tracing_cfg)
    labeled: dict[str, gpd.GeoDataFrame] = {}
    for schema, (land_id, water_id) in region_classes(tracing_cfg, cc).items():
        labeled[schema] = merge_gdfs([
            label_vectors(even, cc.registry.get(schema, land_id)),
            label_vectors(odd, cc.registry.get(schema, water_id)),
        ])
    return labeled


def write_labeled_vectors(labeled: dict[str, gpd.GeoDataFrame], tracing_cfg: ExtractConfig) -> dict[str, Path]:
    """Write each schema's labeled polygons to its `labeled_vectors` output; {} without outputs."""
    if tracing_cfg.outputs is None:
        return {}
    return {schema: export_gdf(gdf, tracing_cfg.outputs.labeled_vectors(schema)) for schema, gdf in labeled.items()}


# -- the whole run ---------------------------------------------------------------

def start_outline_edit(image: Path, tracing_cfg: ExtractConfig, *, overwrite: bool = False) -> Path:
    """
    Trace the sketch afresh (ignoring any edit; with input_is_outline, take the
    input's lines instead), write that outline, and copy it to the
    edited-outline path (edits/outlines/) to fix by hand. Returns that
    path. Fails when an edit exists and not `overwrite` (checked before any
    tracing), or when the sketch is already black and white (no outline).
    """
    outputs = tracing_cfg.outputs
    if outputs is None or outputs.edited_outline is None:
        fail(logger, "The extract stage declares no edited_outline deliverable (stages/extract_sketch.yml).", KeyError)
    edited = outputs.edited_outline
    if edited.is_file() and not overwrite:
        fail(logger, f"You already have an edited outline: {edited}. Pass --overwrite to start over from a fresh tracing.",
             FileExistsError)
    tracing_cfg.use_edited_outline = False
    if outline(image, tracing_cfg) is None:
        fail(logger, f"{image.name} has no outline to edit (it is already a land mask).", ValueError)
    edited.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(outputs.outline, edited)
    logger.info(f"Copied {outputs.outline} -> {edited}")
    return edited


def written_masks(tracing_cfg: ExtractConfig, *, outline: bool = True) -> dict[str, Path]:
    """
    The mask files land_mask() wrote (a black-and-white sketch has no outline).
    `outline`: list the outline at all (False when the command didn't write it).
    """
    out = tracing_cfg.outputs
    if out is None:
        return {}
    files = {"outline": out.outline} if outline else {}
    files["land_mask"] = out.land_mask
    return {k: v for k, v in files.items() if v.is_file()}


def extract_outline(image: Path, tracing_cfg: ExtractConfig) -> dict[str, Path]:
    """The outline PNG only (see outline())."""
    lines = outline(image, tracing_cfg)
    out = tracing_cfg.outputs
    return {"outline": out.outline} if lines is not None and out is not None else {}


def extract_image(image: Path, tracing_cfg: ExtractConfig) -> dict[str, Path]:
    """The outline and land mask PNGs."""
    land_mask(image, tracing_cfg)
    return written_masks(tracing_cfg)


def vectors_from_mask(mask: np.ndarray, tracing_cfg: ExtractConfig, cc: ClassConfig | None = None) -> dict[str, Path]:
    """Write the even/odd polygons and the labeled polygons per schema; returns what was written."""
    even, odd = polygon_sets(mask, tracing_cfg)
    written = write_polygon_sets(even, odd, tracing_cfg)
    labeled = write_labeled_vectors(labeled_vectors(even, odd, tracing_cfg, cc), tracing_cfg)
    written.update({f"{schema}_vectors": path for schema, path in labeled.items()})
    return written


def rasters_from_mask(mask: np.ndarray, tracing_cfg: ExtractConfig, cc: ClassConfig | None = None) -> dict[str, Path]:
    """Write a class raster per schema; returns what was written."""
    logger.process_step("Building class rasters")
    rasters = write_class_rasters(class_rasters(mask, tracing_cfg, cc), tracing_cfg, cc)
    return {f"{schema}_raster": path for schema, path in rasters.items()}


def extract_vectors(image: Path, tracing_cfg: ExtractConfig) -> dict[str, Path]:
    """The land mask, the even/odd polygons and the labeled polygons (no outline written)."""
    mask = land_mask(image, tracing_cfg, write_outline=False)
    return written_masks(tracing_cfg, outline=False) | vectors_from_mask(mask, tracing_cfg)


def extract_rasters(image: Path, tracing_cfg: ExtractConfig) -> dict[str, Path]:
    """The land mask and a class raster per schema (no outline written)."""
    mask = land_mask(image, tracing_cfg, write_outline=False)
    return written_masks(tracing_cfg, outline=False) | rasters_from_mask(mask, tracing_cfg)


def extract_all(image: Path, tracing_cfg: ExtractConfig) -> dict[str, Path]:
    """
    Everything: the outline, land mask, class rasters, and the even/odd and
    labeled polygons. Returns every file written, keyed by what it is
    ("land_mask", "terrain_raster", "even_vectors", "terrain_vectors", ...).
    """
    cc = read_class_resolver_from_extract(tracing_cfg)
    mask = land_mask(image, tracing_cfg)
    written = written_masks(tracing_cfg) | rasters_from_mask(mask, tracing_cfg, cc)
    written.update(vectors_from_mask(mask, tracing_cfg, cc))
    return written
