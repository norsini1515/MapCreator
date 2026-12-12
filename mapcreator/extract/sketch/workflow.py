"""
mapcreator/extract/sketch/workflow.py

Sketch extraction: a hand-drawn outline image -> land mask -> polygons ->
class rasters.

1. extract_image    sketch -> 1px outline -> filled land mask (preprocess)
2. extract_vectors  land mask -> contour tree -> even/odd polygon sets
                    (even depth: land shells, odd: water; see vectorize/)
3. label_and_merge_by_section
                    per schema (base, terrain, climate), the run scheme turns
                    even/odd into classes; label and merge both sets
4. extract_rasters  rasterize each schema's polygons into a class raster

extract_all runs 1 to 4. Every output path comes from the stage's
deliverables (stages/extract_sketch.yml), carried as ExtractConfig.outputs;
with outputs=None nothing is written. Each run overwrites the last.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import geopandas as gpd
import numpy as np

from mapcreator import log
from mapcreator.config.models import ClassConfig, ClassDef, ExtractConfig, read_class_resolver_from_extract
from mapcreator.extract.sketch.image_utils import detect_dimensions
from mapcreator.geo.exporters import export_gdf
from mapcreator.geo.gdf_tools import merge_gdfs
from mapcreator.geo.rasters import build_class_raster
from mapcreator.geo.transform import affine_from_meta
from mapcreator.vectorize.polygonize import extract_polygons_from_binary, polygons_to_gdf
from .preprocess import process_image

logger = log.getLogger(__name__)


def extract_image(image: Path, tracing_cfg: ExtractConfig) -> np.ndarray:
    """Preprocess a hand-drawn sketch into a boolean land mask.

    Writes the outline and the filled land mask to `tracing_cfg.outputs`
    (outline, land_mask) when it is set, and the step images when
    `save_steps` is on. If `image_shape` is missing it is detected and stored
    on `tracing_cfg`.

    Returns the land mask: True is land, False is water.
    """
    logger.process_step(f"Extracting land mask image from {image.name}...")
    outputs = tracing_cfg.outputs
    if outputs is None:
        logger.debug("No outputs set; the masks are not written.")

    if tracing_cfg.image_shape is None:
        logger.info("Dimensions not found in config; detecting from image...")
        tracing_cfg.image_shape = detect_dimensions(image)

    land_mask, _ = process_image(
        src_path=image,
        out_path=outputs.outline if outputs else None,
        land_path=outputs.land_mask if outputs else None,
        steps_dir=tracing_cfg.steps_dir(),
        output_file=outputs is not None,
    )
    return land_mask


def extract_vectors(
    img: Union[np.ndarray, Path],
    tracing_cfg: ExtractConfig,
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Extract the even and odd polygon sets from a sketch or a land mask.

    img : a land mask (True/1 is land), or the sketch's path, in which case
          extract_image() builds the mask first (and writes its outputs).

    Returns (even_gdf, odd_gdf) in the world CRS. Each gets a ``parity``
    column ("even"/"odd", or "none" when add_parity is off). Both are written
    to ``tracing_cfg.outputs`` (even_vectors, odd_vectors) when it is set.

    Raises ValueError if either set comes out empty.
    """
    if isinstance(img, Path):
        logger.process_step(f"Extracting vectors from {img.name}...")
        bin_img = extract_image(img, tracing_cfg)
    else:
        logger.process_step("Extracting vectors from a land mask array...")
        bin_img = img

    logger.process_step("Extracting even and odd contours from the land mask...")
    even_polys, odd_polys = extract_polygons_from_binary(bin_img=bin_img, tracing_cfg=tracing_cfg)
    if not even_polys or not odd_polys:
        raise ValueError("No even (land) or odd (water) polygons extracted; check input image and preprocessing settings.")
    logger.debug(f"Polygons: even={len(even_polys)} odd={len(odd_polys)}")

    affine_val = affine_from_meta(tracing_cfg)
    even_gdf = polygons_to_gdf(even_polys, crs=tracing_cfg.crs, affine_val=affine_val)
    odd_gdf = polygons_to_gdf(odd_polys, crs=tracing_cfg.crs, affine_val=affine_val)
    even_gdf["parity"] = "even" if tracing_cfg.add_parity else "none"
    odd_gdf["parity"] = "odd" if tracing_cfg.add_parity else "none"
    logger.success("Constructed GeoDataFrames from polygons.")

    if tracing_cfg.outputs is not None:
        export_gdf(even_gdf, tracing_cfg.outputs.even_vectors)
        export_gdf(odd_gdf, tracing_cfg.outputs.odd_vectors)
    return even_gdf, odd_gdf


def label_vectors(
        gdf: gpd.GeoDataFrame,
        class_def: ClassDef,
    ) -> gpd.GeoDataFrame:
    """Attach class metadata columns to a vector layer.

    This is a lightweight helper that takes a GeoDataFrame and a dictionary of
    attribute definitions (for example, land/water class tags) and returns a
    copy with those attributes applied as columns.

    Parameters
    ----------
    gdf
        Input GeoDataFrame whose geometries should be labeled.
    class_def
        Definition of attributes to assign to every row in the
        output GeoDataFrame. Common keys include ``"class"`` and other
        semantic tags used downstream.

    Returns
    -------
    GeoDataFrame
        A copy of ``gdf`` with one column per key in ``class_def`` and the
        corresponding constant values applied to all features.
    """
    classified_gdf = gdf.copy()
    for key, value in class_def.__dict__.items():
        classified_gdf[key] = value
    logger.debug(f"Labeled {len(classified_gdf)} geometries: {class_def.__dict__}")
    return classified_gdf

def label_and_merge_by_section(
        tracing_cfg: ExtractConfig,
        class_config: ClassConfig|None = None,
        *,
        even_base_gdf: gpd.GeoDataFrame,
        odd_base_gdf: gpd.GeoDataFrame,
    ) -> dict[str, gpd.GeoDataFrame]:

    merged_vector_gdfs: dict[str, gpd.GeoDataFrame] = {}

    if class_config is None:
        class_config = read_class_resolver_from_extract(tracing_cfg) 
    
    for section_classification in class_config.get_run_scheme_sections():
        even_parity = "even" if tracing_cfg.add_parity else "none"
        odd_parity = "odd" if tracing_cfg.add_parity else "none"
        
        even_id, even_def = class_config.resolve(section=section_classification, parity=even_parity)
        odd_id, odd_def = class_config.resolve(section=section_classification, parity=odd_parity)
        
        logger.debug(
            f"[{section_classification}] even -> {even_id} ({even_def.name}), "
            f"odd -> {odd_id} ({odd_def.name})"
        )

        even_gdf = label_vectors(even_base_gdf.copy(), even_def)
        odd_gdf = label_vectors(odd_base_gdf.copy(), odd_def)

        merged_vector_gdfs[section_classification] = merge_gdfs([even_gdf, odd_gdf])
    
    return merged_vector_gdfs

# --- Vector portion of the pipeline is done ---#

# --- Raster portion of the pipeline --- #


def write_labeled_vectors(merged: dict[str, gpd.GeoDataFrame], tracing_cfg: ExtractConfig) -> dict[str, Path]:
    """Write each schema's labeled polygons to its labeled_vectors path; {} when outputs is None."""
    if tracing_cfg.outputs is None:
        return {}
    return {schema: export_gdf(gdf, tracing_cfg.outputs.labeled_vectors(schema)) for schema, gdf in merged.items()}


def extract_rasters(
    *,
    source: Union[gpd.GeoDataFrame, Path, dict[str, gpd.GeoDataFrame]],
    tracing_cfg: ExtractConfig,
    class_config: ClassConfig | None = None,
) -> dict[str, Path]:
    """Build one class raster per schema (base, terrain, climate, ...).

    source : the sketch's path (vectors are extracted and labeled first, and
             written along the way), labeled per-schema frames, or one frame
             (rasterized as "base").

    Rasters go to ``tracing_cfg.outputs.class_raster(schema)``. Returns
    {schema: path written}; {} when outputs is None (rasters are still built
    and their value counts logged).
    """
    if class_config is None:
        class_config = read_class_resolver_from_extract(tracing_cfg)

    if isinstance(source, Path):
        logger.process_step(f"Starting raster extraction from image {source.name}...")
        even_base_gdf, odd_base_gdf = extract_vectors(img=source, tracing_cfg=tracing_cfg)
        merged_vector_gdfs = label_and_merge_by_section(
            tracing_cfg=tracing_cfg,
            class_config=class_config,
            even_base_gdf=even_base_gdf,
            odd_base_gdf=odd_base_gdf,
        )
    elif isinstance(source, dict):
        logger.debug(f"Rasterizing {len(source)} given per-section GeoDataFrames: {sorted(source)}")
        merged_vector_gdfs = {k: v.copy() for k, v in source.items()}
    elif isinstance(source, gpd.GeoDataFrame):
        merged_vector_gdfs = {"base": source.copy()}
    else:
        raise ValueError("source must be Path, GeoDataFrame, or dict[str, GeoDataFrame].")

    if tracing_cfg.image_shape is None:
        raise ValueError("tracing_cfg.image_shape is required to build rasters")
    width, height = tracing_cfg.image_shape

    raster_paths: dict[str, Path] = {}
    logger.process_step("Building class rasters...")
    for section_name, merged_gdf in merged_vector_gdfs.items():
        try:
            id_to_def = class_config.registry.defines[section_name]
        except KeyError:
            raise ValueError(f"Section '{section_name}' not found in class registry. "
                             f"Available: {class_config.get_registry_sections()}")
        class_mapping = {ddef.name: cid for cid, ddef in id_to_def.items()}
        color_mapping = {cid: ddef.color for cid, ddef in id_to_def.items()}
        logger.debug(f"[{section_name}] class_mapping={class_mapping}")
        logger.debug(f"[{section_name}] color_mapping={color_mapping}")

        out_path = tracing_cfg.outputs.class_raster(section_name) if tracing_cfg.outputs else None
        written = build_class_raster(
            merged_gdf,
            out_path,
            width=width,
            height=height,
            extent={
                "xmin": tracing_cfg.xmin,
                "ymin": tracing_cfg.ymin,
                "xmax": tracing_cfg.xmax,
                "ymax": tracing_cfg.ymax,
            },
            crs=tracing_cfg.crs,
            class_mapping=class_mapping,
            color_mapping=color_mapping,
            section=section_name,
            class_col="name",
        )
        if written is not None:
            raster_paths[section_name] = written
    return raster_paths


def extract_all(image: Path, tracing_cfg: ExtractConfig) -> dict[str, Path]:
    """Run the whole flow on a sketch and write every output.

    Writes the masks, the even/odd vectors, the labeled vectors per schema
    and the class rasters per schema to ``tracing_cfg.outputs`` (nothing when
    it is None). Returns every file written, keyed by what it is
    ("outline", "even_vectors", "terrain_vectors", "terrain_raster", ...).
    """
    logger.process_step(f"Starting full extraction pipeline for {image.name}...")
    even_base_gdf, odd_base_gdf = extract_vectors(img=image, tracing_cfg=tracing_cfg)

    class_config = read_class_resolver_from_extract(tracing_cfg)
    logger.debug(f"Run scheme sections: {class_config.get_run_scheme_sections()}")
    logger.process_step("Labeling and merging vectors per section...")
    merged_vector_gdfs = label_and_merge_by_section(
        tracing_cfg=tracing_cfg,
        class_config=class_config,
        even_base_gdf=even_base_gdf,
        odd_base_gdf=odd_base_gdf,
    )
    labeled = write_labeled_vectors(merged_vector_gdfs, tracing_cfg)

    logger.process_step("Rasterizing per section...")
    rasters = extract_rasters(source=merged_vector_gdfs, tracing_cfg=tracing_cfg, class_config=class_config)

    written: dict[str, Path] = {}
    out = tracing_cfg.outputs
    if out is not None:
        written.update({"outline": out.outline, "land_mask": out.land_mask,
                        "even_vectors": out.even_vectors, "odd_vectors": out.odd_vectors})
        written = {k: v for k, v in written.items() if v.is_file()}
    written.update({f"{schema}_vectors": path for schema, path in labeled.items()})
    written.update({f"{schema}_raster": path for schema, path in rasters.items()})
    return written
