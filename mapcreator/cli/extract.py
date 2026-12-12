"""Extraction commands for hand-drawn (sketch) input.

- extract-all: image preprocessing, vector extraction and raster generation
- extract-image: image preprocessing only; writes the outline and land mask PNGs
- extract-vector: vector extraction only; writes GeoJSONs
- extract-raster: raster generation only; writes class rasters

All four read config/stages/extract_sketch.yml: the source image is its
`sketch_image` fetchable (newest match in <WORLD_ROOT>/sources), outputs go
to <WORLD_ROOT>/generated/, and every setting comes from the merged config.

Example:
    mapc extract-all
"""

import os
from pathlib import Path
from typing import Optional

import typer

from mapcreator import log
from mapcreator.cli.app import app, start_run, inputs_option, VERBOSE_OPTION, WORLD_OPTION
from mapcreator.config.models import ExtractConfig, extract_config_from_pipeline, parse_point
from mapcreator.environ import PipelineConfig
from mapcreator.extract.sketch import workflow as tracing_pipeline

STAGE = "extract_sketch"

logger = log.getLogger(__name__)


def log_extract_config(tracing_cfg: ExtractConfig) -> None:
    """Record the resolved extraction settings (DEBUG, as setting_config)."""
    for k, v in tracing_cfg.__dict__.items():
        if k != "class_config":
            logger.setting_config(f"  {k}: {v}")


LAND_POINT_OPTION = typer.Option(
    None, "--land-point",
    help="X,Y of a pixel inside your land; if it comes out as water, report where the coastline has a gap (also: sketch.LAND_POINT).",
)

SAVE_STEPS_OPTION = typer.Option(
    False, "--save-steps",
    help="Write each preprocessing step's image to generated/extract-sketch/steps/ (also: sketch.SAVE_STEPS in tuning.yml).",
)


def prepare(p: PipelineConfig, *, save_steps: bool = False, land_point: Optional[str] = None) -> ExtractConfig:
    """The run's ExtractConfig, logged, with its output folder in place.

    save_steps : --save-steps; turns step images on for this run even when the
                 world's sketch.SAVE_STEPS is false (like -v and run.VERBOSE).
    """
    tracing_cfg = extract_config_from_pipeline(p)
    tracing_cfg.save_steps = tracing_cfg.save_steps or save_steps
    if land_point:
        tracing_cfg.land_point = parse_point(land_point)
    log_extract_config(tracing_cfg)
    return tracing_cfg


def output_root(tracing_cfg: ExtractConfig) -> Path:
    """The stage's output folder (the common parent of its outputs), for messages."""
    out = tracing_cfg.outputs
    return Path(os.path.commonpath([out.outline, out.even_vectors, out.class_raster_dir]))


def log_written(files: dict[str, Path]) -> None:
    """One line per file a command wrote."""
    for name, path in files.items():
        logger.info(f"{name}: {path}")


@app.command("extract-all")
def extract_all(
    inputs: str = inputs_option(STAGE),
    vectors: bool = typer.Option(False, "--vectors", help="Also write the even/odd and labeled polygons (GeoJSON)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Resolve the run, log it, and exit."),
    world: Optional[str] = WORLD_OPTION,
    save_steps: bool = SAVE_STEPS_OPTION,
    land_point: Optional[str] = LAND_POINT_OPTION,
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """The land mask and a class raster per schema; with --vectors, the polygons too."""
    p = start_run(inputs, "extract-all", world=world, verbose=verbose)
    tracing_cfg = prepare(p, save_steps=save_steps, land_point=land_point)

    if dry_run:
        for k, v in p.describe().items():
            logger.info(f"{k}: {v}")
        raise typer.Exit()

    log_written(tracing_pipeline.extract_all(tracing_cfg.image, tracing_cfg, vectors=vectors))
    logger.success(f"Extraction completed successfully! Outputs in: {output_root(tracing_cfg)}")


@app.command("extract-image")
def extract_image(
    inputs: str = inputs_option(STAGE),
    world: Optional[str] = WORLD_OPTION,
    save_steps: bool = SAVE_STEPS_OPTION,
    land_point: Optional[str] = LAND_POINT_OPTION,
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """Preprocess the sketch into its outline and land mask (PNGs)."""
    p = start_run(inputs, "extract-image", world=world, verbose=verbose)
    tracing_cfg = prepare(p, save_steps=save_steps, land_point=land_point)

    tracing_pipeline.land_mask(tracing_cfg.image, tracing_cfg)
    log_written(tracing_pipeline.written_masks(tracing_cfg))
    logger.success("Image extraction completed successfully!")


@app.command("extract-vector")
def extract_vector(
    inputs: str = inputs_option(STAGE),
    build_labels: bool = typer.Option(False, "--build-labels", help="Also write the polygons labeled per schema."),
    world: Optional[str] = WORLD_OPTION,
    save_steps: bool = SAVE_STEPS_OPTION,
    land_point: Optional[str] = LAND_POINT_OPTION,
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """The land mask and its even/odd polygons; with --build-labels, labeled per schema too."""
    p = start_run(inputs, "extract-vector", world=world, verbose=verbose)
    tracing_cfg = prepare(p, save_steps=save_steps, land_point=land_point)

    mask = tracing_pipeline.land_mask(tracing_cfg.image, tracing_cfg)
    written = tracing_pipeline.written_masks(tracing_cfg)
    even, odd = tracing_pipeline.polygon_sets(mask, tracing_cfg)
    written.update(tracing_pipeline.write_polygon_sets(even, odd, tracing_cfg))
    if build_labels:
        labeled = tracing_pipeline.labeled_vectors(even, odd, tracing_cfg)
        written.update({f"{schema}_vectors": path
                        for schema, path in tracing_pipeline.write_labeled_vectors(labeled, tracing_cfg).items()})

    log_written(written)
    logger.success(f"Vector extraction completed successfully! Outputs in: {output_root(tracing_cfg)}")


@app.command("extract-raster")
def extract_raster(
    inputs: str = inputs_option(STAGE),
    world: Optional[str] = WORLD_OPTION,
    save_steps: bool = SAVE_STEPS_OPTION,
    land_point: Optional[str] = LAND_POINT_OPTION,
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """The land mask and a class raster per schema (base, terrain, climate)."""
    p = start_run(inputs, "extract-raster", world=world, verbose=verbose)
    tracing_cfg = prepare(p, save_steps=save_steps, land_point=land_point)

    mask = tracing_pipeline.land_mask(tracing_cfg.image, tracing_cfg)
    written = tracing_pipeline.written_masks(tracing_cfg)
    rasters = tracing_pipeline.write_class_rasters(tracing_pipeline.class_rasters(mask, tracing_cfg), tracing_cfg)
    written.update({f"{schema}_raster": path for schema, path in rasters.items()})

    log_written(written)
    logger.success(f"Raster extraction completed successfully! Outputs in: {output_root(tracing_cfg)}")
