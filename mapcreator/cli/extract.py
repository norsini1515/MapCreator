"""Extraction commands for hand-drawn (sketch) input.

Each command runs the chain sketch -> outline -> land mask -> rasters/vectors
as far as it needs, and writes only its own products:

- extract-all: outline, land mask, class rasters and vectors
- extract-outline: the outline PNG
- extract-image: the outline and land mask PNGs (nothing geographic)
- extract-vector: the land mask, even/odd and labeled GeoJSON
- extract-raster: the land mask and class rasters (.tif)
- edit-outline: trace the sketch and copy that outline into edits/outlines/ to
  fix by hand; later runs use it in place of tracing (an edited outline is
  just another input)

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


TRACE_OPTION = typer.Option(
    False, "--trace",
    help="Trace the sketch even if you have an edited outline in edits/outlines/ (also: sketch.USE_EDITED_OUTLINE).",
)


OUTLINE_OPTION = typer.Option(
    False, "--outline",
    help="The input is an outline (line art): read its lines instead of tracing (also: sketch.INPUT_IS_OUTLINE).",
)


def prepare(
    p: PipelineConfig,
    *,
    save_steps: bool = False,
    land_point: Optional[str] = None,
    trace: bool = False,
    outline: bool = False,
) -> ExtractConfig:
    """The run's ExtractConfig, logged, with its output folder in place.

    save_steps : --save-steps; turns step images on for this run even when the
                 world's sketch.SAVE_STEPS is false (like -v and run.VERBOSE).
    trace      : --trace; ignore the edited outline for this run.
    outline    : --outline; the input is line art, read as an outline.
    """
    tracing_cfg = extract_config_from_pipeline(p)
    tracing_cfg.save_steps = tracing_cfg.save_steps or save_steps
    tracing_cfg.use_edited_outline = tracing_cfg.use_edited_outline and not trace
    tracing_cfg.input_is_outline = tracing_cfg.input_is_outline or outline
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
    dry_run: bool = typer.Option(False, "--dry-run", help="Resolve the run, log it, and exit."),
    world: Optional[str] = WORLD_OPTION,
    save_steps: bool = SAVE_STEPS_OPTION,
    land_point: Optional[str] = LAND_POINT_OPTION,
    trace: bool = TRACE_OPTION,
    outline: bool = OUTLINE_OPTION,
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """Everything: the outline, land mask, class rasters and vectors."""
    p = start_run(inputs, "extract-all", world=world, verbose=verbose)
    tracing_cfg = prepare(p, save_steps=save_steps, land_point=land_point, trace=trace, outline=outline)

    if dry_run:
        for k, v in p.describe().items():
            logger.info(f"{k}: {v}")
        raise typer.Exit()

    log_written(tracing_pipeline.extract_all(tracing_cfg.image, tracing_cfg))
    logger.success(f"Extraction completed successfully! Outputs in: {output_root(tracing_cfg)}")


@app.command("extract-outline")
def extract_outline(
    inputs: str = inputs_option(STAGE),
    world: Optional[str] = WORLD_OPTION,
    save_steps: bool = SAVE_STEPS_OPTION,
    trace: bool = TRACE_OPTION,
    outline: bool = OUTLINE_OPTION,
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """The outline only (PNG): the sketch traced, or your edited outline passed through."""
    p = start_run(inputs, "extract-outline", world=world, verbose=verbose)
    tracing_cfg = prepare(p, save_steps=save_steps, trace=trace, outline=outline)

    log_written(tracing_pipeline.extract_outline(tracing_cfg.image, tracing_cfg))
    logger.success("Outline extraction completed successfully!")


@app.command("extract-image")
def extract_image(
    inputs: str = inputs_option(STAGE),
    world: Optional[str] = WORLD_OPTION,
    save_steps: bool = SAVE_STEPS_OPTION,
    land_point: Optional[str] = LAND_POINT_OPTION,
    trace: bool = TRACE_OPTION,
    outline: bool = OUTLINE_OPTION,
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """The outline and land mask (PNGs); nothing geographic."""
    p = start_run(inputs, "extract-image", world=world, verbose=verbose)
    tracing_cfg = prepare(p, save_steps=save_steps, land_point=land_point, trace=trace, outline=outline)

    log_written(tracing_pipeline.extract_image(tracing_cfg.image, tracing_cfg))
    logger.success("Image extraction completed successfully!")


@app.command("extract-vector")
def extract_vector(
    inputs: str = inputs_option(STAGE),
    world: Optional[str] = WORLD_OPTION,
    save_steps: bool = SAVE_STEPS_OPTION,
    land_point: Optional[str] = LAND_POINT_OPTION,
    trace: bool = TRACE_OPTION,
    outline: bool = OUTLINE_OPTION,
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """The land mask, the even/odd polygons and the polygons labeled per schema (GeoJSON)."""
    p = start_run(inputs, "extract-vector", world=world, verbose=verbose)
    tracing_cfg = prepare(p, save_steps=save_steps, land_point=land_point, trace=trace, outline=outline)

    log_written(tracing_pipeline.extract_vectors(tracing_cfg.image, tracing_cfg))
    logger.success(f"Vector extraction completed successfully! Outputs in: {output_root(tracing_cfg)}")


@app.command("extract-raster")
def extract_raster(
    inputs: str = inputs_option(STAGE),
    world: Optional[str] = WORLD_OPTION,
    save_steps: bool = SAVE_STEPS_OPTION,
    land_point: Optional[str] = LAND_POINT_OPTION,
    trace: bool = TRACE_OPTION,
    outline: bool = OUTLINE_OPTION,
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """The land mask and a class raster per schema (.tif: base, terrain, climate)."""
    p = start_run(inputs, "extract-raster", world=world, verbose=verbose)
    tracing_cfg = prepare(p, save_steps=save_steps, land_point=land_point, trace=trace, outline=outline)

    log_written(tracing_pipeline.extract_rasters(tracing_cfg.image, tracing_cfg))
    logger.success(f"Raster extraction completed successfully! Outputs in: {output_root(tracing_cfg)}")


@app.command("edit-outline")
def edit_outline(
    inputs: str = inputs_option(STAGE),
    world: Optional[str] = WORLD_OPTION,
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an edited outline you already have."),
    save_steps: bool = SAVE_STEPS_OPTION,
    outline: bool = OUTLINE_OPTION,
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """Trace the sketch and copy its outline into edits/outlines/ to fix by hand (e.g. close a gap in GIMP)."""
    p = start_run(inputs, "edit-outline", world=world, verbose=verbose)
    tracing_cfg = prepare(p, save_steps=save_steps, outline=outline)
    path = tracing_pipeline.start_outline_edit(tracing_cfg.image, tracing_cfg, overwrite=overwrite)
    logger.success(f"Edit this outline, then run any extract command: {path}")
