"""Extraction commands for hand-drawn (sketch) input.

- extract-all: image preprocessing, vector extraction and raster generation
- extract-image: image preprocessing only; writes the outline and land mask PNGs
- extract-vector: vector extraction only; writes GeoJSONs
- extract-raster: raster generation only; writes class rasters

All four read config/stages/extract_sketch.yml: the source image is its
`sketch_image` fetchable (newest match under MAPCREATOR_DATA_ROOT), outputs go
to worlds/<world>/generated/, and every setting comes from the merged config.

Example:
    mapc extract-all --world ettrial
"""

from typing import Optional

import typer

from mapcreator import log
from mapcreator.cli.app import app, start_run, inputs_option, WORLD_OPTION, VERBOSE_OPTION
from mapcreator.config.models import ExtractConfig, extract_config_from_pipeline
from mapcreator.environ import PipelineConfig
from mapcreator.extract.sketch import workflow as tracing_pipeline
from mapcreator.geo.exporters import export_gdfs

STAGE = "extract_sketch"

logger = log.getLogger(__name__)


def log_extract_config(tracing_cfg: ExtractConfig) -> None:
    """Record the resolved extraction settings (DEBUG, as setting_config)."""
    for k, v in tracing_cfg.__dict__.items():
        if k != "class_config":
            logger.setting_config(f"  {k}: {v}")


def prepare(p: PipelineConfig) -> ExtractConfig:
    """The run's ExtractConfig, logged, with its output folder in place."""
    tracing_cfg = extract_config_from_pipeline(p)
    log_extract_config(tracing_cfg)
    tracing_cfg.out_dir.mkdir(parents=True, exist_ok=True)
    return tracing_cfg


@app.command("extract-all")
def extract_all(
    world: Optional[str] = WORLD_OPTION,
    inputs: str = inputs_option(STAGE),
    dry_run: bool = typer.Option(False, "--dry-run", help="Resolve the run, log it, and exit."),
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """Extract everything from the sketch: land mask, vectors and class rasters."""
    p = start_run(inputs, "extract-all", world=world, verbose=verbose)
    tracing_cfg = prepare(p)

    if dry_run:
        for k, v in p.describe().items():
            logger.info(f"{k}: {v}")
        raise typer.Exit()

    results = tracing_pipeline.extract_all(image=tracing_cfg.image, tracing_cfg=tracing_cfg, out_dir=tracing_cfg.out_dir)
    for k, v in results.items():
        logger.info(f"{k}: {v}")
    logger.success(f"Extraction completed successfully! Outputs in: {tracing_cfg.out_dir}")


@app.command("extract-image")
def extract_image(
    world: Optional[str] = WORLD_OPTION,
    inputs: str = inputs_option(STAGE),
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """Preprocess the sketch into an outline and a filled land mask (PNGs)."""
    p = start_run(inputs, "extract-image", world=world, verbose=verbose)
    tracing_cfg = prepare(p)

    land_mask = tracing_pipeline.extract_image(image=tracing_cfg.image, tracing_cfg=tracing_cfg, out_dir=tracing_cfg.out_dir)
    logger.info(f"Extracted land mask with shape {land_mask.shape} into {tracing_cfg.out_dir}")
    logger.success("Image extraction completed successfully!")


@app.command("extract-vector")
def extract_vector(
    world: Optional[str] = WORLD_OPTION,
    inputs: str = inputs_option(STAGE),
    build_labels: bool = typer.Option(False, "--build-labels", help="Also build labeled vectors from the class registry."),
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """Extract only vector products (land, waterbody, merged polygons)."""
    p = start_run(inputs, "extract-vector", world=world, verbose=verbose)
    tracing_cfg = prepare(p)
    out_dir = tracing_cfg.out_dir

    even_gdf, odd_gdf = tracing_pipeline.extract_vectors(img=tracing_cfg.image, tracing_cfg=tracing_cfg, out_dir=out_dir)
    results = {
        "even_geojson": out_dir / "even.geojson",
        "odd_geojson": out_dir / "odd.geojson",
    }

    if build_labels:
        logger.process_step("Building vector labels from class registry...")
        merged_vector_gdfs = tracing_pipeline.label_and_merge_by_section(
            tracing_cfg=tracing_cfg,
            even_base_gdf=even_gdf,
            odd_base_gdf=odd_gdf,
        )
        export_gdfs(merged_vector_gdfs, out_dir / "labeled_vectors", verbose=tracing_cfg.verbose)
        results.update({
            f"{section}_geojson": out_dir / "labeled_vectors" / f"{section}.geojson"
            for section in merged_vector_gdfs.keys()
        })

    for k, v in results.items():
        logger.info(f"{k}: {v}")
    logger.success(f"Vector extraction completed successfully! Outputs in: {out_dir}")


@app.command("extract-raster")
def extract_raster(
    world: Optional[str] = WORLD_OPTION,
    inputs: str = inputs_option(STAGE),
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """Extract only class rasters (base/terrain/climate) from the sketch."""
    p = start_run(inputs, "extract-raster", world=world, verbose=verbose)
    tracing_cfg = prepare(p)

    results = tracing_pipeline.extract_rasters(source=tracing_cfg.image, tracing_cfg=tracing_cfg, out_dir=tracing_cfg.out_dir)
    for k, v in results.items():
        logger.info(f"{k}: {v}")
    logger.success(f"Raster extraction completed successfully! Outputs in: {tracing_cfg.out_dir}")
