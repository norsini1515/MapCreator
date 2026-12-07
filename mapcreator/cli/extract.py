"""Extraction commands for hand-drawn (sketch) input.

- extract-all: image preprocessing, vector extraction and raster generation
- extract-image: image preprocessing only; writes the outline and land mask PNGs
- extract-vector: vector extraction only; writes GeoJSONs
- extract-raster: raster generation only; writes class rasters

Example:
    mapc extract-all --config worlds/ettrial/config/extract_sketch.yml
"""

from pathlib import Path
from typing import Optional

import typer

from mapcreator import log
from mapcreator.cli.app import app, configure_logging, yaml_verbose
from mapcreator.config.models import ExtractConfig, read_config_file
from mapcreator.extract.sketch import workflow as tracing_pipeline
from mapcreator.geo.exporters import export_gdfs
from mapcreator.project import paths as directories, constants as configs

DEFAULT_CONFIG_FILE_PATH = directories.WORLD_CONFIG_DIR / configs.IMAGE_TRACING_EXTRACT_CONFIGS_FILENAME

logger = log.getLogger(__name__)


@app.command("extract-all")
def extract_all(
    # I/O
    config: Optional[Path] = typer.Option(
        DEFAULT_CONFIG_FILE_PATH, "--config", "-c",
        help="YAML file with parameters. Flags override YAML.",
        rich_help_panel="I/O"
    ),
    image: Optional[Path] = typer.Option(
        None, "--image", "-i",
        help="Input raster (jpg/png). If omitted, read from YAML.",
        rich_help_panel="I/O"
    ),
    class_run_scheme_configurations_path: Optional[Path] = typer.Option(
        None, "--class-run-scheme-configurations-path", "-r",
        help="Path to class run scheme configurations YAML. If omitted, read from YAML.",
        rich_help_panel="I/O"
    ),
    class_registry_path: Optional[Path] = typer.Option(
        None, "--class-registry-path", "-s",
        help="Path to class registry YAML. If omitted, read from YAML.",
        rich_help_panel="I/O"
    ),
    out_dir: Optional[Path] = typer.Option(
        None, "--out-dir", "-o",
        help="Output directory. If omitted, read from YAML.",
        rich_help_panel="I/O"
    ),
    # World grid / extent
    xmin: Optional[float] = typer.Option(None, "--xmin", help="Extent min X", rich_help_panel="World grid"),
    ymin: Optional[float] = typer.Option(None, "--ymin", help="Extent min Y", rich_help_panel="World grid"),
    xmax: Optional[float] = typer.Option(None, "--xmax", help="Extent max X", rich_help_panel="World grid"),
    ymax: Optional[float] = typer.Option(None, "--ymax", help="Extent max Y", rich_help_panel="World grid"),
    crs:  Optional[str]  = typer.Option(None, "--crs",  help="Output CRS (e.g., 'EPSG:3857')", rich_help_panel="World grid"),
    # Geometry filters
    min_area:   Optional[float] = typer.Option(None, "--min-area",   help="Min polygon area (pre-affine)", rich_help_panel="Geometry filters"),
    min_points: Optional[int]   = typer.Option(None, "--min-points", help="Min ring vertices", rich_help_panel="Geometry filters"),
    # Utility
    dry_run: bool = typer.Option(False, "--dry-run", help="Print resolved config and exit", rich_help_panel="Utility"),
    verbose: bool = typer.Option(False, "--verbose", help="Enable verbose logging", rich_help_panel="Utility"),
):
    '''
    Extract all features from a raster image.
    The main processing steps include:
    1. Loading the image
    2. Applying preprocessing
    3. Extracting features
    4. Saving the results

    Optionals:

    '''
    # Set up the logging configuration
    configure_logging("extract-all", verbose=verbose or yaml_verbose(config))

    # Load YAML into a typed ExtractConfig, then merge with CLI flags
    tracing_cfg = read_config_file(config, kind="extract")  # type: ignore[arg-type]

    if tracing_cfg.verbose:
        logger.info("Resolved configuration:")
        for k, v in tracing_cfg.__dict__.items():
            logger.setting_config(f"  {k}: {v}")

    # Resolve image and out dir from meta (already merged)
    img = Path(tracing_cfg.image) if tracing_cfg.image else None
    out = Path(tracing_cfg.out_dir) if tracing_cfg.out_dir else None

    if dry_run:
        logger.info("Resolved configuration:")
        for k, v in tracing_cfg.__dict__.items(): logger.setting_config(f"  {k}: {v}")
        raise typer.Exit()

    if not img or not out:
        logger.error("image and out_dir are required (via YAML or flags).")
        raise typer.Exit(code=2)

    out.mkdir(parents=True, exist_ok=True)

    # Run full image -> vector -> raster pipeline
    results = tracing_pipeline.extract_all(image=img, tracing_cfg=tracing_cfg, out_dir=out)
    for k, v in results.items():
        logger.info(f"{k}: {v}")
    logger.success(f"Extraction completed successfully!, Outputs in: {out}")


@app.command("extract-image")
def extract_image(
    # I/O
    config: Optional[Path] = typer.Option(
        DEFAULT_CONFIG_FILE_PATH, "--config", "-c",
        help="YAML file with parameters. Flags override YAML.",
        rich_help_panel="I/O"
    ),
):
    """Preprocess a hand-drawn map into outline + filled land mask.

    This is a subset of ``extract-all`` focused on image preprocessing only.
    It writes a centerline outline PNG and a filled land-mask PNG.
    """

    configure_logging("extract-image", verbose=yaml_verbose(config))

    # Load configuration from YAML into ExtractConfig, then normalize
    tracing_cfg = read_config_file(config, kind="extract")  # type: ignore[arg-type]
   

    img = Path(tracing_cfg.image) if tracing_cfg.image else None
    out = Path(tracing_cfg.out_dir) if tracing_cfg.out_dir else None

    if not img or not out:
        logger.error("image and out_dir are required (via YAML for extract-image).")
        raise typer.Exit(code=2)

    out.mkdir(parents=True, exist_ok=True)

    # Preprocess image and write diagnostic PNGs; return value is the land mask
    land_mask = tracing_pipeline.extract_image(image=img, tracing_cfg=tracing_cfg, out_dir=out)
    logger.info(f"Extracted land mask with shape {land_mask.shape} into {out}")

    logger.success("Image extraction completed successfully!")


@app.command("extract-vector")
def extract_vector(
    # I/O
    config: Optional[Path] = typer.Option(DEFAULT_CONFIG_FILE_PATH, "--config", "-c",
        help="YAML file with parameters. Flags override YAML.",
        rich_help_panel="I/O",
    ),
    build_labels: bool = typer.Option(False, "--build-labels", 
        help="Build vector labels from class registry.", 
        rich_help_panel="Utility"
    ),
):
    """Extract only vector products (land, waterbody, merged polygons)."""

    configure_logging("extract-vector", verbose=yaml_verbose(config))

    tracing_cfg = read_config_file(config, kind="extract")  # type: ignore[arg-type]
   
    logger.info("Resolved configuration (extract-vector):")
    for k, v in tracing_cfg.__dict__.items():
        logger.setting_config(f"  {k}: {v}")

    if not tracing_cfg.image or not tracing_cfg.out_dir:
        logger.error("image and out_dir are required (via YAML or flags).")
        raise typer.Exit(code=2)

    tracing_cfg.out_dir.mkdir(parents=True, exist_ok=True)

    # Run vector extraction; files are written when verbose/out_dir are set
    even_gdf, odd_gdf = tracing_pipeline.extract_vectors(img=tracing_cfg.image, 
                                                         tracing_cfg=tracing_cfg, 
                                                         out_dir=tracing_cfg.out_dir)

    results = {
        "even_geojson": tracing_cfg.out_dir / "even.geojson",
        "odd_geojson": tracing_cfg.out_dir / "odd.geojson",
    }
    
    if build_labels:
        if tracing_cfg.verbose:
            logger.process_step("Building vector labels from class registry...")
        
        merged_vector_gdfs = tracing_pipeline.label_and_merge_by_section(
                                tracing_cfg=tracing_cfg,
                                even_base_gdf=even_gdf, 
                                odd_base_gdf=odd_gdf
                            )
        export_gdfs(merged_vector_gdfs, tracing_cfg.out_dir / "labeled_vectors", verbose=tracing_cfg.verbose)
        
        results.update({
            f"{section}_geojson": tracing_cfg.out_dir / "labeled_vectors" / f"{section}.geojson"
            for section in merged_vector_gdfs.keys()
        })

    if tracing_cfg.verbose:
        for k, v in results.items():
            logger.info(f"{k}: {v}")

    logger.success(f"Vector extraction completed successfully!, Outputs in: {tracing_cfg.out_dir}")


@app.command("extract-raster")
def extract_raster(
    # I/O
    config: Optional[Path] = typer.Option(
        DEFAULT_CONFIG_FILE_PATH, "--config", "-c",
        help="YAML file with parameters. Flags override YAML.",
        rich_help_panel="I/O",
    ),
):
    """Extract only class rasters (world/terrain/climate) from the image."""

    configure_logging("extract-raster", verbose=yaml_verbose(config))

    tracing_cfg = read_config_file(config, kind="extract")  # type: ignore[arg-type]
    
    if tracing_cfg.verbose:
        logger.setting_config("Resolved configuration (extract-raster):")
        for k, v in tracing_cfg.__dict__.items():
            logger.setting_config(f"  {k}: {v}")

    if not tracing_cfg.image or not tracing_cfg.out_dir:
        logger.error("image and out_dir are required (via YAML or flags).")
        raise typer.Exit(code=2)

    tracing_cfg.out_dir.mkdir(parents=True, exist_ok=True)

    # Build class rasters from image path using the tracing pipeline
    results = tracing_pipeline.extract_rasters(source=tracing_cfg.image, 
                                               tracing_cfg=tracing_cfg, 
                                               out_dir=tracing_cfg.out_dir)
    for k, v in results.items():
        logger.info(f"{k}: {v}")

    logger.success(f"Raster extraction completed successfully!, Outputs in: {tracing_cfg.out_dir}")
