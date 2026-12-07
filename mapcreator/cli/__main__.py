"""
CLI entry point for MapCreator feature extraction pipelines.

commands:
- extract-all: runs the full pipeline (image preprocessing, vector extraction, raster generation)
- extract-image: runs only the image preprocessing step, outputs preprocessed images
- extract-vector: runs only the vector extraction step, outputs GeoJSONs
- extract-raster: runs only the raster generation step, outputs class rasters
To rector:
- recolor: utility to reapply palette from YAML to an existing class raster
- paint: utility to burn polygons into an existing class raster as a specific class label/ID

Usage examples:
- Full pipeline with config file:
    mapc extract-all --config path/to/config.yml

"""
# mapcreator/cli/__main__.py
from pathlib import Path
from typing import Optional, Dict, Any

import typer, yaml
from datetime import datetime

# --- Typer app (root has no options) ---
app = typer.Typer(no_args_is_help=True)

# def _pick(cfg: Dict[str, Any], key: str, cli_val):
#     config_val = cfg.get(key)
#     if key=='verbose':
#         print(f"pick {key}: cli_val={cli_val}, cfg.get={config_val}")
#     return config_val if config_val is not None else cli_val

# import AFTER helpers so the module loads cleanly
from mapcreator.features.tracing import pipeline as tracing_pipeline
from mapcreator import log
from mapcreator.globals import directories, configs, export_gdfs
from mapcreator.globals.config_models import ExtractConfig, read_config_file
from mapcreator.features.tracing.reclass import burn_polygons_into_class_raster, apply_palette_from_yaml


# DEFAULT_CONFIG_FILE_PATH
DEFAULT_CONFIG_FILE_PATH = directories.CONFIG_DIR / configs.IMAGE_TRACING_EXTRACT_CONFIGS_FILENAME
# Log files: LOGS_DIR/<process>/<world>-<process>_<timestamp>.log
# One folder per kind of run (extract-all, paint, ...), one file per run.
WORLD_TAG = configs.WORLD_NAME.replace(" ", "_")

logger = log.getLogger(__name__)


def run_log_path(process_name: str, run_timestamp: str) -> tuple[Path, str]:
    """Folder and file name for one run's log, e.g.
    (LOGS_DIR/extract-all, "Ettrial-extract-all_20261207_074800")."""
    return directories.LOGS_DIR / process_name, f"{WORLD_TAG}-{process_name}_{run_timestamp}"


def yaml_verbose(config: Path | None) -> bool:
    """Read only the `verbose` key from an extract YAML, without logging.

    Lets a command settle its log level before configure_logging, so
    logging is configured once per run with the right level.
    """
    if config is None or not Path(config).is_file():
        return False
    with Path(config).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return bool(raw.get("verbose", False))


def configure_logging(process_name: str, verbose: bool = False, to_file: bool = True) -> None:
    """Configure logging for this run. Call exactly once, first thing in a command.

    Sends all mapcreator.* loggers (and this module under `python -m`) to the
    console and, by default, to this run's own log file (see run_log_path).
    verbose=True sets the level to DEBUG so setting_config records show.
    """
    log_dir, filename = run_log_path(process_name, f"{datetime.now():%Y%m%d_%H%M%S}")
    log.configure(
        "mapcreator",
        level=log.DEBUG if verbose else log.INFO,
        log_dir=log_dir if to_file else None,
        filename=filename,
        file_format="flat",
        # Under `python -m mapcreator.cli` this module's logger is "__main__".
        include=["__main__"],
    )


# --- SUBCOMMAND ---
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

@app.command("test")
def test():
    configure_logging("test", to_file=False)
    logger.success("Test command executed successfully!")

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


@app.command("recolor")
def recolor(
    raster: Path = typer.Argument(..., help="Path to class raster (world/terrain/climate)."),
    section: str = typer.Option("terrain", "--section", "-s", help="Section in YAML: base|terrain|climate"),
    config: Path = typer.Option(directories.CONFIG_DIR / "raster_classifications.yml", "--config", "-c", help="YAML file for class colors."),
):
    """Reapply palette from YAML to an existing class raster (in place).
    Example call:
        mapcreator recolor path/to/terrain_class_map.tif --section terrain --config path/to/raster_classifications.yml
    """
    configure_logging("recolor")
    # For recolor we still want a raw YAML dict, not ExtractConfig
    cfg: Dict[str, Any]
    if not config:
        cfg = {}
    else:
        try:
            logger.info(f"Loading config from {config}...")
            with config.open("r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
        except FileNotFoundError:
            logger.error(f"(config not found at {config}; using defaults where possible)")
            cfg = {}
    apply_palette_from_yaml(raster, cfg, section)

@app.command("paint")
def paint(
    raster: Path = typer.Argument(..., help="Path to terrain/climate class raster to edit."),
    polygons: Path = typer.Argument(..., help="Vector file with polygons to burn (GeoJSON/Shapefile)."),
    label: str = typer.Option(..., "--label", "-l", help="Class label or ID to assign (e.g., 'mountain' or 10)."),
    section: str = typer.Option("terrain", "--section", "-s", help="Section in YAML: base|terrain|climate"),
    config: Path = typer.Option(directories.CONFIG_DIR / "raster_classifications.yml", "--config", "-c", help="YAML file for class ids/colors."),
    output: Path = typer.Option(None, "--output", "-o", help="Optional output path; if omitted, writes <name>_edited.tif"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Edit raster in place."),
):
    """Burn polygons into an existing class raster as a specific class label/ID."""
    configure_logging("paint")
    # For paint we still want a raw YAML dict, not ExtractConfig
    try:
        logger.info(f"Loading config from {config}...")
        with config.open("r", encoding="utf-8") as f:
            cfg: Dict[str, Any] = yaml.safe_load(f) or {}
    except FileNotFoundError:
        logger.error(f"(config not found at {config}; using defaults where possible)")
        cfg = {}
    burn_polygons_into_class_raster(
        raster_path=raster,
        polygons_path=polygons,
        class_config=cfg,
        section=section,
        label_or_id=label,
        output=output,
        overwrite=overwrite,
    )


def main():
    app()

if __name__ == "__main__":
    main()