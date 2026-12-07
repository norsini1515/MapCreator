"""Commands that change existing class rasters.

- recolor: reapply a palette from YAML to a class raster
- paint: burn polygons into a class raster as a class label or ID
"""

from pathlib import Path
from typing import Any, Dict

import typer
import yaml

from mapcreator import log
from mapcreator.cli.app import app, configure_logging
from mapcreator.edits.reclass import burn_polygons_into_class_raster, apply_palette_from_yaml
from mapcreator.project import paths as directories

logger = log.getLogger(__name__)


@app.command("recolor")
def recolor(
    raster: Path = typer.Argument(..., help="Path to class raster (world/terrain/climate)."),
    section: str = typer.Option("terrain", "--section", "-s", help="Section in YAML: base|terrain|climate"),
    config: Path = typer.Option(directories.RESOURCES_DIR / "raster_classifications.yml", "--config", "-c", help="YAML file for class colors."),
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
    config: Path = typer.Option(directories.RESOURCES_DIR / "raster_classifications.yml", "--config", "-c", help="YAML file for class ids/colors."),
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
