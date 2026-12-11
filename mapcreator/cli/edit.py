"""Commands that change existing class rasters.

- recolor: reapply a schema's palette to a class raster
- paint: burn polygons into a class raster as a class label or ID

Both read config/stages/edit.yml for the world's settings, its layout and
the class registry. Labels and colors come from the registry unless --config points at a
YAML with `classes` (label -> id) and `colors` (id -> color) per schema.
"""

from pathlib import Path
from typing import Any, Dict, Optional

import typer
import yaml

from mapcreator import log
from mapcreator.cli.app import app, start_run, inputs_option, VERBOSE_OPTION, WORLD_OPTION
from mapcreator.config.models import build_class_registry
from mapcreator.edits.reclass import (
    apply_palette_from_yaml,
    burn_polygons_into_class_raster,
    palette_config_from_registry,
)
from mapcreator.environ import PipelineConfig

STAGE = "edit"

logger = log.getLogger(__name__)


def palette_config(p: PipelineConfig, config: Optional[Path]) -> Dict[str, Any]:
    """Class labels and colors: from --config if given, else from the run's class registry."""
    if config is None:
        return palette_config_from_registry(build_class_registry({"classes": p.cfg.raw("classes")}))
    logger.info(f"Loading class labels and colors from {config}")
    with config.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@app.command("recolor")
def recolor(
    raster: Path = typer.Argument(..., help="Path to a class raster (base/terrain/climate)."),
    section: str = typer.Option("terrain", "--section", "-s", help="Schema: base|terrain|climate|terrain_character"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML with classes/colors per schema (default: the class registry)."),
    inputs: str = inputs_option(STAGE),
    world: Optional[str] = WORLD_OPTION,
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """Reapply a schema's palette to an existing class raster (in place).

    Example:
        mapc recolor <WORLD_ROOT>/generated/rasters/terrain_class_map.tif --section terrain
    """
    p = start_run(inputs, "recolor", world=world, verbose=verbose)
    apply_palette_from_yaml(raster, palette_config(p, config), section)


@app.command("paint")
def paint(
    raster: Path = typer.Argument(..., help="Path to a class raster to edit."),
    polygons: Path = typer.Argument(..., help="Vector file with polygons to burn (GeoJSON/Shapefile)."),
    label: str = typer.Option(..., "--label", "-l", help="Class label or ID to assign (e.g. 'Mountain' or 10)."),
    section: str = typer.Option("terrain", "--section", "-s", help="Schema: base|terrain|climate|terrain_character"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML with classes/colors per schema (default: the class registry)."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output path; if omitted, writes <name>_edited.tif"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Edit the raster in place."),
    inputs: str = inputs_option(STAGE),
    world: Optional[str] = WORLD_OPTION,
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """Burn polygons into an existing class raster as a class label or ID."""
    p = start_run(inputs, "paint", world=world, verbose=verbose)
    burn_polygons_into_class_raster(
        raster_path=raster,
        polygons_path=polygons,
        class_config=palette_config(p, config),
        section=section,
        label_or_id=label,
        output=output,
        overwrite=overwrite,
    )
