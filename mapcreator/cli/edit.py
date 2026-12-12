"""Commands that change existing class rasters.

- recolor: rewrite a class raster's palette from the class registry
- paint: paint polygons into a class raster as one class

Both read config/stages/edit.yml for the world's layout, a run log and the
class registry. Classes and colors come only from the registry; to change
them, edit the world's definitions/class_registry.yml.
"""

from pathlib import Path
from typing import Optional

import typer

from mapcreator import log
from mapcreator.cli.app import app, start_run, inputs_option, VERBOSE_OPTION, WORLD_OPTION
from mapcreator.config.models import ClassRegistry, build_class_registry
from mapcreator.edits import reclass
from mapcreator.environ import PipelineConfig

STAGE = "edit"

logger = log.getLogger(__name__)

SCHEMA_OPTION = typer.Option("terrain", "--schema", "-s", help="Schema in the class registry: base, terrain, climate, ...")


def registry_of(p: PipelineConfig) -> ClassRegistry:
    """The world's class registry, from the run's config."""
    return build_class_registry({"classes": p.cfg.raw("classes")})


@app.command("recolor")
def recolor(
    raster: Path = typer.Argument(..., help="A class raster (base/terrain/climate)."),
    schema: str = SCHEMA_OPTION,
    inputs: str = inputs_option(STAGE),
    world: Optional[str] = WORLD_OPTION,
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """Rewrite a class raster's palette from the registry's colors (in place).

    Example:
        mapc recolor <world>/generated/extract-sketch/rasters/terrain_class.tif --schema terrain
    """
    p = start_run(inputs, "recolor", world=world, verbose=verbose)
    reclass.recolor(raster, registry_of(p), schema)


@app.command("paint")
def paint(
    raster: Path = typer.Argument(..., help="A class raster to paint into."),
    polygons: Path = typer.Argument(..., help="Polygons to paint (GeoJSON or shapefile)."),
    class_: str = typer.Option(..., "--class", "-c", help="Class name or id in the schema (e.g. Mountain or 10)."),
    schema: str = SCHEMA_OPTION,
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Where to write; default <name>_edited.tif beside the raster."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Paint into the raster itself."),
    inputs: str = inputs_option(STAGE),
    world: Optional[str] = WORLD_OPTION,
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """Paint polygons into a class raster as one class from the registry."""
    p = start_run(inputs, "paint", world=world, verbose=verbose)
    reclass.paint(raster, polygons, registry_of(p), schema, class_, output=output, overwrite=overwrite)
