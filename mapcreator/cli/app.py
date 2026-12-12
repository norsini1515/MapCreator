"""The Typer app and the run setup every command shares.

Command modules (world, extract, edit) register themselves on `app` when imported;
mapcreator/cli/__main__.py imports them all.

Every command that does work starts with start_run(...), exactly once: it
builds the run's PipelineConfig (config, layout, files) and
configures logging. See mapcreator/environ/environ_readme.md.

The run's world is --world, then MAPC_WORLD, then CURRENT in
config/worlds.yml (see mapcreator/world/world_readme.md).
"""

from pathlib import Path
from typing import Optional

import typer

from mapcreator import log
from mapcreator.environ import PipelineConfig, build_run_values, init_pipeline_config, stage_path
from mapcreator.world import resolve_world
from mapcreator.world.settings import MISSING_HINT, check_world_settings, sync_world_settings

app = typer.Typer(no_args_is_help=True)

logger = log.getLogger(__name__)

# Shared options, so every command spells them the same way.
VERBOSE_OPTION = typer.Option(False, "--verbose", "-v", help="DEBUG logging (also: run.VERBOSE in config).")
WORLD_OPTION = typer.Option(
    None, "--world", "-w",
    help="World to run on (any case). Default: MAPC_WORLD, then CURRENT in config/worlds.yml.",
)


def inputs_option(default_stage: str) -> typer.models.OptionInfo:
    """The --inputs option: a stage name in config/stages/ or a path to an inputs YAML."""
    return typer.Option(
        default_stage, "--inputs", "-i",
        help="Stage inputs: a name in mapcreator/config/stages/ or a path to a YAML file.",
    )


def start_run(
    stage: str | Path,
    process: str,
    *,
    world: Optional[str] = None,
    verbose: bool = False,
    resolve_fetchables: bool = True,
) -> PipelineConfig:
    """Build the run's PipelineConfig; logging is configured inside, once.

    world : --world; None falls back to MAPC_WORLD, then CURRENT. With no
            world at all, the inputs file must set WORLD_ROOT itself.

    Before the run, the world files the stage lists are brought up to date
    with the template (sync_world_settings): a missing file is copied, missing
    keys are added. Each change is logged as a warning once logging is up.
    The world's own extra keys are left alone.
    Logs go to <WORLD_ROOT>/logs/<process>/<World>-<process>_<timestamp>.log.
    """
    chosen = resolve_world(world)
    notes: list[str] = []
    if chosen is not None:
        notes = sync_world_settings(stage_path(stage), chosen.root, chosen.name, env=build_run_values(process))
    p = init_pipeline_config(
        stage,
        process=process,
        verbose=verbose,
        resolve_fetchables=resolve_fetchables,
        world_root=chosen.root if chosen else None,
        validate=check_world_settings,
        missing_hint=MISSING_HINT,
    )
    for note in notes:
        logger.warn(f"World settings updated from the template: {note}")
    return p


@app.command("test")
def test() -> None:
    """Check that the CLI and logging work. Needs no config."""
    log.configure("mapcreator", level=log.INFO, include=["__main__"])
    logger.success("Test command executed successfully!")
