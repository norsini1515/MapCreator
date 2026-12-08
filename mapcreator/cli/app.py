"""The Typer app and the run setup every command shares.

Command modules (extract, edit) register themselves on `app` when imported;
mapcreator/cli/__main__.py imports them all.

Every command that does work starts with start_run(...), exactly once: it
builds the run's PipelineConfig (runtime values, config, layout, files) and
configures logging. See mapcreator/environ/environ_readme.md.
"""

from pathlib import Path
from typing import Optional

import typer

from mapcreator import log
from mapcreator.environ import PipelineConfig, init_pipeline_config

app = typer.Typer(no_args_is_help=True)

logger = log.getLogger(__name__)

# Shared options, so every command spells them the same way.
WORLD_OPTION = typer.Option(
    None, "--world", "-w",
    help="World to run on (a folder under worlds/). Defaults to MAPCREATOR_WORLD.",
)
VERBOSE_OPTION = typer.Option(False, "--verbose", "-v", help="DEBUG logging (also: run.VERBOSE in config).")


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

    Logs go to worlds/<world>/logs/<process>/<World>-<process>_<timestamp>.log.
    """
    return init_pipeline_config(
        stage,
        process=process,
        world=world,
        verbose=verbose,
        resolve_fetchables=resolve_fetchables,
    )


@app.command("test")
def test() -> None:
    """Check that the CLI and logging work. Needs no world or config."""
    log.configure("mapcreator", level=log.INFO, include=["__main__"])
    logger.success("Test command executed successfully!")
