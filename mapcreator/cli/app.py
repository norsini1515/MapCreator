"""The Typer app and the run setup every command shares.

Command modules (extract, edit) register themselves on `app` when imported;
mapcreator/cli/__main__.py imports them all.

Every command starts with configure_logging(<process>), exactly once.
"""

from datetime import datetime
from pathlib import Path

import typer
import yaml

from mapcreator import log
from mapcreator.project import paths as directories, constants as configs

app = typer.Typer(no_args_is_help=True)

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
        # Under `python -m mapcreator.cli` the entry module's logger is "__main__".
        include=["__main__"],
    )


@app.command("test")
def test():
    configure_logging("test", to_file=False)
    logger.success("Test command executed successfully!")
