"""
PipelineConfig, the config of configs for one run, and init_pipeline_config(),
the single entry point every CLI command calls. Reads the runtime values,
resolves the stage's inputs YAML into config, resolves and builds the world's
directory layout, configures logging once, and finds the stage's input files.

    from mapcreator.environ import init_pipeline_config
    p = init_pipeline_config("extract_sketch", process="extract-all")
    p.cfg.get_float("vectorize.MIN_AREA")
    p.dirs.world.generated                     # Path, from the `dirs` layout
    p.transfers.fetchables.sketch_image.path   # newest matching source image
    p.log_path

mapcreator.environ.pipeline_config
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from mapcreator import log
from mapcreator.utils.errors import fail
from .config_parser import ConfigParser
from .directory_management import DirectoryConfig
from .files_config import FilesConfig
from .input_config import InputConfig
from .runtime_env import build_runtime_env

logger = log.getLogger(__name__)

STAGES_DIR = Path(__file__).resolve().parents[1] / "config" / "stages"


def stage_path(stage: str | Path) -> Path:
    """
    The inputs file for `stage`: a path to a YAML file, or the name of one in
    mapcreator/config/stages/ ("extract_sketch" -> stages/extract_sketch.yml).
    """
    p = Path(stage)
    if p.suffix.lower() in {".yml", ".yaml"}:
        return p
    named = STAGES_DIR / f"{stage}.yml"
    if not named.is_file():
        known = sorted(f.stem for f in STAGES_DIR.glob("*.yml"))
        fail(logger, f"No stage named {str(stage)!r} in {STAGES_DIR} (known: {known}).", FileNotFoundError)
    return named


class PipelineConfig:
    """
    Assembled run context: runtime values, resolved config, typed directories,
    the stage's files, and the run log.

    Build with init_pipeline_config() (or PipelineConfig.build()); commands
    read what they need off the instance:
        p.cfg        # InputConfig: everything, through typed get_*()
        p.dirs       # DirectoryConfig: typed Path attributes
        p.transfers  # FilesConfig: fetchables (inputs) and deliverables (outputs)
        p.env        # the runtime values (${env.*})
        p.process, p.world, p.verbose, p.log_path
    """

    def __init__(
        self,
        cfg: InputConfig,
        dirs: DirectoryConfig,
        transfers: FilesConfig,
        *,
        env: dict[str, str],
        inputs_path: Path,
        verbose: bool,
        log_path: Path | None,
    ) -> None:
        self.cfg = cfg
        self.dirs = dirs
        self.transfers = transfers
        self.env = dict(env)
        self.inputs_path = inputs_path
        self.verbose = verbose
        self.log_path = log_path

        self.process: str = env["PROCESS"]
        self.world: str = env["WORLD"]

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def build(
        cls,
        stage: str | Path,
        *,
        process: str,
        world: str | None = None,
        verbose: bool = False,
        resolve_fetchables: bool = True,
        to_file: bool = True,
    ) -> PipelineConfig:
        """
        Resolve config and directories, configure logging once, find the
        stage's files, and return the PipelineConfig.

        stage              : a stage name in config/stages/ or a path to an inputs YAML.
        process            : the run's name (the CLI command); names the log folder and file.
        world              : overrides MAPCREATOR_WORLD.
        verbose            : DEBUG logging; also turned on by run.VERBOSE in the config.
        resolve_fetchables : bind each fetchable to its newest matching file now
                             (a missing input fails the build). False skips.
        to_file            : write a run log file (False: console only).

        Logging is configured exactly once, after the config and layout are
        resolved, because the log folder comes from the layout. A failure
        before that point (a missing variable, a bad YAML) is raised with its
        message, so it still reaches the terminal.
        """
        inputs_path = stage_path(stage).resolve()

        # -- runtime values, config, layout (pure: nothing on disk changes) ----
        env = build_runtime_env(process, world)
        cfg = ConfigParser(env=env).parse(inputs_path)
        dirs = DirectoryConfig(cfg)
        verbose = verbose or cfg.get_bool("run.VERBOSE", False)

        # -- run logging: once per run -------------------------------------------
        log_dir = Path(dirs.resolve(cfg.get_str("run.LOG_DIR"))) if to_file else None
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
        run_logger = log.configure(
            "mapcreator",
            level=log.DEBUG if verbose else log.INFO,
            console=True,
            log_dir=log_dir,
            filename=cfg.get_str("run.LOG_FILE", f"{env['WORLD']}-{process}_{env['RUN_TIMESTAMP']}"),
            file_format=cfg.get_str("run.LOG_FILE_FORMAT", "flat"),
            # Under `python -m mapcreator.cli` the entry module's logger is "__main__".
            include=["__main__"],
        )
        log_path = next(
            (Path(h.baseFilename) for h in run_logger.logger.handlers
             if isinstance(h, logging.FileHandler)),
            None,
        )

        logger.section(f"MapCreator: {process} ({cfg.get_str('world.NAME', env['WORLD'])})")
        logger.info(f"inputs : {inputs_path}")
        logger.info(f"log    : {log_path or 'console only'}")
        for key in sorted(env):
            logger.setting_config(f"env.{key} = {env[key]}")

        # -- directories ------------------------------------------------------
        logger.process_step("Building directory layout")
        dirs.build_directories()

        # -- transferable files ----------------------------------------------
        # After the directory build (locations may be layout directories) and
        # after logging is up (so resolution lands in the file). Fetchables are
        # globbed here, and a missing input fails the build, naming every miss.
        logger.process_step("Resolving input and output files")
        transfers = FilesConfig(cfg, dirs, resolve_fetchables=resolve_fetchables)
        for t in transfers.fetchables:
            if t.resolved:
                logger.info(f"{t.name}: {t.path}")

        logger.success("Run initialized")
        return cls(
            cfg, dirs, transfers,
            env=env, inputs_path=inputs_path, verbose=verbose, log_path=log_path,
        )

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return f"{type(self).__name__}(process={self.process!r}, world={self.world!r})"

    def __str__(self) -> str:
        return (
            f"{type(self).__name__}:\n"
            f"  process : {self.process}\n"
            f"  world   : {self.world}\n"
            f"  verbose : {self.verbose}\n"
            f"  inputs  : {self.inputs_path}\n"
            f"  log     : {self.log_path}\n"
            f"  dirs    : {len(self.dirs)} directories\n"
            f"  files   : {self.transfers!r}"
        )

    def describe(self) -> dict[str, Any]:
        """A plain summary, for --dry-run style output."""
        return {
            "process": self.process,
            "world": self.world,
            "inputs": str(self.inputs_path),
            "log": str(self.log_path),
            "dirs": {e.id: str(e.path) for e in self.dirs.entries},
            "fetchables": {t.name: str(t.path) for t in self.transfers.fetchables if t.resolved},
        }


def init_pipeline_config(
    stage: str | Path,
    *,
    process: str,
    world: str | None = None,
    verbose: bool = False,
    resolve_fetchables: bool = True,
    to_file: bool = True,
) -> PipelineConfig:
    """Thin wrapper over PipelineConfig.build(), the standard entry point."""
    return PipelineConfig.build(
        stage,
        process=process,
        world=world,
        verbose=verbose,
        resolve_fetchables=resolve_fetchables,
        to_file=to_file,
    )
