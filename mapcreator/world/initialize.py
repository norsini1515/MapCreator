"""
`mapc initialize <name>`: set up a world folder, or bring an existing one up
to date with the repo's settings.

1. Pick the folder: the registered one, else --path, else <MAP_DATA>/<name>.
2. Copy each file of config/world_template/ into the same place under
   <world>/config/ when the world doesn't have it; add only the missing keys
   to the ones it has (files in the older flat layout are moved first).
3. Register the world in config/worlds.yml.
4. Build a run on the world (stage `initialize`), which creates its folder
   layout and logs to <world>/logs/initialize/.
5. Check the world's definitions against what the code expects.

Running it again on the same world is safe: it changes nothing the world set.

mapcreator.world.initialize
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from mapcreator import log
from mapcreator.environ import PipelineConfig, init_pipeline_config
from mapcreator.utils.errors import fail
from .registry import World, load_registry, new_world_root, register_world
from .settings import (
    MISSING_HINT,
    SettingsFile,
    check_definitions,
    check_world_settings,
    plan_world_settings,
    write_world_settings,
)

logger = log.getLogger(__name__)

STAGE = "initialize"


@dataclass
class InitReport:
    """What initialize did (or, for a dry run, would do)."""
    world: World
    files: list[SettingsFile]
    dry_run: bool = False
    pipeline: PipelineConfig | None = None
    problems: list[str] = field(default_factory=list)

    @property
    def created(self) -> list[SettingsFile]:
        return [f for f in self.files if f.created]

    @property
    def updated(self) -> list[SettingsFile]:
        return [f for f in self.files if f.added and not f.created]

    @property
    def moved(self) -> list[SettingsFile]:
        return [f for f in self.files if f.moved_from is not None]

    @property
    def changed(self) -> list[SettingsFile]:
        """Every file initialize writes (or, for a dry run, would write)."""
        return [f for f in self.files if f.changed]

    def lines(self) -> list[str]:
        """The report, one line per fact, for the console or the log."""
        verb = "would " if self.dry_run else ""
        out = [f"World {self.world.name!r} at {self.world.root}"]
        for f in self.moved:
            out.append(f"  {f.relative}: {verb}move from {f.moved_from.name}")
        for f in self.created:
            out.append(f"  {f.relative}: {verb}create from the template")
        for f in self.updated:
            out.append(f"  {f.relative}: {verb}add {', '.join(f.added)}")
        for f in self.files:
            if f.extra:
                out.append(f"  {f.relative}: not in the template (kept): {', '.join(f.extra)}")
        if not self.changed:
            out.append("  settings are up to date")
        for problem in self.problems:
            out.append(f"  problem: {problem}")
        return out


def initialize_world(
    name: str,
    *,
    path: Path | None = None,
    registry_path: Path | None = None,
    dry_run: bool = False,
    verbose: bool = False,
    to_file: bool = True,
) -> InitReport:
    """
    Set up or update world `name` (see the module docstring). A dry run
    writes nothing, registers nothing and builds no run; the report says what
    would change. A world whose definitions fail the checks fails at the end,
    after its files are written, so it can be fixed in place.
    """
    if not name or "/" in name or "\\" in name:
        fail(logger, f"World name {name!r} must be a plain name (it is a folder name).", ValueError)

    known = load_registry(registry_path).find(name)
    if known is not None:
        name = known.name                  # the registered spelling, whatever case was typed
    root = new_world_root(name, path, registry_path)
    files = plan_world_settings(root / "config", name)
    report = InitReport(world=World(name, root), files=files, dry_run=dry_run)
    if dry_run:
        return report

    write_world_settings(files)
    report.world = register_world(name, root, registry_path)

    report.pipeline = init_pipeline_config(
        STAGE,
        process="initialize",
        verbose=verbose,
        to_file=to_file,
        world_root=root,
        validate=check_world_settings,
        missing_hint=MISSING_HINT,
    )
    report.problems = check_definitions(report.pipeline.cfg.as_dict())

    logger.process_step("World settings")
    for line in report.lines():
        logger.info(line)
    if report.problems:
        fail(logger, f"World {report.world.name!r} has {len(report.problems)} problem(s) in its definitions; see above.", ValueError)
    logger.success(f"World {report.world.name!r} is ready")
    return report
