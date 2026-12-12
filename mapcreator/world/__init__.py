"""
Worlds: which ones this checkout knows (config/worlds.yml), choosing one for a
run, and keeping each world's own settings in step with the repo's defaults.

    from mapcreator.world import resolve_world, initialize_world
    world = resolve_world("ettrial")          # --world, MAPC_WORLD, then CURRENT
    initialize_world("Ettrial", dry_run=True)

mapcreator.world
"""

from .registry import (
    ENV_VAR,
    WORLDS_FILE,
    World,
    WorldRegistry,
    load_registry,
    register_world,
    resolve_world,
    set_current,
)
from .settings import check_definitions, check_world_settings, plan_world_settings, template_files
from .initialize import InitReport, initialize_world

__all__ = [
    "ENV_VAR",
    "WORLDS_FILE",
    "World",
    "WorldRegistry",
    "load_registry",
    "register_world",
    "resolve_world",
    "set_current",
    "check_definitions",
    "check_world_settings",
    "template_files",
    "plan_world_settings",
    "initialize_world",
    "InitReport",
]

