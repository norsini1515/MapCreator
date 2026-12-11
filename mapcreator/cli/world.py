"""Commands that manage worlds.

- initialize: set up a world folder, or add new default settings to one
- worlds: list the known worlds, marking the one commands use by default
- use: set the default world (CURRENT in config/worlds.yml)
"""

from pathlib import Path
from typing import Optional

import typer

from mapcreator.cli.app import app, VERBOSE_OPTION
from mapcreator.world import ENV_VAR, initialize_world, load_registry, set_current
from mapcreator.world.registry import selected_world_name


@app.command("initialize")
def initialize(
    name: str = typer.Argument(..., help="World name; also its folder name under MAP_DATA."),
    path: Optional[Path] = typer.Option(None, "--path", "-p", help="Create the world here instead of <MAP_DATA>/<name>."),
    dry_run: bool = typer.Option(False, "--dry-run", "-n", help="Show what would change; write nothing."),
    verbose: bool = VERBOSE_OPTION,
) -> None:
    """Set up a world, or bring its settings up to date with the repo's defaults.

    Copies each default settings file the world lacks into <world>/config/, and
    adds only the missing keys to the ones it has: nothing the world set is
    changed. Registers the world in config/worlds.yml and creates its folders.
    """
    report = initialize_world(name, path=path, dry_run=dry_run, verbose=verbose)
    if dry_run:
        for line in report.lines():
            typer.echo(line)
        typer.echo("Dry run: nothing written.")


@app.command("worlds")
def worlds() -> None:
    """List the known worlds; * marks the one commands use by default."""
    registry = load_registry()
    if not registry.worlds:
        typer.echo(f"No worlds in {registry.path}. Create one with `mapc initialize <name>`.")
        return
    env_name, _ = selected_world_name(None)
    default = registry.find(env_name) if env_name else None
    default = default or (registry.find(registry.current) if registry.current else None)
    for name, root in sorted(registry.worlds.items(), key=lambda kv: kv[0].lower()):
        mark = "*" if default and default.name == name else " "
        state = "" if (root / "config").is_dir() else "  (no config: run `mapc initialize`)"
        typer.echo(f"{mark} {name:<16} {root}{state}")
    if env_name:
        typer.echo(f"Default from {ENV_VAR}={env_name}")


@app.command("use")
def use(name: str = typer.Argument(..., help="A known world (any case).")) -> None:
    """Make NAME the default world for later commands (CURRENT in config/worlds.yml)."""
    world = set_current(name)
    typer.echo(f"Default world: {world.name} ({world.root})")
    env_name, _ = selected_world_name(None)
    if env_name and env_name.lower() != world.name.lower():
        typer.echo(f"Note: {ENV_VAR}={env_name} is set in this shell and wins over CURRENT.")
