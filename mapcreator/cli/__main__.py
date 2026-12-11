"""CLI entry point: `mapc <command>` or `python -m mapcreator.cli <command>`.

Commands live in app.py (test), world.py (initialize, worlds, use),
extract.py (extract-*) and edit.py (recolor, paint); importing those modules
registers them on `app`.
"""

from mapcreator.cli import edit, extract, world  # noqa: F401  (registers commands)
from mapcreator.cli.app import app


def main() -> None:
    app()


if __name__ == "__main__":
    main()
