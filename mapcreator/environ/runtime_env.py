"""
Build the runtime values that ${env.*} references resolve against. This is the
single place MapCreator reads the environment; everything else gets these
values through the config.

| Key           | Source |
|---------------|--------|
| WORLD         | the `world` argument, else MAPCREATOR_WORLD |
| DATA_ROOT     | MAPCREATOR_DATA_ROOT: the folder on this machine that holds source art |
| PROCESS       | the `process` argument (the command name, e.g. extract-all) |
| REPO_ROOT     | this checkout, from the package location |
| USER, HOME    | the current user |
| RUN_TIMESTAMP | when the run started, %Y%m%d_%H%M%S |

WORLD and DATA_ROOT have no defaults: a guessed world or data folder reads or
writes the wrong files, so a missing one fails with the variable to set.

mapcreator.environ.runtime_env
"""

from __future__ import annotations

import getpass
import os
import re
from datetime import datetime
from pathlib import Path

from mapcreator import log
from mapcreator.utils.errors import fail

logger = log.getLogger(__name__)

WORLD_VAR = "MAPCREATOR_WORLD"
DATA_ROOT_VAR = "MAPCREATOR_DATA_ROOT"
REPO_ROOT = Path(__file__).resolve().parents[2]

_WORLD_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def resolve_user() -> str:
    """Current user: $USER or $USERNAME (Windows), else getpass.getuser()."""
    return os.environ.get("USER") or os.environ.get("USERNAME") or getpass.getuser()


def build_runtime_env(process: str, world: str | None = None) -> dict[str, str]:
    """
    The runtime values for one run. `process` names the run (the CLI command);
    `world` overrides MAPCREATOR_WORLD.

    Raises
    ------
    KeyError   : the world or the data root is not set.
    ValueError : the world name or process is not usable in a path, or the
                 data root is not an existing folder.
    """
    world = world or os.environ.get(WORLD_VAR)
    if not world:
        fail(logger, f"No world selected: pass --world or set {WORLD_VAR} (e.g. {WORLD_VAR}=ettrial).", KeyError)
    if not _WORLD_NAME.match(world):
        fail(logger, f"World name {world!r} must be letters, digits, '_' or '-' (it names a folder).")
    if not process or not _WORLD_NAME.match(process):
        fail(logger, f"Process name {process!r} must be letters, digits, '_' or '-' (it names a log folder).")

    data_root = os.environ.get(DATA_ROOT_VAR)
    if not data_root:
        fail(
            logger,
            f"{DATA_ROOT_VAR} is not set. Point it at the folder on this machine that holds "
            f"your source art (e.g. {DATA_ROOT_VAR}=D:/mapcreator_data).",
            KeyError,
        )
    data_path = Path(data_root).expanduser()
    if not data_path.is_dir():
        fail(logger, f"{DATA_ROOT_VAR}={data_root!r} is not an existing folder.")

    return {
        "WORLD": world,
        "DATA_ROOT": data_path.resolve().as_posix(),
        "PROCESS": process,
        "REPO_ROOT": REPO_ROOT.as_posix(),
        "USER": resolve_user(),
        "HOME": Path.home().as_posix(),
        "RUN_TIMESTAMP": datetime.now().strftime("%Y%m%d_%H%M%S"),
    }


if __name__ == "__main__":
    print(build_runtime_env("test"))
