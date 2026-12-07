"""Where things live, derived from this file's location so the repo works on
any machine without editing paths.

    <repo>/mapcreator/resources/      defaults shipped with the package
    <repo>/worlds/<world>/            one folder per world
        config/                       world configs (tracked)
        inputs/                       source art: wonderdraft/, legacy/ (tracked)
        edits/                        edit layers (tracked)
        generated/                    everything the pipeline writes (ignored)
        logs/                         run logs (ignored)

The world folder is chosen by constants.WORLD_NAME for now; the project
folder model in the spec replaces this.
"""

from pathlib import Path

from mapcreator.project import constants as configs

PACKAGE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PACKAGE_DIR.parent

RESOURCES_DIR = PACKAGE_DIR / "resources"

WORLDS_DIR = REPO_DIR / "worlds"
WORLD_DIR = WORLDS_DIR / configs.WORLD_NAME.lower().replace(" ", "_")

WORLD_CONFIG_DIR = WORLD_DIR / "config"
INPUTS_DIR = WORLD_DIR / "inputs"
RAW_DATA_DIR = INPUTS_DIR / "legacy"
EDITS_DIR = WORLD_DIR / "edits"
LOGS_DIR = WORLD_DIR / "logs"

PROCESSED_DATA_DIR = WORLD_DIR / "generated"
RASTER_DATA_DIR = PROCESSED_DATA_DIR / "rasters"
VECTOR_DATA_DIR = PROCESSED_DATA_DIR / "vectors"
TEST_DATA_DIR = PROCESSED_DATA_DIR / "test_data"


if __name__ == "__main__":
    for name in ("REPO_DIR", "RESOURCES_DIR", "WORLD_DIR", "INPUTS_DIR", "PROCESSED_DATA_DIR", "LOGS_DIR"):
        print(f"{name} = {globals()[name]}")
