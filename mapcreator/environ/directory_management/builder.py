"""
Makes disk match a DirectoryConfig. The only code in the layout package that
writes to the filesystem.

    build_directories(dirs)                 # make what's missing
    build_directories(dirs, dry_run=True)   # report what would be made, change nothing

Idempotent, so a new world and an existing one go through the same steps:
parents first, make each directory if it is missing, and leave existing ones
alone. A root also gets any missing folders above it. Every failure in the pass is collected and raised together.

mapcreator.environ.directory_management.builder
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from mapcreator import log

logger = log.getLogger(__name__)

if TYPE_CHECKING:
    from .directory_config import DirectoryConfig


class DirectoryBuildError(RuntimeError):
    """The directory layout could not be established; `failures` lists every problem."""

    def __init__(self, failures: list[str]) -> None:
        self.failures = failures
        super().__init__(
            f"{len(failures)} directory action(s) failed:\n"
            + "\n".join(f"  {f}" for f in failures)
        )


def build_directories(dirs: DirectoryConfig, *, dry_run: bool = False) -> list[str]:
    """
    Make every declared directory that is missing, parents first. Returns the
    changes made (or, with dry_run, the changes that would be made); empty
    when disk already matches.

    Raises DirectoryBuildError listing every failure: a path that exists but is
    not a directory, or one that could not be created.
    """
    tag = "[dry-run] " if dry_run else ""
    changes: list[str] = []
    failures: list[str] = []
    failed: set[Path] = set()

    seen: set[Path] = set()
    for entry in dirs.entries:
        path = entry.path
        if path in seen:
            continue   # another section's root that is an existing entry's folder
        seen.add(path)
        if any(p in failed for p in path.parents):
            continue   # its parent already failed; that failure is reported
        if path.is_dir():
            continue
        if path.exists():
            failures.append(f"{entry.id} {path}: exists but is not a directory.")
            failed.add(path)
            continue
        changes.append(f"{tag}created {entry.id}: {path}")
        if dry_run:
            continue
        try:
            # A root may sit under folders the layout doesn't declare.
            path.mkdir(parents=entry in dirs.roots, exist_ok=True)
        except OSError as exc:
            failures.append(f"{entry.id} {path}: {exc.strerror or exc}.")
            failed.add(path)
            changes.pop()

    for c in changes:
        logger.info(c)
    if failures:
        raise DirectoryBuildError(failures)
    if not changes:
        logger.info(f"{tag}Directory layout already up to date ({len(dirs)} dirs).")
    return changes
