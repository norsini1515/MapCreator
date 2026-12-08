"""
Find the newest file matching a glob pattern.

Ranking, highest wins:
  1. a version segment in the name (`_v2_`, `_v12`), 1 or 2 digits
  2. the latest date found in the name (20261207, 20261207_1530, 12072026, 2026-12-07, ...)
  3. file modification time, as the final tiebreaker

So `Ettrial_v2_20261201.png` beats `Ettrial_v1_20261206.png`, and
`baseland_12182025_1.jpg` beats `baseland_10282025.jpg`.

mapcreator.utils.files
"""

from __future__ import annotations

import datetime
import re
from fnmatch import fnmatch
from pathlib import Path
from typing import Callable, Iterable

from mapcreator import log
from .errors import fail

logger = log.getLogger(__name__)

DATE_FORMATS: tuple[str, ...] = ("%Y%m%d_%H%M", "%Y%m%d", "%m%d%Y", "%Y-%m-%d", "%m-%d-%Y")
_VERSION_RE = re.compile(r"^v(\d{1,2})$")


def rank_key(filename: str) -> tuple[int, datetime.datetime]:
    """
    Rank a filename by (version, date) parsed from the name alone.

    version : integer from a standalone vN segment (v1, v2). A long all-digit
              segment like v20260728 is a date, not a version, so the version
              match is limited to 1 or 2 digits.
    date    : the latest parseable date (or date_time) across the name's
              segments, trying each segment and each adjacent pair so fused
              stamps like v20260728_1357 are caught.
    """
    parts = Path(filename).stem.split("_")

    version = 0
    for p in parts:
        m = _VERSION_RE.match(p.lower())
        if m:
            version = int(m.group(1))
            break

    cleaned = [re.sub(r"^v", "", p) for p in parts]
    candidates: list[str] = []
    for i, seg in enumerate(cleaned):
        candidates.append(seg)
        if i + 1 < len(cleaned):
            candidates.append(f"{seg}_{cleaned[i + 1]}")

    parsed: list[datetime.datetime] = []
    for c in candidates:
        for fmt in DATE_FORMATS:
            try:
                parsed.append(datetime.datetime.strptime(c, fmt))
                break
            except ValueError:
                continue

    best = max(parsed) if parsed else datetime.datetime.min
    logger.debug(f"rank_key '{filename}' -> version={version}, date={best}")
    return version, best


def identify_latest(
    filenames: Iterable[str],
    pattern: str,
    *,
    mtime_lookup: Callable[[str], float] | None = None,
) -> str:
    """
    The newest filename matching `pattern`, by rank_key. With `mtime_lookup`,
    modification time breaks ties on version and date.

    Raises FileNotFoundError (logged) when nothing matches.
    """
    matches = [f for f in filenames if fnmatch(f, pattern)]
    if not matches:
        fail(logger, f"No filename matching pattern '{pattern}' found.", FileNotFoundError)

    logger.debug(f"{len(matches)} file(s) match '{pattern}': {matches}")
    if mtime_lookup is None:
        latest = max(matches, key=rank_key)
    else:
        latest = max(matches, key=lambda f: (*rank_key(f), mtime_lookup(f)))

    logger.info(f"Latest file resolved: {latest}")
    return latest


def identify_latest_file(directory: Path, pattern: str) -> str:
    """The newest file name in `directory` matching `pattern` (see identify_latest)."""
    names = [p.name for p in Path(directory).glob(pattern) if p.is_file()]
    if not names:
        fail(logger, f"No file matching '{pattern}' in {directory}.", FileNotFoundError)
    return identify_latest(names, pattern, mtime_lookup=lambda n: (Path(directory) / n).stat().st_mtime)
