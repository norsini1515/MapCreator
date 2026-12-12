# utils

Small helpers used across the package.

| File        | Purpose |
|-------------|---------|
| `errors.py` | `fail(logger, msg, exc=ValueError, *, cause=None)`: log at ERROR on the caller's logger, then raise. The record points at the line that called `fail()` |
| `image_ops.py` | `flood_fill(image, seed, value)` and `invert(image)` on uint8 images; kept for painting regions and masks in later stages |
| `files.py`  | `identify_latest_file(directory, pattern)` and `identify_latest(names, pattern)`: the newest file matching a glob, ranked by `vN` in the name, then the latest date in the name, then modification time. `rank_key(name)` exposes the ranking |

## What to know before jumping in

- Use `fail()` for errors that should land in the run log: it replaces the
  `logger.error(msg); raise X(msg)` pair.
- Dates recognized in names: `20261207`, `20261207_1530`, `12072026`,
  `2026-12-07`, `12-07-2026`. A `v` followed by more than two digits is read as
  a date, not a version.
