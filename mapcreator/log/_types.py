"""The message types: each one's level and console color, in one table.

Add or recolor a type here and every part of the package picks it up.

Design notes: log_readme.md, "Technical notes".
"""

import logging

# Level names, so the rest of the package doesn't import logging just for
# these. WARN is the standard WARNING.
DEBUG = logging.DEBUG
INFO = logging.INFO
WARN = logging.WARNING
ERROR = logging.ERROR

# msg_typ -> (level, console color as RGB).
TYPES: dict[str, tuple[int, tuple[int, int, int]]] = {
    "section":        (INFO,  (250, 197, 97)),   # top-level heading  (gold)
    "process_step":   (INFO,  (171, 52, 235)),   # sub-heading        (purple)
    "info":           (INFO,  (0, 255, 255)),    # normal message     (cyan)
    "success":        (INFO,  (13, 170, 13)),    # completion marker  (green)
    "debug":          (DEBUG, (150, 150, 150)),  # debug message      (grey)
    "setting_config": (DEBUG, (220, 179, 221)),  # config record      (lavender)
    "warn":           (WARN,  (255, 255, 0)),    # warning            (yellow)
    "error":          (ERROR, (255, 0, 0)),      # error              (red)
}


# Width of the widest "[msg_typ]" tag. The console and flat formats pad every
# tag to this width so messages start in the same column.
TAG_WIDTH = max(len(t) for t in TYPES) + 2


def level_of(msg_typ: str) -> int:
    """Severity level for a msg_typ. Unknown types default to INFO."""
    entry = TYPES.get(msg_typ)
    return entry[0] if entry else INFO


def color_of(msg_typ: str) -> tuple[int, int, int] | None:
    """Console RGB for a msg_typ, or None if the type has no color."""
    entry = TYPES.get(msg_typ)
    return entry[1] if entry else None
