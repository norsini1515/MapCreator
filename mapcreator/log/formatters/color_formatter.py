"""ColorFormatter: the colored lines you see in the terminal.

    [section]        Terrain
    [process_step]       rivers

Same layout as the flat file, without the timestamp, with each line colored
by its message type (colors are in _types.py).

Design notes: log_readme.md, "Technical notes".
"""

import logging

from .._types import color_of
from ._layout import human_line

_RESET = "\033[0m"


def _ansi(rgb: tuple[int, int, int]) -> str:
    """ANSI truecolor foreground escape for an RGB tuple."""
    r, g, b = rgb
    return f"\033[38;2;{r};{g};{b}m"


class ColorFormatter(logging.Formatter):
    """Console formatter: "[msg_typ] message" with tags padded to one width,
    indented by depth and colored by msg_typ. use_color=False gives the same
    line without ANSI codes."""

    def __init__(self, use_color: bool = True, indent: str = "    ") -> None:
        super().__init__()
        self.use_color = use_color
        self.indent = indent

    def format(self, record: logging.LogRecord) -> str:
        """Render one record as a (colored) console line, plus any traceback."""
        line = human_line(record, self, indent=self.indent)
        if self.use_color:
            rgb = color_of(getattr(record, "msg_typ", "info"))
            if rgb is not None:
                line = f"{_ansi(rgb)}{line}{_RESET}"
        return line
