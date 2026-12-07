"""PlainFormatter: the readable text log file (file_format="flat").

    2026-09-15 10:50:46 [info]           carved 12 river channels

Same layout as the console, with a timestamp in front and no color. It
leaves out module, line and function to keep lines short; use the JSON
format when you need those.

Design notes: log_readme.md, "Technical notes".
"""

import datetime
import logging

from ..schemas import FieldSpec
from ._layout import human_line


class PlainFormatter(logging.Formatter):
    """File formatter for file_format="flat": "<timestamp> [msg_typ] message"
    with messages aligned to one column and indented by depth."""

    def __init__(self, schema: dict[str, FieldSpec] | None = None, indent: str = "    ",
                 timefmt: str = "%Y-%m-%d %H:%M:%S") -> None:
        # schema is accepted but not used; see the technical notes.
        super().__init__()
        self.indent = indent
        self.timefmt = timefmt

    def format(self, record: logging.LogRecord) -> str:
        """Render one record as an aligned flat line, plus any traceback."""
        ts = datetime.datetime.fromtimestamp(record.created).strftime(self.timefmt)
        return human_line(record, self, lead=f"{ts} ", indent=self.indent)
