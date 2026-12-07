"""The line layout shared by the console and flat formats.

    [msg_typ]        message
    [process_step]       indented message (depth 1)
                     continuation lines hang under the message

The console uses this as is; the flat file puts a timestamp in front.
"""

import logging
import textwrap

from .._types import TAG_WIDTH


def human_line(record: logging.LogRecord, formatter: logging.Formatter,
               lead: str = "", indent: str = "    ") -> str:
    """Lay out one record as "<lead>[msg_typ] <message>".

    The tag is padded so messages line up, the message is indented by the
    record's depth, any traceback is added after it, and every line after
    the first hangs under the start of the message.
    """
    msg_typ = getattr(record, "msg_typ", "info")
    depth = getattr(record, "depth", 0) or 0
    # Captured Python warnings carry a fuller human version of the message.
    message = getattr(record, "human_text", None) or record.getMessage()

    body = f"{indent * depth}{message}"
    if record.exc_info:
        body = f"{body}\n{formatter.formatException(record.exc_info)}"

    prefix = f"{lead}[{msg_typ}]".ljust(len(lead) + TAG_WIDTH) + " "
    first, newline, rest = body.partition("\n")
    return prefix + first + newline + textwrap.indent(rest, " " * len(prefix))
