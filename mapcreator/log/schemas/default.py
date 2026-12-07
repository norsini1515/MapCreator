"""The JSON log's fields: which ones, in what order, and where each comes from.

A schema maps each output field name to a FieldSpec. Most fields read an
attribute of Python's log record (Source.RECORD); a field can also be a
fixed value (Source.CONST). Only the JSON format uses the schema.

Design notes: log_readme.md, "Technical notes".
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any
import datetime


def _iso(ts: float) -> str:
    """Epoch seconds -> local ISO 8601 timestamp to the second."""
    return datetime.datetime.fromtimestamp(ts).isoformat(timespec="seconds")


class Source(Enum):
    """Where a schema field's value comes from."""

    RECORD = "record"   # read a LogRecord attribute (native or extra)
    CONST = "const"     # a fixed value carried by the schema


@dataclass(frozen=True)
class FieldSpec:
    """How to fill one output field: its source, what to read (or the
    constant to emit), and an optional transform applied to the value."""

    source: Source
    # For RECORD: the LogRecord attribute name to read.
    # For CONST:  the constant value to emit.
    ref: object = None
    transform: Callable[[Any], Any] | None = None   # raw value -> output value


def _record(attr: str, transform: Callable[[Any], Any] | None = None) -> FieldSpec:
    """Shorthand for a field read from LogRecord attribute `attr`."""
    return FieldSpec(Source.RECORD, attr, transform)


# The default JSON fields, in order. Uncomment depth to include it.
DEFAULT_SCHEMA: dict[str, FieldSpec] = {
    "time":      _record("created", transform=_iso),
    "logger":    _record("name"),
    "msg_typ":   _record("msg_typ"),
    "module":    _record("module"),
    "line_no":   _record("lineno"),
    "func_name": _record("funcName"),
    "message":   _record("message"),
    # "depth":   _record("depth"),
}
