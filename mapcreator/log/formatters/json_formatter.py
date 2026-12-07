"""JSONFormatter: writes each log message as one line of JSON.

The fields come from the schema (schemas/default.py), in that order, and
nothing else is added. If a message has a traceback, it is added to the end
of the message text.

Design notes: log_readme.md, "Technical notes".
"""

import json
import logging

from ..schemas import DEFAULT_SCHEMA, FieldSpec, Source


class JSONFormatter(logging.Formatter):
    """File formatter for file_format="json": one JSON object per line with
    exactly the schema's fields (DEFAULT_SCHEMA unless one is passed)."""

    def __init__(self, schema: dict[str, FieldSpec] | None = None) -> None:
        super().__init__()
        self.schema = schema if schema is not None else DEFAULT_SCHEMA

    def format(self, record: logging.LogRecord) -> str:
        """Render one record as a JSON line, walking the schema in order."""
        # The full message text (with %-args filled in), plus any traceback.
        message = record.getMessage()
        if record.exc_info:
            message = f"{message}\n{self.formatException(record.exc_info)}"
        record.message = message

        out: dict[str, object] = {}
        for field, spec in self.schema.items():
            if spec.source is Source.CONST:
                out[field] = spec.ref
            else:  # Source.RECORD
                # A field this record doesn't have comes out as null.
                val = getattr(record, str(spec.ref), None)
                if spec.transform is not None and val is not None:
                    val = spec.transform(val)
                out[field] = val

        return json.dumps(out, default=str)
