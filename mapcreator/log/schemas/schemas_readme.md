# log/schemas

Which fields the JSON log writes, in what order, and where each value comes
from. Only the JSON format uses a schema.

| File         | Purpose |
|--------------|---------|
| `default.py` | `DEFAULT_SCHEMA`: time, logger, msg_typ, module, line_no, func_name, message. `FieldSpec` and `Source` (read a log record attribute, or a constant) |

## What to know before jumping in

- Pass `schema=` to `log.configure` to use a different field set.
- The schema grows by enriching `FieldSpec`, not by adding special cases to
  the formatter.
