# log/formatters

How a log record becomes text. `configure()` picks the formatters; nothing else
in the package imports these directly.

| File                  | Used for | Output |
|-----------------------|----------|--------|
| `_layout.py`          | console and flat | the shared line layout: `[msg_typ]` tag, depth indent, hanging continuation lines |
| `color_formatter.py`  | console  | the layout in color, one color per message type |
| `plain_formatter.py`  | `file_format="flat"` | the layout with a timestamp in front and no color |
| `json_formatter.py`   | `file_format="json"` | one JSON object per line, fields from the schema |

## What to know before jumping in

- Console and flat share `_layout.human_line`, so a layout change shows up in
  both.
- Adding a file format means adding a formatter here and one entry in
  `_FILE_FORMATTERS` in `core.py`.
- Background and design notes: `log/log_readme.md`, "Technical notes".
