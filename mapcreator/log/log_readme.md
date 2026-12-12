# mapcreator.log

A semantic logging layer built on top of the standard library `logging`.

You name a logger, call a method that says what kind of message it is
(`section`, `process_step`, `success`, ...), and configure once where output
goes. The library handles levels, routing, and formatting. It is a thin layer
on stdlib, not a parallel logging system, so everything you already know about
`logging` (the registry, real levels, handlers, propagation) still holds.

This document has three parts: the **design** (what the pieces are and why they
are shaped this way), a **user guide** (how to use it), and **technical notes**
(implementation details and the reasons behind them, file by file, for anyone
changing the code). It describes the code as it stands, not future plans.

---

## Part 1: Design

### The two axes

Every log call carries two independent things:

- **Severity** (`DEBUG`, `INFO`, `WARNING`, `ERROR`). This is the filter axis.
  `configure(level=...)` sets the threshold; anything below it is dropped.
- **`msg_typ`**, a semantic label (`section`, `success`, `setting_config`, ...).
  This rides along on the record and says what the message *is*, independent of
  how severe it is. Formatters use it (color, the `[msg_typ]` tag in flat
  output); filters ignore it.

Keeping these separate is the core idea. You never pick a level for an
info-class message. You call the method that names the message, and it emits at
its own locked level. Only `warn` and `error` are deliberate severity choices.

### The eight semantic methods

`msg_typ` to level mapping (the single source of truth is `_types.TYPES`):

| Method            | Level   | Meaning                         |
|-------------------|---------|---------------------------------|
| `section`         | INFO    | top-level heading               |
| `process_step`    | INFO    | sub-heading (defaults depth=1)  |
| `info`            | INFO    | normal message                  |
| `success`         | INFO    | completion marker               |
| `debug`           | DEBUG   | debug detail                    |
| `setting_config`  | DEBUG   | a config/setting record         |
| `warn`            | WARNING | warning                         |
| `error`           | ERROR   | error                           |

Stdlib spellings are kept so the logger is drop-in familiar:

- `warning` is an alias for `warn` (same frames, so caller attribution stays
  correct).
- `exception(msg)` logs at ERROR with the active traceback attached.
- There is deliberately no `critical`; use `error`. (The inherited stdlib
  `critical` still works but carries no `msg_typ`, so it renders as "info".)

### `depth` is presentation only

Every semantic method takes a keyword-only `depth` (an int). It controls
indentation in the console and flat outputs so a `section` / `process_step`
outline reads as a tree. It is **not** part of the default JSON schema: the
structured record stays flat, and indentation is a rendering concern. `depth`
is keyword-only so it can never be mistaken for a `%`-style format argument.

### Lifecycle: configure once, use anywhere

- `getLogger(name)` anywhere, at module top, as often as you like. It never
  configures output, so a library module that only calls `getLogger` stays
  silent until an entry point configures things. It attaches a `NullHandler` so
  an unconfigured logger neither errors nor prints.
- `configure(name, ...)` once, at the entry point (under `__main__`). It owns
  where output goes. It is idempotent: it removes and closes existing handlers
  on the named logger before wiring fresh ones, so calling it twice never
  double-logs or leaks a file handle. There is no teardown; stdlib closes
  handlers at interpreter exit.
- `configure` also hooks two process-wide things: Python warnings and uncaught
  exceptions are sent to the logger it just configured, on top of Python's usual
  printing (see "Python warnings" and "Uncaught exceptions" below). This is one
  more reason it belongs only at the entry point.
- **No default log location.** Nothing in this package picks a folder on its
  own. A file is written only where the caller says (`log_dir` on
  `configure`); with no folder, output is console only. Where logs belong
  depends on where a program runs, which the caller knows and the package
  doesn't.

### Names and the hierarchy

Logger names are dotted and use stdlib's hierarchy directly. If you
`configure("mapcreator.extract")`, then `getLogger("mapcreator.extract.rivers")` has no handlers
of its own but **propagates** up to `mapcreator.extract`, uses its handlers and file,
and inherits its level. The record still carries its own name
(`mapcreator.extract.rivers`), which is visible in the JSON via the `logger` field. So
one configured parent gives every child the same output, distinguished by name.

`configure` sets `propagate = False` on the logger it configures, so records
stop there and do not also hit the root logger's default handler (no duplicate
console line).

### Package layout

```
log/
  __init__.py      public surface: getLogger, configure,
                   DEBUG/INFO/WARN/ERROR, DEFAULT_SCHEMA
  core.py          _SemanticLogger (the eight methods), getLogger, configure
  _hooks.py        the warnings and uncaught-exception hooks configure installs
  _types.py        msg_typ -> (level, color) table; level constants
  formatters/      JSONFormatter, ColorFormatter, PlainFormatter, and _layout
                   (the line layout console and flat share)
  schemas/         DEFAULT_SCHEMA and the field -> FieldSpec form
  decorators/      one module per category (planned: observer, around)
```

### Route vs render

Handlers route, formatters render. Color is a formatter concern, not a handler
one. This split is why three output styles fall out cleanly:

- **JSONFormatter** (the `json` file format): one JSON object per line, driven
  entirely by the active schema. Change the schema, change the JSON, no
  formatter edit. A missing field is emitted as `null` rather than raising.
- **ColorFormatter** (console): a colored, human line, `[msg_typ] message`,
  laid out like the flat format without the timestamp: tags padded so messages
  line up, indented by `depth`, continuation lines hung under the message, and
  colored by `msg_typ`.
- **PlainFormatter** (the `flat` file format): a fixed human layout,
  `<timestamp> [msg_typ] message`, with the tag padded so every message
  starts at the same column, indented by `depth`. Intentionally not
  schema-driven; a different field set in text is a JSON concern.

### Schemas

A schema is an ordered mapping of output field name to `FieldSpec`. A spec says
where the value comes from (`RECORD`, a `LogRecord` attribute; or `CONST`, a
fixed value) and may carry an optional `transform` callable the formatter
applies (for example, rendering `time` as ISO). The shape is deliberately the
simplest thing that works, and it grows by enriching `FieldSpec`, not by
changing what callers see. `DEFAULT_SCHEMA` emits: `time`, `logger`, `msg_typ`,
`module`, `line_no`, `func_name`, `message`.

### Decorators

Decorators are **explicit**: each one does exactly what its name says to a
function's inputs or outputs, and never guesses what the function means. A
decorator that tries to infer *what* a function means gets brittle, so that
line is held deliberately. Whatever the function means, its body logs that
itself.

Decorators are grouped into categories by **when they act** relative to the
call:

| Category | When it acts                                        | What it takes | Examples                       |
|----------|-----------------------------------------------------|---------------|--------------------------------|
| observer | after the call: records something about the result | a logger      | counts or shape of the output  |
| around   | both sides of the call                              | a logger      | timing, entry and exit markers |

Each category gets its own module under `decorators/`, and one that grows
large enough can become a subfolder. A decorator is given its logger when the
function is decorated and only logs: it never sets up output, so it stays
silent until the program configures output, like any library code. None are
built yet.

### Principles carried through

1. Generic utilities, domain knowledge on the objects.
2. Route vs render stays split (handlers route, formatters render).
3. Customization is data, not conditionals (schemas and the file-format menu
   are data-driven; the format menu is curated and closed).
4. Decorators are explicit, grouped by when they act (observer, around), and
   never set up output.
5. Configure once, use anywhere.

---

## Part 2: User guide

### Import

```python
from mapcreator import log
```

### Quick start (a script)

For a quick script or notebook, configure once at the top and log:

```python
from mapcreator import log

logger = log.configure("myanalysis")      # console output
logger.section("Load map")
logger.info("size=%dx%d", width, height, depth=1)
```

`configure` returns the logger, so a script needs nothing else. This prints to
the console only; no file is written. To also keep a log file, give it a
folder:

```python
logger = log.configure("myanalysis", log_dir="logs")
```

That writes `logs/myanalysis.log` as well. Repeated runs append to the same
file.

### A pipeline

In a real pipeline, call `configure` once at the entry point. It owns where
output goes; every logger under that name then shares it. Modules and
functions just ask for a logger by name:

```python
from mapcreator import log

logger = log.getLogger(__name__)    # module level, e.g. "mapcreator.extract.masks"

def trace_rivers(masks):
    rlog = log.getLogger("mapcreator.extract.rivers")    # a function-specific name
    rlog.section("Trace rivers")
    rlog.success("rivers traced", depth=1)

def main():
    log.configure(
        "mapcreator.extract",
        level=log.INFO,
        log_dir=cfg.log_dir,
        filename="extract_run",
        file_format="json",
    )
    trace_rivers(masks)
```

Because `mapcreator.extract.rivers` is under `mapcreator.extract`, it routes to the configured
handlers and inherits the level, with no per-function setup. `getLogger`
returns the same logger for the same name every time, so calling it inside a
function costs nothing.

### The methods

```python
logger.section("Terrain")            # INFO, top-level heading
logger.process_step("rivers")        # INFO, sub-heading (depth defaults to 1)
logger.info("read %d rows", n)       # INFO, %-style args like stdlib
logger.success("done")               # INFO, completion marker
logger.debug("cache hit")            # DEBUG
logger.setting_config("seed=42")     # DEBUG, a config record
logger.warn("slow convergence")      # WARNING  (warning is an alias)
logger.error("carving failed")       # ERROR

try:
    ...
except Exception:
    logger.exception("step blew up")  # ERROR + traceback
```

Indent nested output with `depth`:

```python
logger.section("Extract")            # depth 0
logger.process_step("rivers", depth=1)
logger.info("found 12 channels", depth=2)
```

`depth` affects console and flat output only; the JSON record stays flat.

### What goes at which level

The level is the only switch: `-v` (or `run.VERBOSE: true`) turns on DEBUG.
Code never checks a `verbose` flag before logging; it calls the method for
the level it means and lets the logger filter.

| Level | Use for | Examples |
|-------|---------|----------|
| `section`, `process_step` | where the run is | "Extracting vectors", "Building class rasters" |
| `info`, `success` | milestones and results a user wants every run | a file written, a stage done, the input chosen |
| `setting_config` | a setting the code is running with | thresholds, kernel sizes, the resolved ExtractConfig |
| `debug` | why, and with what values | counts kept and dropped, the mapping used, the file read, the branch taken |
| `warn` | something is off but the run continues | a class name with no id, an empty frame |
| `error` / `exception` | the run can't continue | |

Conventions for `debug`:

- **One line, `key=value`**: `assemble_polygons: parity=even shells=212 kept=190 too_few_points=22`.
- **Summaries, not floods.** Count per-contour or per-pixel events and log
  the totals once; never one line per item in a loop over geometry or pixels.
- **Cheap to skip.** The logger skips a call below its level before
  formatting, but an argument built before the call (an f-string over a big
  array) is still computed. Keep debug arguments to counts and small values.
- **Not for pictures.** Logging never opens a window or a plot. Images for
  checking a stage are written to files under their own setting (for
  example `sketch.SAVE_STEPS`), separate from the level.

### `configure` options

Call once, at the entry point.

| Argument      | Default  | Meaning                                              |
|---------------|----------|------------------------------------------------------|
| `name`        | required | logger tree to configure                             |
| `level`       | `INFO`   | severity threshold (`log.DEBUG` / `INFO` / `WARN` / `ERROR`) |
| `console`     | `True`   | attach a colored console handler                     |
| `log_dir`     | `None`   | if set, write a file here (directory created)        |
| `filename`    | `None`   | file name; defaults to `<name>.log`; `.log` appended if missing |
| `file_format` | `"json"` | `"json"` (structured) or `"flat"` (human text)       |
| `schema`      | default  | override the JSON field set                          |
| `include`     | `()`     | other logger names that share this setup (same handlers, file, level), e.g. `["__main__"]` |

At least one output is required: `console=False` with no `log_dir` raises
`ValueError`, since messages would have nowhere to go.

`include` is for loggers outside the `name` family. The common case is a
module run with `python -m`: there `getLogger(__name__)` returns `"__main__"`,
which is not under `name`, so its messages would go nowhere. Passing
`include=["__main__"]` gives it the same output. A later `configure` call
replaces the setup of every logger it names.

### Python warnings

`configure` also routes Python warnings (`warnings.warn`, including the ones
pandas and numpy raise) into the same console and file output, always on. They
come through as `msg_typ` `warn`: the yellow `[warn]` tag on the console and in
flat files, and `"msg_typ": "warn"` with `"logger": "py.warnings"` in JSON.

Console and flat print the full Python warning, the same text Python would
print, so the location is visible without the JSON fields:

```
2026-10-07 20:22:57 [warn]           rivers.py:7: RuntimeWarning: invalid value encountered in divide
                                       np.array([0.0]) / np.array([0.0])
```

The JSON `message` is just `<Category>: <text>`, for example
`RuntimeWarning: invalid value encountered in divide`. In JSON, `module` and
`line_no` name the code that triggered the warning (for library warnings
raised with `stacklevel`, that is usually your calling line); `func_name` is
`null`, because Python warnings don't carry it.

This adds to Python's normal behavior; it never hides a warning:

- `console=True`: the warning shows once, through our console (and goes to the
  file if there is one).
- `console=False` with a `log_dir`: the warning goes to the file, and Python
  also prints it to the terminal as usual.
- If the `level` keeps a warning off our console (for example
  `level=log.ERROR`), Python still prints it.

Warnings are process-wide, so if you configure more than one logger tree, the
last `configure` call is the one that receives them.

### Uncaught exceptions

`configure` also installs a `sys.excepthook`, so a crash that nothing caught is
logged before the program exits, always on. The record is `msg_typ` `error`
with the message `Uncaught <Type>: <text>` followed by the full traceback (in
the JSON `message`, and hung under the message in flat files). `module`,
`line_no` and `func_name` name the line that raised.

- The program still exits with status 1, as it would without logging.
- With `console=True`, the traceback prints once, through our console. With
  `console=False`, Python's normal traceback still prints to the terminal as
  well as going to the log file.
- Ctrl+C (`KeyboardInterrupt`) is not logged; it behaves as usual.
- Like warnings, this is process-wide: the last `configure` call receives
  uncaught exceptions.
- Only the main thread is covered. An exception that kills a worker thread is
  not logged.

### File formats

- `json`: one JSON object per line. Best for machine reading and `jq`.
  Fields: exactly the schema's, by default `time`, `logger`, `msg_typ`,
  `module`, `line_no`, `func_name`, `message`. No other keys are added. When a
  record has a traceback, it is appended to `message` after a newline.
- `flat`: `2026-10-07 09:15:02 [info]           read 12,345 rows`, messages
  aligned to one column and indented by depth; continuation lines (tracebacks)
  hang under the message.
  Best for a human skimming a file.

Console output is always the colored human line.

### Custom schema (advanced)

Pass a `schema` (an ordered dict of field name to `FieldSpec`) to `configure` to
change the JSON shape. Specs read a `LogRecord` attribute (`RECORD`) or a fixed
value (`CONST`), with an optional `transform`. See `schemas/default.py` for the
default and the `FieldSpec` form.

### Gotchas

- Call `configure` once, at the entry point. Configuring inside a function that
  runs more than once is the thing the "configure once" rule exists to avoid.
- A logger from `getLogger` alone prints nothing. Even a quick script needs
  one `configure` call.
- With no `log_dir`, output is console only and is gone when the terminal is.
- Anything logged before `configure` runs is dropped (the base logger only has
  a `NullHandler` until then). In a run, that is config resolution and choosing
  the world; `PipelineConfig.build` logs the files read and the resolved config
  at DEBUG once logging is up. Buffering early records is in [TODOS.md](../../TODOS.md#log).

---

## Part 3: Technical notes

Details for anyone changing the code. The module docstrings stay short and
point here.

### `core.py`

- **`_STACKLEVEL = 3`.** Python's logging records the file, line and function
  of the code that logged. Our methods add two frames in between (`_emit`, and
  the method you called, such as `section`), so `stacklevel=3` tells logging to
  skip them and record your line. `warning` is assigned as `warning = warn`
  rather than wrapping `warn`, so it adds no extra frame and the count holds.
- **Why a `LoggerAdapter`.** `_SemanticLogger` wraps a normal stdlib `Logger`
  instead of subclassing it. `logging.getLogger` keeps returning real loggers
  from the shared registry, so nothing about names, levels or propagation
  changes; we only add methods on top.
- **`configure` validates the file format first**, before removing any
  handlers, so a typo fails without leaving the logger half set up.
- **`configure` closes the handlers it removes.** Removing a `FileHandler`
  from a logger does not close its file; `close()` does.
- **`propagate = False`** on the configured logger stops records from also
  reaching the root logger, whose default handler would print a second plain
  copy.

### `_hooks.py`

- **Why not stdlib `logging.captureWarnings`.** It formats the warning into one
  string and logs it from inside the `warnings` module, so the record's
  `module` and `line_no` point at `warnings.py`. We replace
  `warnings.showwarning` with our own function and build the record from the
  warning's own file and line, so they point at the code that warned
  (respecting `stacklevel`, which is how pandas and numpy point warnings at the
  caller). `func_name` is `null`, because warnings don't carry it.
- **Two versions of the warning text.** The record's `message` is
  `"<Category>: <text>"` for JSON, where the location is already in the
  fields. The record also carries `human_text`, the full text Python itself
  would print (path, line, category, text and the source line), which the
  console and flat formats show instead.
- **`showwarning(..., file=stream)` is passed through.** A caller that names a
  stream explicitly gets the previous behavior; we don't redirect it.
- **The hook is re-installed on every `configure()`.** Something like
  `warnings.catch_warnings()` can put the previous `showwarning` back when it
  exits, so each `configure()` checks and hooks again if needed.
- **Handlers are shared, not copied.** The `py.warnings` logger is given the
  same handler objects as the configured logger, so each file is opened once.
  When a later `configure()` moves warnings elsewhere, the old handlers are
  detached but not closed here; the logger that created them closes them.
- **Crashes are attributed to the raising frame.** `_excepthook` takes
  `module`, `line_no` and `func_name` from the innermost traceback frame, not
  from the hook. The record is logged under the configured logger's name,
  because nothing tells us which module's logger "owns" an uncaught error.
- **Ctrl+C is not a crash.** `KeyboardInterrupt` goes straight to the previous
  hook, unlogged.
- **Python's own printing is kept, not replaced.** For both warnings and
  crashes, the previous hook (Python's printing) still runs unless our console
  handler actually showed the message. That avoids printing it twice with
  `console=True`, keeps the usual terminal output with `console=False`, and
  covers the case where the level keeps it off our console, so nothing is ever
  lost.
- **Last `configure()` wins.** There is one `warnings.showwarning` and one
  `sys.excepthook` per process, so the most recent `configure()` receives both.

### `_types.py`

- **One table for type, level and color.** `TYPES` maps each `msg_typ` to its
  level (read by the logger methods) and its console color (read by
  `ColorFormatter`), so those facts live in one place. Unknown types fall back
  to INFO and no color.
- **`TAG_WIDTH`** is computed from the table, so adding a longer type name
  widens the tag column in both the console and flat formats automatically.

### `formatters/`

- **Color is a formatter concern, not a handler one** (see Route vs render in
  Part 1). `ColorFormatter` pairs with a stdlib `StreamHandler`.
- **`_layout.human_line` is shared by console and flat**, so the two layouts
  cannot drift apart. The console uses it with no lead; the flat format puts a
  timestamp in front.
- **JSON emits exactly the schema's fields.** A field a record doesn't have
  becomes `null` rather than raising, so a stray stdlib call without our extra
  fields degrades instead of crashing the run. A traceback is appended to
  `message` instead of being written to an extra key.
- **The flat format ignores the schema on purpose.** "Flat" means one fixed
  human layout; a different set of fields belongs in JSON. `PlainFormatter`
  still accepts a `schema` argument so `configure` can build every file
  formatter the same way, but it does not use it.

### `schemas/`

- **Two sources.** `RECORD` reads an attribute of the stdlib `LogRecord`: the
  ones Python fills in (`created`, `name`, `module`, `lineno`, `funcName`), the
  ones we attach (`msg_typ`, `depth`), and `message`, which `JSONFormatter` sets
  at format time. `CONST` emits a fixed value; the default schema doesn't use
  it, but a custom schema can add a constant field without a code change.
- **`FieldSpec` is deliberately minimal** (source, what to read, optional
  transform). It can grow by adding options to `FieldSpec`, such as per-field
  formatting or redaction, without changing how schemas are written.
- **`depth` is left out of the default schema** because it only affects
  indentation; uncomment its row to include it.

### `decorators/`

- **One module per category**, added when the first decorator in that
  category is built. The package is empty for now; see Part 1, "Decorators".

Open work: [TODOS.md, log](../../TODOS.md#log).
