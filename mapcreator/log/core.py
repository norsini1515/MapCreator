"""The main logging module: how you get a logger, and how you choose where
its messages go.

Two functions do almost everything:

    logger = log.getLogger("mapcreator.terrain") # in any file, as often as you like
    log.configure("mapcreator", log_dir="logs")  # once, when the program starts

getLogger gives you a logger to write messages with. On its own it prints
nothing, so library code can log freely without deciding where output goes.

configure decides where messages go: the console, a log file (JSON or plain
text), or both. Call it once at the start of a program. Every logger whose
name starts with that name ("mapcreator.terrain", "mapcreator.extract", ...) then uses
the same setup. It also catches Python warnings (from pandas, numpy, ...)
and crashes (errors nothing caught), and writes them to the same log.

Writing messages. Instead of choosing a level, you call the method that says
what kind of message it is:

    logger.section("Terrain")            a heading
    logger.process_step("rivers")        a sub-heading
    logger.info("read 1,000 rows")       a normal message
    logger.success("done")               something finished
    logger.debug(...)                    detail, hidden unless level=DEBUG
    logger.setting_config(...)           a setting being used, also DEBUG
    logger.warn(...), logger.error(...)  problems

Each method has a fixed level behind it (the table is in _types.py), and
the message type travels with the message, so the console and files can
color and tag it. logger.exception(...) is error() plus the traceback.

All of this sits on top of Python's standard logging module, not beside
it, so anything you know about `logging` still applies.

Design notes: log_readme.md, "Technical notes".
"""

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from . import _hooks
from ._types import DEBUG, INFO, WARN, ERROR, level_of
from .schemas import DEFAULT_SCHEMA, FieldSpec
from .formatters import JSONFormatter, ColorFormatter, PlainFormatter


# The file formats configure() accepts, and the formatter class for each.
# It is a fixed list on purpose, so log files look the same everywhere.
# To add a format, add one line here.
_FILE_FORMATTERS: dict[str, type[JSONFormatter] | type[PlainFormatter]] = {
    "json": JSONFormatter,
    "flat": PlainFormatter,
}


def _make_file_formatter(fmt: str, schema: dict[str, FieldSpec]) -> logging.Formatter:
    """Build the file formatter for `fmt` ("json" or "flat"). An unknown
    format raises ValueError listing the valid options."""
    try:
        return _FILE_FORMATTERS[fmt](schema)
    except KeyError:
        valid = ", ".join(sorted(_FILE_FORMATTERS))
        raise ValueError(
            f"unknown format {fmt!r}; valid options: {valid}"
        ) from None


class _SemanticLogger(logging.LoggerAdapter):
    """The logger you get from getLogger and configure.

    It is a thin wrapper around a normal Python logger that adds our message
    methods (section, process_step, success, ...). The Python logger
    underneath is the real one, so names, levels and handlers all work the
    usual way. Every method below goes through _emit, which tags the
    message with its type and depth and logs it at that type's level.
    """

    # So the log shows the line in *your* code that logged, not a line in
    # this file. Python's logging counts back that many frames to find the
    # caller: _emit (1), the method you called, e.g. section (2), then your
    # code (3).
    _STACKLEVEL = 3

    # Every message method has the same shape:
    #     method(message, *args, depth=<int>, **kw)
    # *args fill %-placeholders in the message, the same as standard
    # logging: logger.info("read %d rows", n). depth only indents the line
    # in the console and flat files. It must be passed by name
    # (depth=2), so it can never be mistaken for one of the *args.
    def _emit(self, msg_typ: str, message: str, *args: object,
              depth: int = 0, **kwargs: Any) -> None:
        """Log `message` at msg_typ's level, tagged with msg_typ and depth."""
        level = level_of(msg_typ)
        # Skip the work entirely if this level is switched off.
        if not self.logger.isEnabledFor(level):
            return
        # Keep anything the caller passed in extra=, and add our two tags.
        extra = {**(kwargs.pop("extra", None) or {}),
                 "msg_typ": msg_typ, "depth": depth}
        kwargs.setdefault("stacklevel", self._STACKLEVEL)
        self.logger.log(level, message, *args, extra=extra, **kwargs)

    # --- INFO level ------------------------------------------------------
    def section(self, message: str, *args: object, depth: int = 0, **kw: object) -> None:
        """Top-level heading (INFO)."""
        self._emit("section", message, *args, depth=depth, **kw)

    def process_step(self, message: str, *args: object, depth: int = 1, **kw: object) -> None:
        """Sub-heading (INFO); defaults to depth 1, one level under section."""
        self._emit("process_step", message, *args, depth=depth, **kw)

    def info(self, message: str, *args: object, depth: int = 0, **kw: object) -> None:
        """Normal message (INFO)."""
        self._emit("info", message, *args, depth=depth, **kw)

    def success(self, message: str, *args: object, depth: int = 0, **kw: object) -> None:
        """Completion marker (INFO)."""
        self._emit("success", message, *args, depth=depth, **kw)

    # --- DEBUG level -----------------------------------------------------
    def debug(self, message: str, *args: object, depth: int = 0, **kw: object) -> None:
        """Debug detail (DEBUG)."""
        self._emit("debug", message, *args, depth=depth, **kw)

    def setting_config(self, message: str, *args: object, depth: int = 0, **kw: object) -> None:
        """A configuration or setting record (DEBUG)."""
        self._emit("setting_config", message, *args, depth=depth, **kw)

    # --- WARNING and ERROR -----------------------------------------------
    def warn(self, message: str, *args: object, depth: int = 0, **kw: object) -> None:
        """Warning (WARNING). `warning` is an alias."""
        self._emit("warn", message, *args, depth=depth, **kw)

    def error(self, message: str, *args: object, depth: int = 0, **kw: object) -> None:
        """Error (ERROR). Pass exc_info=True to attach the active traceback."""
        self._emit("error", message, *args, depth=depth, **kw)

    # --- Standard logging spellings --------------------------------------
    # `warning` is simply another name for `warn` (not a wrapper around it),
    # so the frame count above still holds and the log still points at
    # your line.
    warning = warn  # pyright: ignore[reportAssignmentType]

    def exception(self, message: str, *args: object, depth: int = 0,
                  exc_info: bool | BaseException = True, **kw: object) -> None:
        """Log at ERROR with the current exception's traceback attached."""
        self._emit("error", message, *args, depth=depth,
                   exc_info=exc_info, **kw)


def getLogger(name: str) -> _SemanticLogger:
    """Get the logger called `name`, creating it the first time.

    Call it at the top of any module, as often as you like; the same name
    always gives the same logger. Dotted names form a family: "mapcreator.extract"
    is a child of "mapcreator", so configuring "mapcreator" covers it too. getLogger
    never sets up output, so a module that only calls getLogger stays
    silent until the program's entry point calls configure().
    """
    base = logging.getLogger(name)
    if not base.handlers:
        # A do-nothing handler keeps an unconfigured logger quiet.
        # Without it, Python prints its warnings and errors to the terminal
        # on its own.
        base.addHandler(logging.NullHandler())
    return _SemanticLogger(base, {})


def attach_handlers(base: logging.Logger, handlers: list[logging.Handler],
                    level: int) -> None:
    """Make `handlers` the only output of `base`, at `level`.

    Starts clean: removes whatever is attached (including the do-nothing
    handler from getLogger, or the setup from an earlier configure call).
    close() releases any open log file; removing a handler alone doesn't.
    Then stops messages at `base` instead of also passing them up to Python's
    root logger, which would print a second, plain copy to the console.
    """
    for h in list(base.handlers):
        base.removeHandler(h)
        h.close()
    base.setLevel(level)
    for h in handlers:
        base.addHandler(h)
    base.propagate = False


def configure(
    name: str,
    level: int = INFO,
    console: bool = True,
    log_dir: Path | str | None = None,
    filename: str | None = None,
    file_format: str = "json",
    schema: dict[str, FieldSpec] | None = None,
    include: Iterable[str] = (),
) -> _SemanticLogger:
    """Set up where the `name` logger and all its children send messages.

    Call it once, at the start of the program (under __main__). It is safe
    to call again: a second call replaces the first setup rather than
    doubling the output.

    console=True prints colored lines to the terminal. log_dir writes a log
    file there, named <filename>.log (default <name>.log; the folder is
    created if needed), in the chosen file_format: "json" (one record per
    line, fields set by `schema`) or "flat" (readable text). Each run adds
    to the end of the file. Files are closed automatically when the program
    exits. At least one of the two is required: console=False with no
    log_dir raises ValueError.

    It also sends Python warnings (including pandas and numpy warnings) and
    crashes (uncaught exceptions) to the same places; see _hooks.py. Python
    still prints them as usual unless console=True already showed them.
    There is one of each hook per program, so if configure() runs for more
    than one logger name, the last call gets them.

    include lists other logger names that should share this setup: the same
    handlers, file and level. Use it for loggers outside the `name` family,
    for example "__main__" when a module runs with `python -m`, where
    getLogger(__name__) gives "__main__" and would otherwise print nothing.
    """
    # Check the arguments first, so a mistake fails right away instead of
    # leaving the logger half set up.
    if not console and log_dir is None:
        raise ValueError(
            "configure() needs somewhere to send messages: "
            "console=True, a log_dir, or both"
        )
    schema = schema if schema is not None else DEFAULT_SCHEMA
    if log_dir is not None:
        file_formatter = _make_file_formatter(file_format, schema)

    base = logging.getLogger(name)
    handlers: list[logging.Handler] = []

    if console:
        sh = logging.StreamHandler()
        sh.setFormatter(ColorFormatter())
        handlers.append(sh)

    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        if filename is None:
            filename = f"{name}.log"
        elif not filename.endswith(".log"):
            filename += ".log"

        fh = logging.FileHandler(log_dir / filename)
        fh.setFormatter(file_formatter)
        handlers.append(fh)

    # Every logger in the setup gets the same handler objects, so they share
    # one console stream and one open file.
    for logger_name in dict.fromkeys([name, *include]):
        attach_handlers(logging.getLogger(logger_name), handlers, level)

    _hooks.route_warnings(list(base.handlers), level, console)
    _hooks.route_uncaught(base, console)

    return _SemanticLogger(base, {})


__all__ = [
    "getLogger", "configure",
    "DEBUG", "INFO", "WARN", "ERROR",
]
