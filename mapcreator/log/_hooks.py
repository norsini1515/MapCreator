"""Send Python warnings and crashes into the log.

configure() calls the two functions here so that, once a program has set up
logging:

  * warnings (warnings.warn, including the ones pandas and numpy raise) are
    logged as msg_typ="warn", pointing at the line of your code that caused
    them, instead of only being printed to the terminal; and
  * an uncaught exception (a crash) is logged as msg_typ="error" with its
    full traceback before the program exits.

This adds to Python's normal behavior rather than replacing it: unless our
console output already showed a warning or crash, Python still prints it as
usual.

Both work by swapping in our own version of a Python-wide hook
(warnings.showwarning and sys.excepthook). There is only one of each per
program, so the most recent configure() call is the one that receives
warnings and crashes.

Design notes: log_readme.md, "Technical notes".
"""

import logging
import sys
import traceback
import warnings
from collections.abc import Callable
from types import TracebackType
from typing import TextIO

from ._types import ERROR, WARN

# Warnings are logged under this name (the same one Python's own warning
# logging uses).
_WARNINGS_LOGGER = "py.warnings"

# The showwarning we replaced (Python's own printing), and whether the latest
# configure() has a console handler showing warnings instead.
_original_showwarning: Callable[..., None] = warnings.showwarning
_warn_console: bool = False


def _showwarning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    file: TextIO | None = None,
    line: str | None = None,
) -> None:
    """Our replacement for warnings.showwarning: log the warning, pointing at
    the line that caused it, as msg_typ="warn". Python still prints it as
    usual unless our console just showed it."""
    if file is not None:
        # The caller asked for a specific stream, so don't redirect it.
        _original_showwarning(message, category, filename, lineno, file, line)
        return
    wl = logging.getLogger(_WARNINGS_LOGGER)
    logged = wl.isEnabledFor(WARN)
    if logged:
        _log_warning(wl, message, category, filename, lineno, line)
    if not (logged and _warn_console):
        _original_showwarning(message, category, filename, lineno, file, line)


def _log_warning(wl: logging.Logger, message: Warning | str,
                 category: type[Warning], filename: str, lineno: int,
                 line: str | None) -> None:
    """Log one warning on `wl`, attributed to the line that caused it."""
    human_text = warnings.formatwarning(
        message, category, filename, lineno, line
    ).rstrip()
    record = wl.makeRecord(
        wl.name, WARN, filename, lineno,
        f"{category.__name__}: {message}", (), None,
        func=None,
        extra={"msg_typ": "warn", "depth": 0, "human_text": human_text},
    )
    wl.handle(record)


def route_warnings(handlers: list[logging.Handler], level: int,
                   console: bool) -> None:
    """Send Python warnings to `handlers`, the ones configure() just built."""
    global _original_showwarning, _warn_console
    # Hook (again) if needed; catch_warnings() can undo an earlier hook.
    if warnings.showwarning is not _showwarning:
        _original_showwarning = warnings.showwarning
        warnings.showwarning = _showwarning
    _warn_console = console

    wl = logging.getLogger(_WARNINGS_LOGGER)
    # Detach the previous configure()'s handlers (its logger closes them).
    for h in list(wl.handlers):
        wl.removeHandler(h)
    for h in handlers:
        wl.addHandler(h)
    wl.setLevel(level)
    wl.propagate = False


# Set by the latest configure(): the logger that receives crashes, whether it
# prints to the console, and the excepthook we replaced.
_crash_logger: logging.Logger | None = None
_crash_console: bool = False
_original_excepthook: Callable[..., None] = sys.excepthook


def _excepthook(
    exc_type: type[BaseException],
    exc_value: BaseException,
    exc_tb: TracebackType | None,
) -> None:
    """Our replacement for sys.excepthook: log a crash with its traceback,
    pointing at the line that raised. Python still exits with status 1
    afterwards. Ctrl+C is passed through unlogged."""
    if _crash_logger is None or issubclass(exc_type, KeyboardInterrupt):
        _original_excepthook(exc_type, exc_value, exc_tb)
        return

    frames = traceback.extract_tb(exc_tb)
    if frames:
        where = frames[-1]
        pathname, lineno, func = where.filename, where.lineno or 0, where.name
    else:
        pathname, lineno, func = "(unknown file)", 0, None

    logged = _crash_logger.isEnabledFor(ERROR)
    if logged:
        record = _crash_logger.makeRecord(
            _crash_logger.name, ERROR, pathname, lineno,
            "Uncaught %s: %s", (exc_type.__name__, exc_value),
            (exc_type, exc_value, exc_tb),
            func=func, extra={"msg_typ": "error", "depth": 0},
        )
        _crash_logger.handle(record)

    # Unless our console handler just showed it, let Python print it too.
    if not (logged and _crash_console):
        _original_excepthook(exc_type, exc_value, exc_tb)


def route_uncaught(base: logging.Logger, console: bool) -> None:
    """Send crashes to `base`, the logger configure() just set up."""
    global _crash_logger, _crash_console, _original_excepthook
    if sys.excepthook is not _excepthook:
        _original_excepthook = sys.excepthook
        sys.excepthook = _excepthook
    _crash_logger = base
    _crash_console = console
