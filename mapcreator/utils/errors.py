"""
Log an error, then raise it: one call in place of the logger.error(msg);
raise X(msg) pair. The message is logged at ERROR on the caller's logger, so it
reaches the console and the run log (when one is open) even if a caller catches
and re-raises, and the logger name records which module failed.

    from mapcreator.utils.errors import fail
    fail(logger, f"'{key}' is not a usable world name.")
    fail(logger, msg, FileNotFoundError)
    fail(logger, msg, ValueError, cause=exc)      # raise ... from exc

mapcreator.utils.errors
"""

from __future__ import annotations

import logging
from typing import NoReturn


def fail(
    logger: logging.Logger | logging.LoggerAdapter,
    msg: str,
    exc: type[Exception] = ValueError,
    *,
    cause: BaseException | None = None,
) -> NoReturn:
    """Log `msg` at ERROR on `logger`, then raise `exc(msg)` (chained from `cause` if given)."""
    # Point the record at the line that called fail(), not at this function.
    # A mapcreator.log logger counts _STACKLEVEL frames back to the caller (its
    # _emit and the method called, then the caller); fail() adds one more frame.
    # A plain stdlib logger needs 2: this function, then its caller.
    stacklevel = getattr(logger, "_STACKLEVEL", 1) + 1
    logger.error(msg, stacklevel=stacklevel)
    if cause is None:
        raise exc(msg)
    raise exc(msg) from cause
