"""log: a semantic logging layer built on top of stdlib logging.

Public surface:
    log.getLogger(name)      -> semantic logger (use anywhere)
    log.configure(name, ...) -> wire output once at the entry point
    log.DEBUG / INFO / WARN / ERROR

Subpackages:
    log.formatters  JSONFormatter (json files), PlainFormatter (flat files),
                    ColorFormatter (console)
    log.schemas     DEFAULT_SCHEMA and the field->spec form
    log.decorators  observer and around decorators (planned)

This module is the public surface: it re-exports the names above, so users
write:
    from mapcreator import log
"""

from .core import getLogger, configure, DEBUG, INFO, WARN, ERROR
from .schemas import DEFAULT_SCHEMA

__all__ = [
    "getLogger", "configure",
    "DEBUG", "INFO", "WARN", "ERROR", "DEFAULT_SCHEMA",
]