"""
Tests for mapcreator.utils.errors.fail: it logs at ERROR, raises the requested
exception (chained when a cause is given), and the log record points at the
line that called fail(), for both a mapcreator.log logger and a plain stdlib
logger.

tests/test_errors.py
"""

from __future__ import annotations

import inspect
import logging

import pytest
from mapcreator import log
from mapcreator.utils.errors import fail


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def capture() -> _Capture:
    handler = _Capture()
    base = logging.getLogger("mapcreator.tests.errors")
    base.setLevel(logging.DEBUG)
    base.propagate = False
    base.addHandler(handler)
    yield handler
    base.removeHandler(handler)


@pytest.mark.parametrize("make", [
    lambda: log.getLogger("mapcreator.tests.errors"),     # mapcreator.log semantic logger
    lambda: logging.getLogger("mapcreator.tests.errors"),  # plain stdlib logger
], ids=["semantic", "stdlib"])
def test_record_points_at_caller(capture: _Capture, make) -> None:
    logger = make()
    with pytest.raises(ValueError, match="boom"):
        call_line = inspect.currentframe().f_lineno + 1
        fail(logger, "boom")
    (record,) = capture.records
    assert record.levelno == logging.ERROR
    assert record.pathname == __file__
    assert record.funcName == "test_record_points_at_caller"
    assert record.lineno == call_line


def test_exception_type_and_cause(capture: _Capture) -> None:
    logger = log.getLogger("mapcreator.tests.errors")
    cause = OSError("disk")
    with pytest.raises(FileNotFoundError, match="missing") as exc:
        fail(logger, "missing", FileNotFoundError, cause=cause)
    assert exc.value.__cause__ is cause


def test_default_is_value_error(capture: _Capture) -> None:
    with pytest.raises(ValueError):
        fail(log.getLogger("mapcreator.tests.errors"), "bad")
