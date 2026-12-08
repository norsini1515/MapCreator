"""Shared test helpers."""

from __future__ import annotations

from pathlib import Path

import pytest


def write_yaml(directory: Path, name: str, content: str) -> Path:
    """Write a YAML file into `directory` and return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(content, encoding="utf-8")
    return path


@pytest.fixture
def yaml_writer():
    return write_yaml
