"""
Sketch preprocessing on a small synthetic drawing: step images go to a
folder (no windows), named by step.

tests/test_preprocess.py
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from mapcreator.config.models import ExtractConfig
from mapcreator.extract.sketch.preprocess import process_image, save_step, step_filename


def drawing(path: Path) -> Path:
    """A grey-paper sketch: one dark closed outline (an island) with a little noise."""
    img = np.full((120, 120), 225, dtype=np.uint8)
    cv2.circle(img, (60, 60), 35, 40, 2)
    img[5, 5] = 200                                  # keep it from reading as binary
    cv2.imwrite(str(path), img)
    return path


def test_step_filename():
    assert step_filename("04 - Threshold (pre-invert)") == "04_threshold_pre_invert.png"
    assert step_filename("10d - Final Land (computed)") == "10d_final_land_computed.png"


def test_save_step_without_folder_writes_nothing(tmp_path):
    assert save_step("01 - Grayscale", np.zeros((4, 4), np.uint8), None) is None
    assert not any(tmp_path.iterdir())


def test_process_image_writes_step_images(tmp_path):
    steps = tmp_path / "steps"
    land, _ = process_image(drawing(tmp_path / "sketch.png"), steps_dir=steps, output_file=False)
    names = sorted(p.name for p in steps.iterdir())
    assert "00_source.png" in names and "01_grayscale.png" in names and "10d_final_land_computed.png" in names
    assert land[60, 60] and not land[2, 2]           # inside the circle is land, the corner is ocean


def test_process_image_without_steps_dir_writes_nothing(tmp_path):
    src = drawing(tmp_path / "sketch.png")
    process_image(src, output_file=False)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["sketch.png"]


def test_steps_dir_follows_save_steps(tmp_path):
    cfg = ExtractConfig(image=tmp_path / "baseland_1.jpg", out_dir=tmp_path / "generated")
    assert cfg.steps_dir() is None
    cfg.save_steps = True
    assert cfg.steps_dir() == tmp_path / "generated" / "extract-sketch" / "steps" / "baseland_1"
