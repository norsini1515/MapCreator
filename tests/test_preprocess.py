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
    from mapcreator.config.models import SketchOutputs
    outputs = SketchOutputs(
        outline=tmp_path / "o.png", land_mask=tmp_path / "l.png",
        even_vectors=tmp_path / "e.geojson", odd_vectors=tmp_path / "d.geojson",
        steps=tmp_path / "steps" / "baseland_1",
        labeled_vectors_dir=tmp_path, labeled_vectors_name="{schema}.geojson",
        class_raster_dir=tmp_path, class_raster_name="{schema}_class.tif",
    )
    cfg = ExtractConfig(image=tmp_path / "baseland_1.jpg", outputs=outputs)
    assert cfg.steps_dir() is None
    cfg.save_steps = True
    assert cfg.steps_dir() == tmp_path / "steps" / "baseland_1"
    assert ExtractConfig(save_steps=True).steps_dir() is None      # no outputs: nothing written


def test_remove_small_objects_keeps_exactly_min_size():
    """Components of min_size pixels stay; smaller ones go (the old min_size meaning)."""
    from mapcreator.extract.sketch.preprocess import remove_small_objects_bool

    mask = np.zeros((20, 20), dtype=bool)
    mask[1, 1:6] = True          # 5 pixels
    mask[10, 1:5] = True         # 4 pixels
    out = remove_small_objects_bool(mask, 5)
    assert out[1, 1:6].all() and not out[10, 1:5].any()


def test_remove_small_objects_without_scikit_image(monkeypatch):
    """The OpenCV fallback keeps the same components."""
    import sys
    from mapcreator.extract.sketch.preprocess import remove_small_objects_bool

    monkeypatch.setitem(sys.modules, "skimage", None)      # import fails
    mask = np.zeros((20, 20), dtype=bool)
    mask[1, 1:6] = True
    mask[10, 1:5] = True
    out = remove_small_objects_bool(mask, 5)
    assert out[1, 1:6].all() and not out[10, 1:5].any()


def test_read_outline_accepts_either_polarity(tmp_path):
    import cv2
    import numpy as np
    from mapcreator.extract.sketch.preprocess import read_outline

    lines = np.zeros((50, 60), np.uint8)
    cv2.circle(lines, (30, 25), 15, 255, 1)
    cv2.imwrite(str(tmp_path / "white.png"), lines)
    cv2.imwrite(str(tmp_path / "black.png"), 255 - lines)
    a = read_outline(tmp_path / "white.png", (50, 60))
    b = read_outline(tmp_path / "black.png", (50, 60))
    assert (a == (lines > 0)).all() and (b == a).all()


def test_read_outline_must_match_the_sketch_size(tmp_path):
    import cv2
    import numpy as np
    import pytest
    from mapcreator.extract.sketch.preprocess import read_outline

    cv2.imwrite(str(tmp_path / "o.png"), np.zeros((50, 60), np.uint8))
    with pytest.raises(ValueError, match="original size"):
        read_outline(tmp_path / "o.png", (100, 120))
