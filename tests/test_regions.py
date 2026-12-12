"""
Region parity (land from a line drawing) and finding the gaps that let the
open water in.

tests/test_regions.py
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from mapcreator.extract.sketch.preprocess import process_image, report_leaks
from mapcreator.extract.sketch.regions import (
    ChannelJoin,
    adjacent_regions,
    find_leaks,
    label_regions,
    land_from_lines,
)


def rings() -> np.ndarray:
    """Coast (r=80), a lake in it (r=40), an islet in the lake (r=15): 1px lines."""
    img = np.zeros((200, 200), np.uint8)
    for r in (80, 40, 15):
        cv2.circle(img, (100, 100), r, 1, 1)
    return img > 0


def test_parity_alternates_across_lines():
    land, depth = land_from_lines(rings(), reach=2)
    assert not land[5, 5]             # open water
    assert land[100, 40]              # land
    assert not land[100, 70]          # lake
    assert land[100, 100]             # islet in the lake
    assert depth[5, 5] == 0 and depth[100, 70] == 2 and depth[100, 100] == 3


def test_lines_split_between_their_regions():
    land, _ = land_from_lines(rings(), reach=2)
    coast_top = 100 - 80
    assert land[coast_top + 1, 100] and not land[coast_top - 1, 100]


def test_adjacency_across_a_1px_line():
    labels, count = label_regions(rings())
    assert count == 4
    assert len(adjacent_regions(labels, reach=2)) == 3    # water|land, land|lake, lake|islet


def test_gap_floods_the_land_and_is_found():
    drawing = rings()
    drawing[16:25, 95:106] = False                         # cut the coast at the top
    land, _ = land_from_lines(drawing, reach=2)
    assert not land[100, 40]                               # the continent reads as water
    leaks = find_leaks(drawing, (40, 100))
    assert len(leaks) == 1
    assert abs(leaks[0].x - 100) <= 6 and abs(leaks[0].y - 20) <= 6


def test_no_leak_when_the_point_is_land_or_a_lake():
    drawing = rings()
    land, _ = land_from_lines(drawing, reach=2)
    assert report_leaks(drawing, land, (40, 100)) == []    # land: nothing to report
    assert report_leaks(drawing, land, (70, 100)) == []    # a lake: water, but nothing leaks in
    assert find_leaks(drawing, (70, 100)) == []


def test_process_image_keeps_lakes_and_reports_a_gap(tmp_path: Path):
    img = np.full((220, 220), 225, np.uint8)
    cv2.circle(img, (110, 110), 85, 30, 2)                 # coast
    cv2.circle(img, (110, 110), 35, 30, 2)                 # lake
    img[5, 5] = 200
    path = tmp_path / "sketch.png"
    cv2.imwrite(str(path), img)
    land, _ = process_image(path, output_file=False)
    assert land[110, 50] and not land[110, 110]            # land, and the lake is water

    cv2.line(img, (100, 25), (120, 25), 225, 9)            # erase a stretch of the coast
    cv2.imwrite(str(path), img)
    steps = tmp_path / "steps"
    land, _ = process_image(path, output_file=False, land_point=(50, 110), steps_dir=steps)
    assert not land[110, 50]
    assert any(p.name.startswith("leak_1_") for p in steps.iterdir())


def ravine(pinched: bool = True, lake: bool = False) -> np.ndarray:
    """
    An island (coast: square, ~5px line) with a long thin ravine cut in from its
    top edge. When pinched, the ravine's two sides meet at the coast, so the
    drawing closes its mouth. With `lake`, also a wide lake inside the island.
    """
    img = np.zeros((240, 240), np.uint8)
    cv2.rectangle(img, (40, 40), (200, 200), 1, 3)
    if pinched:
        cv2.line(img, (110, 40), (105, 60), 1, 3)   # two sides converge to one point on the coast
        cv2.line(img, (110, 40), (122, 60), 1, 3)
    else:
        cv2.line(img, (105, 40), (105, 60), 1, 3)
        cv2.line(img, (122, 40), (122, 60), 1, 3)
        img[37:44, 107:121] = 0                      # open mouth
    cv2.line(img, (105, 60), (105, 150), 1, 3)
    cv2.line(img, (122, 60), (122, 150), 1, 3)
    cv2.line(img, (105, 150), (122, 150), 1, 3)
    if lake:
        cv2.circle(img, (170, 170), 20, 1, 3)
    return img > 0


def test_pinched_ravine_is_a_lake_without_joining():
    _, depth = land_from_lines(ravine(), reach=7)
    assert depth[100, 113] == 2


def test_join_channels_opens_a_pinched_ravine(monkeypatch):
    from mapcreator.extract.sketch import regions

    said: list[str] = []
    monkeypatch.setattr(regions.logger, "info", lambda msg, *a, **k: said.append(str(msg)))
    land, depth = land_from_lines(ravine(), reach=7, channels=ChannelJoin(max_width=30, max_gap=40))
    assert depth[100, 113] == 0 and not land[100, 113]
    assert land[150, 60]                                  # the island is still land
    assert any(m.startswith("Joined a channel") for m in said)


def test_join_channels_leaves_wide_lakes_and_respects_limits():
    land, depth = land_from_lines(ravine(lake=True), reach=7, channels=ChannelJoin(max_width=30, max_gap=40))
    assert depth[170, 170] == 2                          # lake: too wide to be a channel
    _, depth = land_from_lines(ravine(), reach=7, channels=ChannelJoin(max_width=5, max_gap=40))
    assert depth[100, 113] == 2                          # ravine wider than max_width
    _, depth = land_from_lines(ravine(), reach=7, channels=ChannelJoin(max_width=30, max_gap=2))
    assert depth[100, 113] == 2                          # mouth farther than max_gap


def test_open_ravine_needs_no_join():
    _, depth = land_from_lines(ravine(pinched=False), reach=7)
    assert depth[100, 113] == 0


def test_short_round_lakes_are_not_channels():
    """A small lake right by the coast: narrow and near, but not long."""
    img = np.zeros((240, 240), np.uint8)
    cv2.rectangle(img, (40, 40), (200, 200), 1, 3)
    cv2.circle(img, (120, 52), 9, 1, 2)              # tiny lake touching the coast line
    barrier = img > 0
    _, before = land_from_lines(barrier, reach=7)
    lake = (52, 120)
    assert before[lake] == 2
    _, depth = land_from_lines(barrier, reach=7, channels=ChannelJoin(max_width=30, max_gap=40))
    assert depth[lake] == 2
    _, depth = land_from_lines(barrier, reach=7, channels=ChannelJoin(max_gap=40, min_length_ratio=0.5))
    assert depth[lake] == 0                          # joined once length doesn't matter


def test_old_step_images_are_cleared(tmp_path):
    from mapcreator.extract.sketch.preprocess import clear_steps

    (tmp_path / "10b_flooded_ocean_128.png").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("keep")
    assert clear_steps(tmp_path) == 1
    assert [p.name for p in tmp_path.iterdir()] == ["notes.txt"]
    assert clear_steps(None) == 0
