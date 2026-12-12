"""
Small image operations kept for later stages (painting regions, masks).

mapcreator.utils.image_ops
"""

from __future__ import annotations

import cv2
import numpy as np


def flood_fill(image: np.ndarray, seed: tuple[int, int] = (0, 0), value: int = 0) -> np.ndarray:
    """
    A copy of `image` (uint8, one band) with the region connected to `seed`
    (x, y) set to `value`: every pixel reachable from the seed through pixels
    of the seed's value, side or corner neighbours alike, changes. For a
    water mask with the seed in the ocean, value 0 removes the ocean and
    leaves the lakes.
    """
    filled = np.ascontiguousarray(image, dtype=np.uint8).copy()
    h, w = filled.shape
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(filled, mask, seedPoint=seed, newVal=int(value), flags=8)
    return filled


def invert(image: np.ndarray) -> np.ndarray:
    """A uint8 image with dark and light swapped (255 - value)."""
    return (255 - np.asarray(image, dtype=np.uint8)).astype(np.uint8)
