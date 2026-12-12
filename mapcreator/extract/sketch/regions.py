"""
Land and water from a line drawing, by region parity.

The lines of a sketch cut the paper into regions. The region(s) touching the
image border are open water. Crossing one line from there gets you to land,
crossing another to a lake, another to an islet in that lake, and so on:

    depth 0  open water        depth 2  lake
    depth 1  land              depth 3  islet in a lake

so a region is land when its depth (lines crossed from the open water) is odd.
Line pixels go to whichever region is nearest, splitting each line down the
middle.

find_leaks() explains the most common failure: a gap in a coastline lets the
open water into the land, so the whole continent reads as water and only its
closed rings (islands, lakes) read as land.

mapcreator.extract.sketch.regions
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from mapcreator import log

logger = log.getLogger(__name__)

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))   # right, down and both diagonals; pairs are symmetric


def label_regions(barrier: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Label the regions between the lines: (labels, count). Labels run 1..count;
    line pixels are 0. Regions connect only through side neighbours, so a
    diagonal 1px line still separates them.
    """
    count, labels = cv2.connectedComponents((~barrier).astype(np.uint8), connectivity=4)
    return labels, count - 1


def border_regions(labels: np.ndarray) -> set[int]:
    """Labels of the regions that touch the image border (open water)."""
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    return set(np.unique(edge).tolist()) - {0}


def adjacent_regions(labels: np.ndarray, reach: int) -> set[tuple[int, int]]:
    """
    Pairs of regions separated by a single line: two different regions within
    `reach` pixels of each other along a row, column or diagonal. `reach`
    should be the line width plus one.
    """
    h, w = labels.shape
    n = int(labels.max()) + 1
    codes: list[np.ndarray] = []
    for dy, dx in DIRECTIONS:
        for step in range(1, reach + 1):
            oy, ox = dy * step, dx * step
            a = labels[max(0, -oy):h - max(0, oy), max(0, -ox):w - max(0, ox)]
            b = labels[max(0, oy):h + min(0, oy), max(0, ox):w + min(0, ox)]
            pair = (a > 0) & (b > 0) & (a != b)
            if pair.any():
                lo = np.minimum(a[pair], b[pair]).astype(np.int64)
                hi = np.maximum(a[pair], b[pair]).astype(np.int64)
                codes.append(np.unique(lo * n + hi))
    if not codes:
        return set()
    return {(int(c // n), int(c % n)) for c in np.unique(np.concatenate(codes))}


def region_depths(labels: np.ndarray, count: int, reach: int) -> np.ndarray:
    """
    Each region's depth: the fewest lines crossed to reach it from the open
    water (index 0 unused). Regions no path reaches get depth 0 (water).
    """
    neighbours: dict[int, list[int]] = {i: [] for i in range(1, count + 1)}
    for a, b in adjacent_regions(labels, reach):
        neighbours[a].append(b)
        neighbours[b].append(a)

    depth = np.full(count + 1, -1, dtype=np.int64)
    queue: deque[int] = deque()
    for r in border_regions(labels):
        depth[r] = 0
        queue.append(r)
    while queue:
        r = queue.popleft()
        for nb in neighbours[r]:
            if depth[nb] < 0:
                depth[nb] = depth[r] + 1
                queue.append(nb)

    unreached = int((depth[1:] < 0).sum())
    if unreached:
        logger.debug(f"{unreached} region(s) not reachable across lines; treated as water")
    depth[depth < 0] = 0
    depth[0] = 0
    return depth


def depth_image(labels: np.ndarray, depths: np.ndarray) -> np.ndarray:
    """Each pixel's region depth, line pixels taking their nearest region's."""
    lines = labels == 0
    if lines.all():
        return np.zeros(labels.shape, dtype=np.int64)
    nearest = ndimage.distance_transform_edt(lines, return_distances=False, return_indices=True)
    filled = labels[nearest[0], nearest[1]]
    return depths[filled]


def land_from_lines(barrier: np.ndarray, reach: int) -> tuple[np.ndarray, np.ndarray]:
    """
    The land mask from a line drawing (True: land), and each pixel's depth.
    Land is every region an odd number of lines in from the open water.
    """
    labels, count = label_regions(barrier)
    if count == 0:
        return np.zeros(barrier.shape, bool), np.zeros(barrier.shape, np.int64)
    depths = region_depths(labels, count, reach)
    per_pixel = depth_image(labels, depths)
    by_depth = np.bincount(depths[1:], minlength=1).tolist()
    logger.debug(f"Regions: {count}, by depth {by_depth} (depth 0 open water, 1 land, 2 lakes, 3 islets, ...)")
    return per_pixel % 2 == 1, per_pixel


# -- leaks -----------------------------------------------------------------------

@dataclass(frozen=True)
class Leak:
    """A gap in the lines that lets the open water in: where, and about how wide (pixels)."""
    x: int
    y: int
    width: float


def nearest_free(barrier: np.ndarray, x: int, y: int) -> tuple[int, int]:
    """(row, col) of the free pixel nearest (x, y)."""
    if not barrier[y, x]:
        return y, x
    nearest = ndimage.distance_transform_edt(barrier, return_distances=False, return_indices=True)
    return int(nearest[0][y, x]), int(nearest[1][y, x])


def reaches_border(free: np.ndarray, point: tuple[int, int]) -> tuple[bool, np.ndarray, set[int]]:
    """Whether `point` (row, col) is connected to the border through `free`; also the labels and border labels."""
    _, labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    border = border_regions(labels)
    return labels[point] in border, labels, border


def find_leaks(barrier: np.ndarray, inside: tuple[int, int], *, max_leaks: int = 5) -> list[Leak]:
    """
    Where the open water gets in to `inside` (x, y), a point that should be
    land. For each leak: find the narrowest point on the widest route from the
    border to `inside`, record it, seal it, and look again. Empty if `inside`
    isn't reachable from the border (nothing leaks).
    """
    h, w = barrier.shape
    x, y = int(np.clip(inside[0], 0, w - 1)), int(np.clip(inside[1], 0, h - 1))
    sealed = barrier.copy()
    point = nearest_free(sealed, x, y)
    leaks: list[Leak] = []

    for _ in range(max_leaks):
        clearance = cv2.distanceTransform((~sealed).astype(np.uint8), cv2.DIST_L2, 5)
        if not reaches_border(clearance > 0, point)[0]:
            break
        lo, hi = 0.5, float(clearance.max()) + 1
        for _ in range(24):                          # the widest clearance that still connects
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if reaches_border(clearance >= mid, point)[0] else (lo, mid)

        _, labels_hi, border_hi = reaches_border(clearance >= hi, point)
        inner = labels_hi == labels_hi[point]
        outer = np.isin(labels_hi, list(border_hi))
        band = (clearance >= lo) & (clearance < hi)
        k = np.ones((5, 5), np.uint8)
        gap = band & (cv2.dilate(inner.astype(np.uint8), k) > 0) & (cv2.dilate(outer.astype(np.uint8), k) > 0)
        if not gap.any():
            break
        count, blobs, stats, centroids = cv2.connectedComponentsWithStats(gap.astype(np.uint8), connectivity=8)
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        gx, gy = (int(round(v)) for v in centroids[biggest])
        leaks.append(Leak(gx, gy, round(2 * lo, 1)))
        cv2.circle(sealed.view(np.uint8), (gx, gy), int(np.ceil(lo)) + 3, 1, -1)
    return leaks


def leak_crop(gray: np.ndarray, leak: Leak, *, half: int = 60, scale: int = 3) -> np.ndarray:
    """A zoomed crop of the sketch around a leak, with the spot circled in red."""
    h, w = gray.shape
    y0, y1 = max(0, leak.y - half), min(h, leak.y + half)
    x0, x1 = max(0, leak.x - half), min(w, leak.x + half)
    crop = cv2.cvtColor(gray[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
    cv2.circle(crop, (leak.x - x0, leak.y - y0), max(8, int(leak.width)), (0, 0, 255), 2)
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
