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

join_channels() handles ravines and fjords whose mouth is pinched shut in the
drawing (their two lines run into the coast at one point): a long, thin water
region whose end reaches the open water along a short stretch of line is
joined to the open water, and a channel is cut along that stretch.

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


def region_graph(labels: np.ndarray, count: int, reach: int) -> dict[int, list[int]]:
    """Each region's neighbours across one line."""
    neighbours: dict[int, list[int]] = {i: [] for i in range(1, count + 1)}
    for a, b in adjacent_regions(labels, reach):
        neighbours[a].append(b)
        neighbours[b].append(a)
    return neighbours


def depths_from(neighbours: dict[int, list[int]], count: int, sources: set[int]) -> np.ndarray:
    """
    Each region's depth: the fewest lines crossed from any of `sources` (the
    open water). Index 0 is unused; regions no path reaches get depth 0.
    """
    depth = np.full(count + 1, -1, dtype=np.int64)
    queue: deque[int] = deque()
    for r in sources:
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


def region_depths(labels: np.ndarray, count: int, reach: int) -> np.ndarray:
    """Each region's depth: the fewest lines crossed from the regions touching the border."""
    return depths_from(region_graph(labels, count, reach), count, border_regions(labels))


def depth_image(labels: np.ndarray, depths: np.ndarray) -> np.ndarray:
    """Each pixel's region depth, line pixels taking their nearest region's."""
    lines = labels == 0
    if lines.all():
        return np.zeros(labels.shape, dtype=np.int64)
    nearest = ndimage.distance_transform_edt(lines, return_distances=False, return_indices=True)
    filled = labels[nearest[0], nearest[1]]
    return depths[filled]


def land_from_lines(
    barrier: np.ndarray,
    reach: int,
    channels: ChannelJoin | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    The land mask from a line drawing (True: land), and each pixel's depth.
    Land is every region an odd number of lines in from the open water.
    With `channels`, pinched-shut ravines are joined to the open water first.
    """
    labels, count = label_regions(barrier)
    if count == 0:
        return np.zeros(barrier.shape, bool), np.zeros(barrier.shape, np.int64)
    neighbours = region_graph(labels, count, reach)
    open_water = border_regions(labels)
    depths = depths_from(neighbours, count, open_water)
    cuts = np.zeros(barrier.shape, bool)
    if channels is not None:
        joined, cuts = join_channels(labels, depths, channels, neighbours)
        if joined:
            depths = depths_from(neighbours, count, open_water | joined)
    per_pixel = depth_image(labels, depths)
    per_pixel[cuts] = 0
    by_depth = np.bincount(depths[1:], minlength=1).tolist()
    logger.debug(f"Regions: {count}, by depth {by_depth} (depth 0 open water, 1 land, 2 lakes, 3 islets, ...)")
    return per_pixel % 2 == 1, per_pixel


# -- channels --------------------------------------------------------------------

@dataclass(frozen=True)
class ChannelJoin:
    """
    When to join a water region to the open water (sketch.JOIN_CHANNELS):
    max_width: regions no wider than this (pixels) count as channels.
    max_gap:   join when the channel's end reaches the open water along at
               most this many pixels of line.
    min_length_ratio: a channel is at least this many times as long as it is
               wide; shorter, rounder regions are small lakes and stay.
    """
    max_width: int = 30
    max_gap: int = 40
    min_length_ratio: float = 4.0
    min_width: int = 4      # narrower regions are slivers between doubled pen lines, not channels


def region_widths(labels: np.ndarray, count: int) -> np.ndarray:
    """Each region's width: twice its largest distance from a line (index 0 unused)."""
    clearance = cv2.distanceTransform((labels > 0).astype(np.uint8), cv2.DIST_L2, 5)
    widths = np.zeros(count + 1)
    widths[1:] = 2 * np.asarray(ndimage.maximum(clearance, labels, index=np.arange(1, count + 1)))
    return widths


def line_path(lines: np.ndarray, starts: np.ndarray, goals: np.ndarray, max_steps: int) -> list[tuple[int, int]]:
    """
    The shortest walk along line pixels (8-connected) from any of `starts` to
    any of `goals`, at most `max_steps` long, as (row, col) pixels; [] if none.
    """
    h, w = lines.shape
    came: dict[tuple[int, int], tuple[int, int] | None] = {}
    queue: deque[tuple[tuple[int, int], int]] = deque()
    for rc in zip(*np.nonzero(starts & lines)):
        p = (int(rc[0]), int(rc[1]))
        came[p] = None
        queue.append((p, 0))
    while queue:
        (r, c), steps = queue.popleft()
        if goals[r, c]:
            path = [(r, c)]
            while came[path[-1]] is not None:
                path.append(came[path[-1]])
            return path
        if steps >= max_steps:
            continue
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if (dr or dc) and 0 <= rr < h and 0 <= cc < w and lines[rr, cc] and (rr, cc) not in came:
                    came[(rr, cc)] = (r, c)
                    queue.append(((rr, cc), steps + 1))
    return []


def join_channels(
    labels: np.ndarray,
    depths: np.ndarray,
    rule: ChannelJoin,
    neighbours: dict[int, list[int]],
) -> tuple[set[int], np.ndarray]:
    """
    Water regions (even depth, inside land) that are channels: no wider than
    rule.max_width, with an end that reaches the open water along at most
    rule.max_gap pixels of line. A channel is the region plus its chambers
    (same_water: stray lines inside a ravine split it into pieces), and the
    whole channel must be at least rule.min_length_ratio times as long (across
    its bounding box) as it is wide. Returns the regions to treat as open water
    and the line pixels to cut (a 3px channel along each walk). Each join is
    logged with where it happened.
    """
    count = int(labels.max())
    widths = region_widths(labels, count)
    lines = labels == 0
    open_mask = np.isin(labels, np.flatnonzero(depths == 0)) & (labels > 0)
    k3 = np.ones((3, 3), np.uint8)
    near_open = lines & (cv2.dilate(open_mask.astype(np.uint8), k3) > 0)
    boxes = ndimage.find_objects(labels)
    h, w = labels.shape
    pad = rule.max_gap + 2

    joined: set[int] = set()
    cuts = np.zeros(labels.shape, bool)
    for region in range(1, count + 1):
        if (region in joined or depths[region] < 2 or depths[region] % 2 or boxes[region - 1] is None
                or not rule.min_width <= widths[region] <= rule.max_width):
            continue
        channel = same_water({region}, neighbours, depths)
        width = float(widths[list(channel)].max())
        if width > rule.max_width or channel_length(channel, boxes) < rule.min_length_ratio * width:
            continue
        ys, xs = boxes[region - 1]
        y0, y1, x0, x1 = max(0, ys.start - pad), min(h, ys.stop + pad), max(0, xs.start - pad), min(w, xs.stop + pad)
        window = labels[y0:y1, x0:x1]
        ring = cv2.dilate((window == region).astype(np.uint8), k3) > 0
        path = line_path(lines[y0:y1, x0:x1], ring, near_open[y0:y1, x0:x1], rule.max_gap)
        if not path:
            continue
        joined |= channel
        for r, c in path:
            cuts[max(0, y0 + r - 1):y0 + r + 2, max(0, x0 + c - 1):x0 + c + 2] = True
        mouth_r, mouth_c = path[0]
        logger.info(
            f"Joined a channel ({width:.0f}px wide, {len(channel)} piece(s)) to the open water at "
            f"x={x0 + mouth_c}, y={y0 + mouth_r} across {len(path) - 1}px of line"
        )
    return joined, cuts


def channel_length(regions: set[int], boxes: list[tuple[slice, slice] | None]) -> float:
    """The diagonal of the bounding box around all of `regions` (pixels)."""
    spans = [boxes[r - 1] for r in regions if boxes[r - 1] is not None]
    y0 = min(ys.start for ys, _ in spans)
    y1 = max(ys.stop for ys, _ in spans)
    x0 = min(xs.start for _, xs in spans)
    x1 = max(xs.stop for _, xs in spans)
    return float(np.hypot(y1 - y0, x1 - x0))


def same_water(seeds: set[int], neighbours: dict[int, list[int]], depths: np.ndarray) -> set[int]:
    """
    The seeds plus every water region reachable from them through neighbours
    at the same depth: the chambers of one channel, split by stray lines inside
    it. Joining only one chamber would flip the others to land.
    """
    group = set(seeds)
    queue = deque(seeds)
    while queue:
        region = queue.popleft()
        for nb in neighbours[region]:
            if nb not in group and depths[nb] == depths[region]:
                group.add(nb)
                queue.append(nb)
    return group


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
