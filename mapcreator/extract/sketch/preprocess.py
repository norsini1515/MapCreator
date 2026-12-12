"""Image preprocessing and centerline tracing utilities.

Overview
--------
This module converts hand‑drawn or scanned raster maps into:

- a clean 1‑pixel centerline outline (`outline_u8`: 0/255), and
- a filled land mask (`land_mask`: boolean),

using a configurable image-processing pipeline. The pipeline is designed for
noisy pencil/pen sketches and supports both automatic (Otsu) and manual
thresholding, optional polarity inversion, topology cleanup, skeletonization,
and robust land/ocean filling via flood‑fill from image borders.

Design and assumptions
----------------------
- Input is grayscale or color raster that can be converted to grayscale.
- Foreground “strokes” represent coastline outlines; interior spaces are land.
- Polarity may need inversion (e.g., pencil lines dark on light paper).
- Filled land is derived from the final barrier (outline) by flood‑fill.
- Boolean semantics: True/255 = foreground; False/0 = background.

Detailed pipeline
-----------------
1. Read grayscale; optionally apply Gaussian blur (odd kernel ≥3).
2. Adjust contrast (`alpha`) to emphasize strokes when needed.
3. Threshold:
     - Otsu (`threshold_mode='otsu'`) with optional `threshold_offset`.
     - Manual (`threshold_mode='manual'`, `manual_threshold=<0..255>`).
4. Optional invert of stroke polarity (`invert_lines=True`).
5. Topology cleanup:
     - Pre‑dilation to seal hairline gaps (`pre_dilate_ksize`, `pre_dilate_iter`).
     - Morphological closing (`close_ksize`).
     - Small object removal (`min_stroke_pixels`).
6. Skeletonization to 1‑px centerline:
     - Prefer `skimage.morphology.skeletonize`.
     - Fallback: `cv2.ximgproc.thinning` (opencv‑contrib).
7. Optional connectivity improvement:
     - Bridge nearby endpoints within radius (`bridge_endpoints_radius`),
         using SciPy `cKDTree` or a naive O(N²) fallback.
     - Prune short spurs (`prune_spurs`, `spur_iterations`).
8. Filling:
     - Dilate outline to seal micro‑gaps (`fill_dilate_ksize`, `fill_dilate_iter`).
     - Region parity (regions.py): regions touching the border are open water;
       each line crossed flips water and land, so lakes stay water and islets
       in lakes are land.
     - With `land_point`, a point that should be land is checked; if it is
       water, the gaps letting the open water in are found and logged.

Key functions
-------------
- `trace_centerline_from_file(img_path, ...)`:
    Extracts the 1‑px centerline from a drawn raster and returns
    `(outline_u8, skeleton_bool)`.
- `fill_outline_mask(skel, ...)`:
    Produces a boolean land mask from a 1‑px outline skeleton.
- `process_image(src_path, out_path=None, ...)`:
    High‑level entry:
    - detects already‑binary inputs and short‑circuits to land mask,
    - runs the extraction + fill pipeline,
    - optionally writes outline and filled PNGs.

Parameters and tuning tips
--------------------------
- `contrast`: >1 boosts stroke visibility; 1 leaves unchanged.
- `threshold_mode` / `manual_threshold` / `threshold_offset`:
    control binarization; use offset when Otsu is slightly off.
- `invert_lines`: set True for dark strokes on light backgrounds.
- `gaussian_blur_ksize`: light denoising (odd ≥3) for pencil noise.
- `pre_dilate_ksize`, `pre_dilate_iter`: seal micro‑gaps before closing.
- `close_ksize`: close small breaks; too large can over‑merge features.
- `min_stroke_pixels`: drop specks; tune to remove scanning dust.
- `bridge_endpoints_radius`, `bridge_max_links`: connect close gaps in skeleton.
- `prune_spurs`, `spur_iterations`: remove tiny dangling branches/tears.
- `fill_dilate_ksize`, `fill_dilate_iter`: improve barrier tightness before fill.

Outputs
-------
- Outline: uint8 image (0 background, 255 foreground).
- Skeleton: boolean mask (True foreground).
- Filled land: boolean mask (True land).
- When `out_path` is provided:
    - outline is written to `out_path`,
    - filled land is written to `out_path.stem + '_filled.png'`.

Optional dependencies and fallbacks
-----------------------------------
- scikit‑image: morphology operations + skeletonization.
- OpenCV contrib (`cv2.ximgproc`): thinning fallback for skeletonization.
- SciPy: `cKDTree` for efficient endpoint bridging.
These fall back to core OpenCV implementations when missing. SciPy itself is
required (region parity splits lines between regions with it).

Debugging and reproducibility
-----------------------------
- `steps_dir=<folder>` writes each intermediate step as a PNG there
    (`save_step`), named by step: 01_grayscale.png, 04_threshold_pre_invert.png,
    ... A run sets it from `sketch.SAVE_STEPS` (to generated/extract-sketch/steps/).
    Nothing opens a window; the tuner app will replace these images.
- Each step's parameters and a one-line summary are logged at DEBUG.
- The fast path (`is_binary_image`) bypasses the pipeline for already binary
    inputs (white land, black ocean), preserving original data.

Failure modes and remedies
--------------------------
- Ocean leaks into land: increase `fill_dilate_ksize`/`iter`, or closing size.
- Gaps in outline: increase pre‑dilation/closing; consider bridging endpoints.
- Over‑merged features: reduce closing/dilation sizes; lower contrast.
- Excess speck noise: raise `min_stroke_pixels`; apply Gaussian blur.

Example
-------
        from pathlib import Path
        from mapcreator.extract.sketch.preprocess import process_image

        land_mask, filled_path = process_image(
                src_path=Path(".../my_scan.jpg"),
                out_path=Path(".../outline.png"),
                invert_lines=True,
                threshold_mode="otsu",
                steps_dir=Path(".../steps"),   # or None: no step images
        )

Tune parameters (thresholding, dilation/closing, spur pruning, bridging) to
match the characteristics of the input drawing and desired fidelity.
"""

import inspect
import re
import cv2
import numpy as np
from pathlib import Path
from typing import Any

from mapcreator import log
from mapcreator.utils.errors import fail
from mapcreator.extract.sketch.regions import ChannelJoin, Leak, find_leaks, land_from_lines, leak_crop
from mapcreator.extract.sketch.image_utils import write_image, to_u8_for_display, u8_to_bool, bool_to_u8, is_binary_image

logger = log.getLogger(__name__)

def step_filename(title: str) -> str:
    """A step image's file name from its title: '04 - Threshold (pre-invert)' -> '04_threshold_pre_invert.png'."""
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") + ".png"


def save_step(title: str, img: np.ndarray, steps_dir: Path | None) -> Path | None:
    """
    Write one preprocessing step's image to `steps_dir` (original size, PNG).
    Does nothing when steps_dir is None. These images are for checking what
    the tuning parameters produce; the tuner app will replace them.
    """
    if steps_dir is None:
        return None
    disp = to_u8_for_display(img)
    if disp is None:
        return None
    path = steps_dir / step_filename(title)
    write_image(path, disp, log=False)
    logger.debug(f"Step image: {path.name}")
    return path


def clear_steps(steps_dir: Path | None) -> int:
    """
    Delete the step images (*.png) a previous run left in `steps_dir`, so a
    run's steps never mix with older ones. Other files and folders are kept.
    Returns how many images were removed; does nothing when steps_dir is None.
    """
    if steps_dir is None or not steps_dir.is_dir():
        return 0
    old = [p for p in steps_dir.glob("*.png") if p.is_file()]
    for p in old:
        p.unlink()
    if old:
        logger.debug(f"Cleared {len(old)} step image(s) from the last run: {steps_dir}")
    return len(old)


def read_outline(path: Path, shape: tuple[int, int]) -> np.ndarray:
    """
    Read a hand-fixed outline (True: line). Accepts what the pipeline writes
    (white lines on black) and the reverse (black lines on white): lines are
    whichever color covers less of the image. Any grey from a soft brush counts
    as line past the midpoint. Fails when its size differs from the sketch's
    (`shape`, rows x cols), since the outline must line up pixel for pixel.
    """
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        fail(logger, f"Could not read the edited outline: {path}", FileNotFoundError)
    if img.shape != tuple(shape):
        fail(logger, (
            f"The edited outline is {img.shape[1]}x{img.shape[0]} but the sketch is {shape[1]}x{shape[0]}: {path}. "
            "Edit the outline at its original size, or delete it (or run with --trace) to trace the sketch again."
        ), ValueError)
    white = img > 127
    lines = white if white.mean() <= 0.5 else ~white
    if lines is not white:
        logger.debug("Edited outline has dark lines on light; reading the dark pixels as lines")
    logger.debug(f"Edited outline: {int(lines.sum())} line pixels")
    return lines


def remove_small_objects_bool(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Remove connected components with fewer than `min_size` pixels from a boolean mask.

    Uses scikit-image when it is installed, else OpenCV connected components.
    scikit-image 0.26 replaced `min_size` (removes < n) with `max_size`
    (removes <= n); both are called so that components of exactly `min_size`
    pixels are kept.

    Note: scikit-image's default connectivity is 1 (4-neighbours) and the
    OpenCV fallback uses 8; see TODOS.md (extract).
    """
    keep_from = int(min_size)
    try:
        from skimage import morphology
    except ImportError:
        morphology = None

    if morphology is not None:
        params = inspect.signature(morphology.remove_small_objects).parameters
        if "max_size" in params:
            return morphology.remove_small_objects(mask, max_size=keep_from - 1)
        return morphology.remove_small_objects(mask, min_size=keep_from)

    u8 = (mask.astype(np.uint8) * 255)
    num, labels, stats, _ = cv2.connectedComponentsWithStats((u8 > 0).astype(np.uint8), connectivity=8)
    keep = np.zeros_like(u8, dtype=np.uint8)
    for i in range(1, num):  # 0 is background
        if stats[i, cv2.CC_STAT_AREA] >= keep_from:
            keep[labels == i] = 255
    return keep > 0

def closing_bool(mask: np.ndarray, ksize: int) -> np.ndarray:
    try:
        import importlib
        morph = importlib.import_module("skimage.morphology")
        # Try to construct a rectangular footprint compatible with different skimage versions
        try:
            fp = morph.footprint_rectangle((ksize, ksize))  # skimage >= 0.23
        except Exception as e:
            fp = morph.square(int(ksize))                      # fallback
            logger.error(f"Using square footprint for closing due to error: {e}")
        return morph.closing(mask, fp)
    except Exception:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (int(ksize), int(ksize)))
        return cv2.morphologyEx(bool_to_u8(mask), cv2.MORPH_CLOSE, k) > 0

def skeletonize_bool(mask: np.ndarray) -> np.ndarray:
    """Skeletonize a boolean mask to 1px lines.
    Prefers skimage.morphology.skeletonize, falls back to cv2.ximgproc.thinning if available.
    """
    try:
        import importlib
        morph = importlib.import_module("skimage.morphology")
        return morph.skeletonize(mask)
    except Exception:
        # Fallback: OpenCV's ximgproc (requires opencv-contrib)
        try:
            ximg = cv2.ximgproc  # type: ignore[attr-defined]
        except Exception:
            raise ImportError(
                "Skeletonization requires scikit-image or opencv-contrib. Install 'scikit-image' or 'opencv-contrib-python'."
            )
        thin = ximg.thinning((bool_to_u8(mask)))
        return thin > 0

def find_endpoints_u8(skel_u8: np.ndarray) -> np.ndarray:
    """Return a uint8 mask of endpoints in a 1px skeleton (8-neighborhood).
    Endpoint has exactly 1 neighbor: 10 (self) + 1 = 11 in the weighted sum trick.
    """
    k = np.array([[1,1,1],[1,10,1],[1,1,1]], dtype=np.uint8)
    nb = cv2.filter2D((skel_u8 > 0).astype(np.uint8), -1, k)
    return ((nb == 11) & (skel_u8 > 0)).astype(np.uint8)

def bridge_endpoints(skel: np.ndarray, radius: int = 4, max_links_per_node: int = 1) -> np.ndarray:
    """Greedily connect nearby skeleton endpoints with 1px lines.
    - radius: maximum pixel distance to connect
    - max_links_per_node: how many connections each endpoint may create
    Returns a boolean skeleton with added links.
    """
    if radius <= 0:
        return skel
    u8 = (skel.astype(np.uint8) * 255)
    ep_mask = find_endpoints_u8(u8)
    ys, xs = np.where(ep_mask > 0)
    if len(xs) < 2:
        return skel

    pts = np.column_stack([xs, ys]).astype(np.int32)
    used = np.zeros(len(pts), dtype=np.int32)

    # Try KDTree for speed; fall back to naive O(N^2).
    try:
        from scipy.spatial import cKDTree  # type: ignore
        tree = cKDTree(pts)
        for i, p in enumerate(pts):
            if used[i] >= max_links_per_node:
                continue
            idxs = tree.query_ball_point(p, r=float(radius))
            idxs = [j for j in idxs if j != i and used[j] < max_links_per_node]
            if not idxs:
                continue
            d2 = ((pts[idxs] - p)**2).sum(axis=1)
            j = idxs[int(np.argmin(d2))]
            cv2.line(u8, tuple(p), tuple(pts[j]), 255, 1, lineType=cv2.LINE_8)
            used[i] += 1
            used[j] += 1
    except Exception:
        # Naive fallback
        for i in range(len(pts)):
            if used[i] >= max_links_per_node:
                continue
            best_j = -1
            best_d2 = radius*radius + 1
            for j in range(len(pts)):
                if j == i or used[j] >= max_links_per_node:
                    continue
                dx = pts[j,0]-pts[i,0]; dy = pts[j,1]-pts[i,1]
                d2 = dx*dx + dy*dy
                if d2 <= radius*radius and d2 < best_d2:
                    best_d2 = d2; best_j = j
            if best_j >= 0:
                cv2.line(u8, tuple(pts[i]), tuple(pts[best_j]), 255, 1, lineType=cv2.LINE_8)
                used[i] += 1; used[best_j] += 1

    return u8 > 0

def fill_land_from_outline(
    outline_bool: np.ndarray,
    *,
    dilate_ksize: int = 3,
    dilate_iter: int = 1,
    steps_dir: Path | None = None,
    channels: ChannelJoin | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    From a 1px outline (True == line), the land mask (True == land), by region
    parity (see regions.py): the regions touching the border are open water,
    and each line crossed from there flips water and land, so lakes stay water
    and islets in lakes are land.

    Steps:
      - optionally dilate the outline to seal micro-gaps (the barrier)
      - label the regions between the lines and count lines crossed to each
      - with `channels`, join pinched-shut ravines to the open water
      - land = regions an odd number of lines in; lines split down the middle

    Returns (barrier, depth per pixel, land).
    """
    barrier = outline_bool
    width = 1
    if dilate_ksize and dilate_iter and dilate_ksize >= 2 and dilate_iter > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (int(dilate_ksize), int(dilate_ksize)))
        barrier = cv2.dilate(bool_to_u8(barrier), k, iterations=int(dilate_iter)) > 0
        width = 1 + (int(dilate_ksize) - 1) * int(dilate_iter)
    save_step("10a - Barrier For Fill (after dilation)", barrier, steps_dir)

    land, depth = land_from_lines(barrier, reach=width + 1, channels=channels)
    save_step("10b - Regions by depth", depth_preview(depth), steps_dir)
    save_step("10c - Land Mask (filled)", land, steps_dir)
    return barrier, depth, land


def depth_preview(depth: np.ndarray) -> np.ndarray:
    """A greyscale view of region depth: open water black, then lighter with each line crossed."""
    return np.clip(depth * 60, 0, 255).astype(np.uint8)


def trace_centerline_from_file(
    img_path: Path,
    *,
    contrast: float = 2.0,
    invert_lines: bool = True,
    gaussian_blur_ksize: int = 3,
    close_ksize: int = 3,
    min_stroke_pixels: int = 16,
    prune_spurs: bool = True,
    spur_iterations: int = 6,
    threshold_mode: str = "otsu",            # 'otsu' | 'manual'
    manual_threshold: int | None = None,      # used when threshold_mode='manual'
    threshold_offset: int = 0,                # add/subtract from Otsu when mode='otsu'
    pre_dilate_ksize: int = 0,                # 0=disable; try 3
    pre_dilate_iter: int = 0,                 # 0=disable; try 1
    bridge_endpoints_radius: int = 0,         # 0=disable; try 4-6
    bridge_max_links: int = 1,
    steps_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a 1px centerline outline from a hand-drawn raster and return the image data.
    Parameters
    ----------
    img_path : Path
        Path to input image file.
    contrast : float
        Contrast scaling factor (alpha) for cv2.convertScaleAbs.
        Set to 1 to leave unchanged.
    invert_lines : bool
        If True, invert binary image after thresholding (typical for pencil drawings).
    gaussian_blur_ksize : int
        Kernel size for optional Gaussian blur (must be odd and >=3). Set to 0 to skip.
    close_ksize : int
        Kernel size for morphological closing. Set to 0 to skip.
    min_stroke_pixels : int
        Minimum stroke size in pixels; smaller objects will be removed. Set to 0 to skip.
    prune_spurs : bool
        If True, prune short spurs from skeleton.
    spur_iterations : int
        Number of iterations to prune spurs.
    steps_dir : Path | None
        Folder to write each intermediate step's image to; None writes none.
    
    Returns
    -------
    (np.ndarray, np.ndarray)
        Tuple of (outline_u8, skeleton_bool)

    Steps:
      - optional blur, contrast boost
      - Otsu threshold (invert_lines makes strokes white)
      - small closing + remove tiny specks
      - skeletonize to centerline
      - prune very short spurs (light)
    """
    logger.process_step("Centerline outline export (experimental)")
    logger.info(f"Reading: {img_path}")

    # Load grayscale image
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(img_path)
    save_step("01 - Grayscale", gray, steps_dir)
        
    # Apply Gaussian blur if specified
    if isinstance(gaussian_blur_ksize, int) and gaussian_blur_ksize >= 3 and gaussian_blur_ksize % 2 == 1:
        gray = cv2.GaussianBlur(gray, (gaussian_blur_ksize, gaussian_blur_ksize), 0)
        logger.setting_config(f"Gaussian blur k={gaussian_blur_ksize}")
        save_step("02 - After Blur", gray, steps_dir)
    
    # Adjust contrast
    if isinstance(contrast, (int, float)) and contrast != 1.0:
        gray = cv2.convertScaleAbs(gray, alpha=float(contrast), beta=0)
        logger.setting_config(f"Contrast alpha={contrast}")
        save_step("03 - After Contrast", gray, steps_dir)
    else:
        logger.setting_config("Contrast: unchanged (1.0)")

    # --- Threshold control: Otsu (default) or manual override ---
    threshold_mode = (threshold_mode or "otsu").lower()
    if threshold_mode == "manual" and manual_threshold is not None:
        t_used = int(np.clip(int(manual_threshold), 0, 255))
        _, binimg = cv2.threshold(gray, t_used, 255, cv2.THRESH_BINARY)
        logger.setting_config(f"Manual threshold used: {t_used}")
    else:
        t_otsu, binimg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t_used = int(np.clip(int(t_otsu) + int(threshold_offset), 0, 255))
        # If offset provided, reapply with fixed threshold at adjusted value
        if int(threshold_offset) != 0:
            _, binimg = cv2.threshold(gray, t_used, 255, cv2.THRESH_BINARY)
            logger.setting_config(f"Otsu base: {t_otsu}; applied offset {threshold_offset} -> used {t_used}")
        else:
            logger.setting_config(f"Otsu's threshold value: {t_used}")
    logger.debug(f"Threshold: {float((binimg > 0).mean()):.1%} of pixels above {t_used}")
    save_step("04 - Threshold (pre-invert)", binimg, steps_dir)
    
    if invert_lines:
        binimg = 255 - binimg
        logger.setting_config("Invert lines: True (strokes become foreground)")
        save_step("05 - Threshold (final polarity)", binimg, steps_dir)

    mask = u8_to_bool(binimg)

    # Optional: small dilation to seal hairline gaps before closing
    if isinstance(pre_dilate_ksize, int) and pre_dilate_ksize >= 2 and pre_dilate_iter and pre_dilate_iter > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (int(pre_dilate_ksize), int(pre_dilate_ksize)))
        mask = cv2.dilate(bool_to_u8(mask), k, iterations=int(pre_dilate_iter)) > 0
        logger.setting_config(f"Pre-dilate k={pre_dilate_ksize}, iter={pre_dilate_iter}")
        save_step("05a - After Pre-Dilate", mask, steps_dir)
    
    if close_ksize and close_ksize >= 3:
        mask = closing_bool(mask, int(close_ksize))
        logger.setting_config(f"Closing k={close_ksize}")
        save_step("06 - After Closing", mask, steps_dir)

    if min_stroke_pixels and min_stroke_pixels > 0:
        before = int(mask.sum())
        mask = remove_small_objects_bool(mask, int(min_stroke_pixels))
        after = int(mask.sum())
        logger.setting_config(f"Removed small objects: {max(0, before - after)} pixels")
        
        save_step("07 - After Remove Small Objects", mask, steps_dir)

    skel = skeletonize_bool(mask)
    save_step("08 - Skeleton", skel, steps_dir)

    # Optional: bridge close endpoints on the skeleton to improve connectivity
    if isinstance(bridge_endpoints_radius, int) and bridge_endpoints_radius > 0:
        skel = bridge_endpoints(skel, radius=int(bridge_endpoints_radius), max_links_per_node=int(max(1, bridge_max_links)))
        logger.setting_config(f"Bridged endpoints within r={bridge_endpoints_radius}, max_links={bridge_max_links}")
        save_step("08a - After Bridge Endpoints", skel, steps_dir)
    # import sys
    # sys.exit(f"Debug exit after skeletonization")
    if prune_spurs:
        # Simple endpoint erosion for a few rounds
        u8 = bool_to_u8(skel)
        kernel = np.array([[1,1,1],[1,10,1],[1,1,1]], dtype=np.uint8)
        for _ in range(int(spur_iterations)):
            nb = cv2.filter2D((u8 > 0).astype(np.uint8), -1, kernel)
            endpoints = ((nb == 11) & (u8 > 0))  # 10 (self) + 1 neighbor
            if not endpoints.any():
                break
            u8[endpoints] = 0
        skel = u8 > 0
        logger.setting_config("Pruned short spurs")
        save_step("09 - After Spur Prune", skel, steps_dir)

    out = bool_to_u8(skel)
    logger.debug(f"Outline: {int(skel.sum())} centerline pixels")
    save_step("10 - Final Outline (computed)", out, steps_dir)

    return out, skel

def fill_outline_mask(
    skel: np.ndarray,
    *,
    fill_dilate_ksize: int = 3,
    fill_dilate_iter: int = 1,
    steps_dir: Path | None = None,
    land_point: tuple[int, int] | None = None,
    source: np.ndarray | None = None,
    channels: ChannelJoin | None = None,
) -> np.ndarray:
    """
    Fill land from a 1px skeleton outline and return the boolean mask.

    land_point : (x, y) of a pixel that should be land. If it comes out as
                 water, the gaps letting the open water in are found, logged
                 with their position, and (with steps_dir) saved as crops of
                 `source` (the sketch, greyscale).
    channels   : join pinched-shut ravines to the open water (see regions.py).
    """
    barrier, _, land_mask = fill_land_from_outline(
        skel,
        dilate_ksize=int(fill_dilate_ksize),
        dilate_iter=int(fill_dilate_iter),
        steps_dir=steps_dir,
        channels=channels,
    )
    logger.debug(f"Land mask: {float(land_mask.mean()):.1%} of pixels are land")
    save_step("10d - Final Land (computed)", land_mask, steps_dir)
    if land_point is not None:
        report_leaks(barrier, land_mask, land_point, source=source, steps_dir=steps_dir)
    return land_mask


def report_leaks(
    barrier: np.ndarray,
    land_mask: np.ndarray,
    land_point: tuple[int, int],
    *,
    source: np.ndarray | None = None,
    steps_dir: Path | None = None,
) -> list[Leak]:
    """
    Check that `land_point` (x, y) is land; if not, find and log where the
    open water gets in. Returns the leaks found (empty when the point is land).
    """
    x, y = land_point
    h, w = land_mask.shape
    if not (0 <= x < w and 0 <= y < h):
        logger.warn(f"Land point ({x}, {y}) is outside the image ({w}x{h}); not checked.")
        return []
    if land_mask[y, x]:
        logger.info(f"Land point ({x}, {y}) is land.")
        return []
    leaks = find_leaks(barrier, (x, y))
    if not leaks:
        logger.warn(f"Land point ({x}, {y}) is water, but no gap reaches it from the border: it may sit in a lake.")
        return []
    for i, leak in enumerate(leaks, 1):
        logger.warn(f"Gap {i} in the lines at x={leak.x}, y={leak.y} (about {leak.width:.0f}px wide) lets the open water in.")
        if steps_dir is not None and source is not None:
            path = steps_dir / f"leak_{i}_x{leak.x}_y{leak.y}.png"
            write_image(path, leak_crop(source, leak), log=False)
            logger.info(f"Gap {i} close-up: {path}")
    logger.warn("Close those lines in the sketch (or raise the bridging radius) and run again.")
    return leaks

def land_output_path(out_path: Path | None, land_path: Path | None) -> Path | None:
    """Where the filled land mask goes: land_path, else beside the outline as <outline>_filled.png."""
    if land_path is not None:
        return land_path
    return out_path.with_name(out_path.stem + "_filled.png") if out_path is not None else None


def process_image(
        src_path: Path,
        out_path: Path|None=None,
        *,
        land_path: Path | None = None,
        land_point: tuple[int, int] | None = None,
        channels: ChannelJoin | None = None,
        outline_path: Path | None = None,
        # Outline parameters (previously hardcoded defaults)
        contrast: float = 1.0,
        invert_lines: bool = True,
        gaussian_blur_ksize: int = 0,
        close_ksize: int = 0,
        pre_dilate_ksize: int = 2,
        pre_dilate_iter: int = 2,
        bridge_endpoints_radius: int = 8,
        bridge_max_links: int = 1,
        min_stroke_pixels: int = 2,
        prune_spurs: bool = False,
        spur_iterations: int = 6,
        threshold_mode: str = "manual",
        manual_threshold: int | None = 112,
        threshold_offset: int = 0,
        steps_dir: Path | None = None,
        # Fill parameters
        fill_dilate_ksize: int = 1,
        fill_dilate_iter: int = 2,
        # -------------------------
        #output parameters
        output_file: bool = True,

) -> tuple[np.ndarray, Path|None]: #a land mask and path to filled image
    """Process a drawn map image into a centerline outline and filled land.

    Parameters mirror those of `trace_centerline_from_file` and `fill_outline_mask` so
    callers can adjust behavior without editing code.

    out_path   : where to write the outline PNG (None: not written).
    land_path  : where to write the filled land mask PNG; None puts it beside
                 the outline as <outline>_filled.png.
    land_point : (x, y) of a pixel that should be land; if it comes out as
                 water, the gaps letting the open water in are logged.
    channels   : join ravines whose mouth is pinched shut to the open water.
    outline_path : a hand-fixed outline to fill in place of tracing the sketch
                 (read_outline); the traced outline isn't rewritten.

    Returns
    -------
    land_mask : np.ndarray
        Boolean mask of filled land areas.
    filled_path : Path
        Path to the written filled land mask image.
    """
    logger.process_step("Process drawn map image to outline and filled land arrays")

    # Fast path: if src image is already binary (white land, black ocean),
    # skip centerline tracing and treat it as the filled land mask.
    clear_steps(steps_dir)
    try:
        _gray_probe = cv2.imread(str(src_path), cv2.IMREAD_GRAYSCALE)
        save_step("00 - Source", _gray_probe, steps_dir)
    except Exception as e:
        logger.error(f"Failed to read source image {src_path}: {e}")
        raise ImportError(f"Failed to read source image {src_path}: {e}")

    logger.debug(f"Probe image shape: {_gray_probe.shape if _gray_probe is not None else 'None'}")

    if _gray_probe is not None and is_binary_image(_gray_probe):
        logger.setting_config("Detected binary source image (0/255); skipping extraction pipeline")
        #write file as-is anyway for next steps
        land_mask = (_gray_probe > 127) # 127 irrelevant threshold for binary image
        filled_out = land_output_path(out_path, land_path)
        if output_file and filled_out is not None:
            filled_path = write_image(filled_out, bool_to_u8(land_mask), message="Saved binary land mask as-is")
        else:
            filled_path = None
        return land_mask, filled_path

    if outline_path is not None:
        logger.info(f"Using your edited outline (tracing skipped): {outline_path}")
        outline = read_outline(outline_path, _gray_probe.shape)
        save_step("10 - Final Outline (edited)", outline, steps_dir)
    else:
        outline = trace_and_write_outline(
            src_path, out_path, output_file=output_file, steps_dir=steps_dir,
            contrast=contrast, invert_lines=invert_lines, gaussian_blur_ksize=gaussian_blur_ksize,
            close_ksize=close_ksize, pre_dilate_ksize=pre_dilate_ksize, pre_dilate_iter=pre_dilate_iter,
            bridge_endpoints_radius=bridge_endpoints_radius, bridge_max_links=bridge_max_links,
            min_stroke_pixels=min_stroke_pixels, prune_spurs=prune_spurs, spur_iterations=spur_iterations,
            threshold_mode=threshold_mode, manual_threshold=manual_threshold, threshold_offset=threshold_offset,
        )

    #now fill land from the outline
    try:
        land_mask = fill_outline_mask(
            outline,
            fill_dilate_ksize=fill_dilate_ksize,
            fill_dilate_iter=fill_dilate_iter,
            steps_dir=steps_dir,
            land_point=land_point,
            source=_gray_probe,
            channels=channels,
        )
        filled_out = land_output_path(out_path, land_path)
        if output_file and filled_out is not None:
            filled_path = write_image(filled_out, bool_to_u8(land_mask), message="Wrote filled land mask")
        else:
            filled_path = None
    except Exception as e:
        logger.error(f"Fill from outline failed: {e}")
        raise

    logger.success("Image processing complete.")
    return land_mask, filled_path


def trace_and_write_outline(
        src_path: Path,
        out_path: Path | None,
        *,
        output_file: bool,
        steps_dir: Path | None,
        **trace_params: Any,
) -> np.ndarray:
    """Trace the sketch's centerline outline (True: line) and write it to `out_path` when writing."""
    try:
        outline_u8, outline = trace_centerline_from_file(img_path=src_path, steps_dir=steps_dir, **trace_params)
        if output_file and out_path is not None:
            write_image(out_path, outline_u8, message="Wrote centerline outline")
    except Exception as e:
        logger.error(f"Centerline export failed: {e}")
        raise
    return outline



if __name__ == "__main__":
    # Probe an image's colors: python -m mapcreator.extract.sketch.preprocess <image>
    import sys

    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m mapcreator.extract.sketch.preprocess <image>")
    src = sys.argv[1]
    log.configure("mapcreator", level=log.INFO)
    logger.info(f"Probing colors in: {src}")

    color_probe = cv2.imread(src, cv2.IMREAD_COLOR)
    if color_probe is None:
        raise RuntimeError(f"cv2.imread returned None for: {src}")

    logger.info(f"shape: {color_probe.shape}")
    logger.info(f"dtype: {color_probe.dtype}")
    logger.info(f"min/max: {color_probe.min()}/{color_probe.max()}")

    pixels = color_probe.reshape(-1, 3)
    unique, counts = np.unique(pixels, axis=0, return_counts=True)
    palette = {
        f"#{r:02X}{g:02X}{b:02X}": int(cnt)
        for (b, g, r), cnt in zip(unique, counts)
    }
    for k, v in sorted(palette.items(), key=lambda kv: -kv[1])[:40]:
        logger.info(f"{k}: {v}")
