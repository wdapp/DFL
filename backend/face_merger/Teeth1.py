# author: laowan, v: wx_wanda, date: 2025-10-17

# -*- coding: utf-8 -*-
"""
Teeth preserve logic for DeepFaceLive custom FaceMerger pipeline.

Goal
-----
Provide a small, dependency‑free module (only numpy/cv2) that builds a mask which
*preserves teeth only* (i.e., excludes lips). The mask is derived by shrinking
an estimated mouth ellipse so that the lips fall outside the region.

Public API
----------
- build_teeth_mask(image_shape, landmarks, mouth_ellipse=None,
                   shrink_w=0.85, shrink_h=0.85, offset_xy=(0, 0), feather=2) -> np.ndarray
    Returns a uint8 mask (0 or 255) where 255 marks the *teeth preserved* area.

- apply_teeth_preserve(base_mask, landmarks, **kwargs) -> np.ndarray
    ORs the teeth mask into an existing mask and returns the result.

Integration hints (FaceMerger.py)
---------------------------------
Typical usage inside FaceMerger where you already have landmarks and a working
mask pipeline:

    from Teeth import build_teeth_mask, apply_teeth_preserve

    if cs.get('preserve_teeth', False):
        teeth_mask = build_teeth_mask(frame.shape[:2], landmarks,
                                      mouth_ellipse=estimated_mouth_ellipse,
                                      shrink_w=0.85, shrink_h=0.85,
                                      offset_xy=(0, 0), feather=2)
        mask = cv2.bitwise_or(mask, teeth_mask)

If you already compute a mouth ellipse for “保留嘴巴”, pass it as `mouth_ellipse`
so both features stay consistent. If not, the module will estimate it from
landmarks.
"""
from __future__ import annotations
import math
from typing import Iterable, Optional, Tuple

import cv2
import numpy as np

# ----------------------------
# Landmark utilities
# ----------------------------

_MOUTH_IDXS_COMMON = {
    # 68-point iBUG/300-W: outer 48..59, inner 60..67
    68: {
        'outer': list(range(48, 60)),
        'inner': list(range(60, 68)),
    },
    # 98-point (e.g., WFLW): outer 72..83, inner 84..95 (common mapping; may vary)
    98: {
        'outer': list(range(72, 84)),
        'inner': list(range(84, 96)),
    },
    # MediaPipe FaceMesh 468: mouth outer approx indices
    468: {
        # Conservative set around lips; tweak if your mapper differs
        'outer': [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 61],
        'inner': [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 78],
    },
}


def _safe_int(v: float) -> int:
    return int(round(float(v)))


def _get_mouth_points(landmarks: np.ndarray, ring: str = 'outer') -> np.ndarray:
    """Return Nx2 array of outer or inner mouth landmarks if available, else all mouth points.
    Supports common 68/98/468 layouts. Falls back to convex hull of lower face if unknown.
    """
    if landmarks is None:
        return np.empty((0, 2), dtype=np.float32)

    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2:
        return np.empty((0, 2), dtype=np.float32)

    n = pts.shape[0]
    if n in _MOUTH_IDXS_COMMON:
        key = 'inner' if str(ring).lower() == 'inner' else 'outer'
        idxs = _MOUTH_IDXS_COMMON[n].get(key, _MOUTH_IDXS_COMMON[n]['outer'])
        idxs = [i for i in idxs if 0 <= i < n]
        return pts[idxs]

    # Fallback: use central third of points as a crude guess (last resort)
    start = n // 3
    end = min(n, start + n // 3)
    return pts[start:end]


# ----------------------------
# Ellipse helpers
# ----------------------------

def _fit_ellipse_from_points(points: np.ndarray) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float]]:
    """Fit an ellipse from 2D points using cv2.fitEllipse when enough points exist.
    Returns (center(x, y), axes(w, h), angle_degrees) or None.
    """
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape[0] < 5:
        return None
    try:
        ellipse = cv2.fitEllipse(pts)
        return ellipse
    except cv2.error:
        return None


def _ellipse_from_moments(points: np.ndarray) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float]]:
    """Robust fallback using image moments to approximate an ellipse."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.size == 0:
        return None
    mean = np.mean(pts, axis=0)
    cov = np.cov(pts.T)
    if cov.shape != (2, 2):
        return None
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Sort by largest eigenvalue first
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    # Axes proportional to stddev; scale by a factor to cover lips region
    k = 2.0
    axes = (max(5.0, float(k * math.sqrt(max(eigvals[0], 1e-6)))),
            max(5.0, float(k * math.sqrt(max(eigvals[1], 1e-6)))))
    angle = math.degrees(math.atan2(eigvecs[1, 0], eigvecs[0, 0]))
    return (float(mean[0]), float(mean[1])), (axes[0] * 2.0, axes[1] * 2.0), angle


def _shrink_ellipse(ellipse, shrink_w: float, shrink_h: float, dx: float, dy: float):
    (cx, cy), (w, h), angle = ellipse
    return (cx + dx, cy + dy), (max(1.0, w * shrink_w), max(1.0, h * shrink_h)), angle


def _rasterize_ellipse(shape_hw: Tuple[int, int], ellipse, feather: int = 0) -> np.ndarray:
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    center, axes, angle = ellipse
    cx, cy = map(_safe_int, center)
    ax = max(1, _safe_int(axes[0] / 2.0))
    ay = max(1, _safe_int(axes[1] / 2.0))
    cv2.ellipse(mask, (cx, cy), (ax, ay), angle, 0, 360, 255, thickness=-1, lineType=cv2.LINE_AA)
    if feather and feather > 0:
        k = max(1, 2 * int(feather) + 1)
        mask = cv2.GaussianBlur(mask, (k, k), 0)
        _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    return mask


def _rasterize_polygon(shape_hw: Tuple[int, int], polygon_xy: np.ndarray, feather: int = 0) -> np.ndarray:
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    if polygon_xy is None or polygon_xy.size == 0:
        return mask
    poly_i = np.round(polygon_xy).astype(np.int32)[None, ...]
    cv2.fillPoly(mask, poly_i, 255, lineType=cv2.LINE_AA)
    if feather and feather > 0:
        k = max(1, 2 * int(feather) + 1)
        mask = cv2.GaussianBlur(mask, (k, k), 0)
        _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    return mask


# ----------------------------
# Public functions
# ----------------------------

def build_teeth_mask(
    image_shape_hw: Tuple[int, int],
    landmarks: np.ndarray,
    mouth_ellipse: Optional[Tuple[Tuple[float, float], Tuple[float, float], float]] = None,
    shrink_w: float = 0.65,
    shrink_h: float = 0.55,
    offset_xy: Tuple[float, float] = (0.0, 0.0),
    feather: int = 2,
    prefer_inner: bool = True,
    inner_expand_px: float = 2.0,
) -> np.ndarray:
    """Create a binary mask (uint8) for *teeth preserve*.

    Parameters
    ----------
    image_shape_hw : (H, W)
        Target mask resolution.
    landmarks : np.ndarray (N x 2)
        Facial landmark points in image coordinates.
    mouth_ellipse : optional cv2 ellipse tuple
        If provided (from the existing mouth preserve logic), we shrink it. If inner-mouth landmarks are available, the mask is derived from the inner ring polygon, **inset slightly inward** to avoid lips, then lightly dilated to cover both upper & lower teeth rows.
    shrink_w, shrink_h : float
        Scale factors (<1) to shrink ellipse width/height (exclude lips).
    offset_xy : (dx, dy)
        Optional small shift if needed to bias the ellipse inward.
    feather : int
        Feather radius (in pixels) for soft edge; 0 disables.
    prefer_inner : bool
        If True, use inner mouth polygon to build mask when available.
    inner_expand_px : float
        Pixels to inset inner mouth polygon inward to avoid lips (was "expand" for backward compat).

    Returns
    -------
    mask : np.ndarray uint8, shape (H, W), values {0, 255}
    """
    H, W = image_shape_hw
    if H <= 0 or W <= 0:
        return np.zeros((max(H, 1), max(W, 1)), dtype=np.uint8)

    # 1) If inner-mouth landmarks are available and requested, build a tight polygon mask around teeth
    if prefer_inner:
        inner_pts = _get_mouth_points(landmarks, ring='inner')
        if inner_pts.size >= 6:  # enough points to form polygon
            poly = inner_pts.copy()
            # Inset polygon slightly *inward* to avoid touching lips
            try:
                c = np.mean(poly, axis=0, keepdims=True)
                v = poly - c
                nrm = np.linalg.norm(v, axis=1, keepdims=True)
                nrm = np.clip(nrm, 1e-6, None)
                # move inward (toward center): subtract instead of add
                inset_px = float(inner_expand_px)
                poly = poly - (v / nrm) * inset_px
            except Exception:
                pass

            # Compute mouth gap to handle closed-mouth case (avoid thin horizontal line)
            try:
                ymin = float(np.min(inner_pts[:, 1])); ymax = float(np.max(inner_pts[:, 1]))
                xmin = float(np.min(inner_pts[:, 0])); xmax = float(np.max(inner_pts[:, 0]))
                gap = max(0.0, ymax - ymin)
                width = max(1.0, xmax - xmin)
            except Exception:
                gap = 0.0; width = 1.0

            close_thresh_px = max(2.0, 0.010 * max(H, W))  # ~1.0% of frame or 2px minimum
            if gap <= close_thresh_px:
                # Treat as closed mouth: do not preserve teeth to avoid a residual line
                return np.zeros((H, W), dtype=np.uint8)

            # Build mask from inset polygon
            mask = _rasterize_polygon((H, W), poly, feather=0)

            # Light dilation to cover both upper & lower rows (keep small to stay inside lips)
            dilate_r = max(1, int(round(0.015 * width)))  # ~1.5% of mouth width
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_r + 1, 2 * dilate_r + 1))
            mask = cv2.dilate(mask, kernel, iterations=1)

            # Optional feather
            if feather and feather > 0:
                k = max(1, 2 * int(feather) + 1)
                mask = cv2.GaussianBlur(mask, (k, k), 0)
                _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)

            return mask

    ellipse = mouth_ellipse
    if ellipse is None:
        mouth_pts = _get_mouth_points(landmarks, ring='outer')
        ellipse = _fit_ellipse_from_points(mouth_pts)
        if ellipse is None:
            ellipse = _ellipse_from_moments(mouth_pts)
        # As a final fallback, use a tiny center ellipse to avoid None returns
        if ellipse is None:
            cx = np.mean(mouth_pts[:, 0]) if mouth_pts.size else W / 2.0
            cy = np.mean(mouth_pts[:, 1]) if mouth_pts.size else H / 2.0
            ellipse = ((float(cx), float(cy)), (W * 0.06, H * 0.04), 0.0)

    dx, dy = offset_xy
    shrunk = _shrink_ellipse(ellipse, shrink_w, shrink_h, dx, dy)
    return _rasterize_ellipse((H, W), shrunk, feather=feather)


def apply_teeth_preserve(
    base_mask: np.ndarray,
    landmarks: np.ndarray,
    mouth_ellipse: Optional[Tuple[Tuple[float, float], Tuple[float, float], float]] = None,
    shrink_w: float = 0.85,
    shrink_h: float = 0.85,
    offset_xy: Tuple[float, float] = (0.0, 0.0),
    feather: int = 2,
) -> np.ndarray:
    """OR the teeth preserve mask onto an existing mask and return it.

    This is a convenience wrapper for easy use in FaceMerger.
    """
    if base_mask is None:
        raise ValueError('apply_teeth_preserve: base_mask is None')
    if base_mask.ndim != 2:
        raise ValueError('apply_teeth_preserve: base_mask must be single-channel (H, W)')

    H, W = base_mask.shape[:2]
    teeth_mask = build_teeth_mask((H, W), landmarks, mouth_ellipse,
                                  shrink_w=shrink_w, shrink_h=shrink_h,
                                  offset_xy=offset_xy, feather=feather,
                                  prefer_inner=True, inner_expand_px=2.0)
    return cv2.bitwise_or(base_mask, teeth_mask)


# Optional convenience: compute ellipse from a known mouth polygon (outer ring)

def mouth_ellipse_from_polygon(polygon_xy: Iterable[Tuple[float, float]]):
    """Create a cv2-compatible ellipse from an outer mouth polygon.
    Returns None if polygon has fewer than 5 points.
    """
    pts = np.asarray(list(polygon_xy), dtype=np.float32)
    if pts.shape[0] < 5:
        return None
    try:
        return cv2.fitEllipse(pts)
    except cv2.error:
        return _ellipse_from_moments(pts)
