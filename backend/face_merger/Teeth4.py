# author: laowan, v: wx_wanda, date: 2025-10-17
# -*- coding: utf-8 -*-
"""
Teeth preserve logic for DeepFaceLive custom FaceMerger pipeline.

Goal
-----
Build a mask to preserve only the *teeth* region (exclude lips),
based on shrinking the existing mouth ellipse inward — effectively
the inner-lip ellipse — dynamically adapting to mouth openness.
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
    68: {'outer': list(range(48, 60)), 'inner': list(range(60, 68))},
    98: {'outer': list(range(72, 84)), 'inner': list(range(84, 96))},
    468: {
        'outer': [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 61],
        'inner': [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 78],
    },
}


def _get_mouth_points(landmarks: np.ndarray, ring: str = 'outer') -> np.ndarray:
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
    start = n // 3
    end = min(n, start + n // 3)
    return pts[start:end]


# ----------------------------
# Ellipse helpers
# ----------------------------

def _fit_ellipse_from_points(points: np.ndarray):
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape[0] < 5:
        return None
    try:
        return cv2.fitEllipse(pts)
    except cv2.error:
        return None


def _ellipse_from_moments(points: np.ndarray):
    pts = np.asarray(points, dtype=np.float32)
    if pts.size == 0:
        return None
    mean = np.mean(pts, axis=0)
    cov = np.cov(pts.T)
    if cov.shape != (2, 2):
        return None
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    k = 2.0
    axes = (
        max(5.0, float(k * math.sqrt(max(eigvals[0], 1e-6)))),
        max(5.0, float(k * math.sqrt(max(eigvals[1], 1e-6)))),
    )
    angle = math.degrees(math.atan2(eigvecs[1, 0], eigvecs[0, 0]))
    return (float(mean[0]), float(mean[1])), (axes[0] * 2.0, axes[1] * 2.0), angle


def _shrink_ellipse(ellipse, shrink_w, shrink_h, dx, dy):
    (cx, cy), (w, h), angle = ellipse
    return (cx + dx, cy + dy), (max(1.0, w * shrink_w), max(1.0, h * shrink_h)), angle


def _rasterize_ellipse(shape_hw, ellipse, feather=0):
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    if ellipse is None:
        return mask
    center, axes, angle = ellipse
    cx, cy = int(round(center[0])), int(round(center[1]))
    ax, ay = max(1, int(round(axes[0] / 2.0))), max(1, int(round(axes[1] / 2.0)))
    cv2.ellipse(mask, (cx, cy), (ax, ay), angle, 0, 360, 255, -1, cv2.LINE_AA)
    if feather > 0:
        k = max(1, 2 * int(feather) + 1)
        mask = cv2.GaussianBlur(mask, (k, k), 0)
        _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    return mask


def _rasterize_polygon(shape_hw, polygon_xy, feather=0):
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    if polygon_xy is None or polygon_xy.size == 0:
        return mask
    poly_i = np.round(polygon_xy).astype(np.int32)[None, ...]
    cv2.fillPoly(mask, poly_i, 255, lineType=cv2.LINE_AA)
    if feather > 0:
        k = max(1, 2 * int(feather) + 1)
        mask = cv2.GaussianBlur(mask, (k, k), 0)
        _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    return mask


# ----------------------------
# Public functions
# ----------------------------

def build_teeth_mask(image_shape_hw, landmarks, mouth_ellipse=None,
                     shrink_w=0.8, shrink_h=0.8, offset_xy=(0, 0), feather=2,
                     prefer_inner=True, inner_expand_px=2.0):
    """Generate a mask for the inner-lip region (teeth area)."""
    H, W = image_shape_hw
    if H <= 0 or W <= 0:
        return np.zeros((1, 1), dtype=np.uint8)

    inner_pts = _get_mouth_points(landmarks, 'inner')
    if prefer_inner and inner_pts.size >= 6:
        try:
            from xlib.logger import _dlog
            inner_ids = _MOUTH_IDXS_COMMON.get(len(landmarks), {}).get('inner', [])
            _dlog(f"[TEETH] inner landmark ids: {inner_ids}", force=True)
            if inner_pts.size > 0:
                sample_str = ', '.join([f"({x:.1f},{y:.1f})" for x, y in inner_pts[:6]])
                _dlog(f"[TEETH] inner pts sample: {sample_str} ... n={len(inner_pts)}", force=True)
        except Exception:
            pass
        ymin, ymax = np.min(inner_pts[:, 1]), np.max(inner_pts[:, 1])
        xmin, xmax = np.min(inner_pts[:, 0]), np.max(inner_pts[:, 0])
        gap, width = max(0.0, ymax - ymin), max(1.0, xmax - xmin)

        close_thresh = max(2.0, 0.01 * max(H, W))
        if gap <= close_thresh:
            return np.zeros((H, W), np.uint8)

        base_ellipse = mouth_ellipse
        if base_ellipse is None:
            base_ellipse = _fit_ellipse_from_points(inner_pts) or \
                           _ellipse_from_moments(inner_pts)
        if base_ellipse is None:
            cx, cy = np.mean(inner_pts[:, 0]), np.mean(inner_pts[:, 1])
            base_ellipse = ((cx, cy), (width, gap), 0.0)

        # 动态自适应内唇椭圆
        openness = float(np.clip(gap / max(1.0, width), 0.0, 1.0))
        TEETH_W = 0.80
        # Make the ellipse taller and slightly biased downward to include lower teeth (as per red target)
        TEETH_H = float(np.clip(0.92 + 0.30 * openness, 0.92, 1.04))
        dy_bias = +0.06 * gap  # pixels (positive = down)
        dx, dy = offset_xy
        shrunk = _shrink_ellipse(base_ellipse, TEETH_W, TEETH_H, dx, dy + dy_bias)
        # Debug the chosen geometry
        try:
            from xlib.logger import _dlog
            (ecx, ecy), (ew, eh), eang = shrunk
            _dlog(f"[TEETH] ellipse params TEETH_W={TEETH_W:.2f} TEETH_H={TEETH_H:.2f} dy_bias={dy_bias:.1f} gap={gap:.1f} width={width:.1f} -> center=({ecx:.1f},{ecy:.1f}) size=({ew:.1f},{eh:.1f})", force=True)
        except Exception:
            pass
        mask_e = _rasterize_ellipse((H, W), shrunk, feather=feather)

        # 裁剪到内唇区域内
        inner_mask = _rasterize_polygon((H, W), inner_pts)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        inner_mask = cv2.dilate(inner_mask, kernel, 1)
        mask_e = cv2.bitwise_and(mask_e, inner_mask)

        if not np.any(mask_e):
            mask_e = inner_mask
        return mask_e

    # fallback：无内唇点时，用外唇椭圆
    outer_pts = _get_mouth_points(landmarks, 'outer')
    ellipse = mouth_ellipse or _fit_ellipse_from_points(outer_pts) or _ellipse_from_moments(outer_pts)
    if ellipse is None:
        cx, cy = np.mean(outer_pts[:, 0]), np.mean(outer_pts[:, 1])
        ellipse = ((cx, cy), (width * 0.8, gap * 0.8), 0.0)
    dx, dy = offset_xy
    shrunk = _shrink_ellipse(ellipse, shrink_w, shrink_h, dx, dy)
    return _rasterize_ellipse((H, W), shrunk, feather=feather)


def apply_teeth_preserve(base_mask, landmarks, mouth_ellipse=None,
                         shrink_w=0.8, shrink_h=0.8, offset_xy=(0, 0), feather=2):
    """Combine teeth preserve mask with an existing base mask."""
    if base_mask is None or base_mask.ndim != 2:
        raise ValueError('apply_teeth_preserve: invalid base_mask')
    H, W = base_mask.shape[:2]
    teeth_mask = build_teeth_mask((H, W), landmarks, mouth_ellipse,
                                  shrink_w, shrink_h, offset_xy, feather)
    return cv2.bitwise_or(base_mask, teeth_mask)



# ----------------------------
# Utilities for index loop completion (debug/authoring aid)
# ----------------------------

def _ellipse_param_points(center, axes, angle_deg, num_samples=24):
    cx, cy = float(center[0]), float(center[1])
    a, b = float(axes[0]) / 2.0, float(axes[1]) / 2.0
    th = np.deg2rad(float(angle_deg))
    ct, st = np.cos(th), np.sin(th)
    ts = np.linspace(0.0, 2.0*np.pi, num_samples, endpoint=False)
    xs = a * np.cos(ts)
    ys = b * np.sin(ts)
    X = cx + xs * ct - ys * st
    Y = cy + xs * st + ys * ct
    return np.stack([X, Y], axis=1).astype(np.float32)


def complete_teeth_loop_indices(landmarks: np.ndarray, seed_ids, num_samples: int = 24):
    """Given a small set of seed landmark ids that roughly outline the teeth ellipse,
    fit an ellipse and return an ordered closed loop of landmark indices by snapping
    `num_samples` points on that ellipse to nearest landmark indices.

    Parameters
    ----------
    landmarks : (N,2) array of landmark coords
    seed_ids  : Iterable[int], a few ids like [293, 280, 331, ...]
    num_samples : how many indices to return around the loop

    Returns
    -------
    List[int] : ordered, de-duplicated landmark indices forming a loop
    """
    if landmarks is None or len(landmarks) == 0:
        return list(seed_ids)
    lm = np.asarray(landmarks, dtype=np.float32)
    ids = [int(i) for i in seed_ids if 0 <= int(i) < lm.shape[0]]
    if len(ids) < 5:
        # not enough to fit; just return unique seeds
        return sorted(list(dict.fromkeys(ids)))

    pts = lm[ids]
    ell = _fit_ellipse_from_points(pts)
    if ell is None:
        ell = _ellipse_from_moments(pts)
    if ell is None:
        return sorted(list(dict.fromkeys(ids)))

    center, axes, angle = ell
    samples = _ellipse_param_points(center, axes, angle, num_samples=max(12, int(num_samples)))
    # For each sample point, pick the nearest landmark index
    out_ids = []
    for p in samples:
        d = np.sum((lm - p[None, :])**2, axis=1)
        j = int(np.argmin(d))
        if len(out_ids) == 0 or out_ids[-1] != j:
            out_ids.append(j)
    # close the loop (ensure no duplicate at the end)
    if len(out_ids) > 1 and out_ids[0] == out_ids[-1]:
        out_ids = out_ids[:-1]
    return out_ids


def mouth_ellipse_from_polygon(polygon_xy: Iterable[Tuple[float, float]]):
    pts = np.asarray(list(polygon_xy), dtype=np.float32)
    if pts.shape[0] < 5:
        return None
    try:
        return cv2.fitEllipse(pts)
    except cv2.error:
        return _ellipse_from_moments(pts)
