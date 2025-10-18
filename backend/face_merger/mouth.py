

import numpy as np
import cv2

__all__ = [
    'build_dynamic_mouth_mask',
    'build_manual_mouth_mask',
]

# ------------------------
# helpers
# ------------------------

def _as_pts2(obj):
    if obj is None:
        return None
    try:
        # landmark containers commonly expose one of these
        for acc in ('as_numpy','to_np','to_numpy','numpy','as_np','get_points','points','to_array','asarray'):
            if hasattr(obj, acc):
                v = getattr(obj, acc)
                v = v() if callable(v) else v
                arr = np.asarray(v, dtype=np.float32)
                if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] >= 2:
                    arr = arr.T
                if arr.ndim >= 2 and arr.shape[-1] == 2:
                    return arr.reshape(-1, 2)
    except Exception:
        pass
    try:
        arr = np.asarray(obj, dtype=np.float32)
        if arr.ndim == 1 and arr.size == 2:
            arr = arr.reshape(1, 2)
        if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] >= 2:
            arr = arr.T
        if arr.ndim >= 2 and arr.shape[-1] == 2:
            return arr.reshape(-1, 2)
    except Exception:
        pass
    return None


def _maybe_denorm(pts, w, h):
    if pts is None:
        return None
    if pts.size == 0:
        return pts
    mx, my = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
    if mx <= 1.5 and my <= 1.5:
        pts = np.stack([pts[:, 0] * w, pts[:, 1] * h], axis=1).astype(np.float32)
    return pts


def _ellipse_mask(h, w, cx, cy, rx, ry):
    m = np.zeros((h, w), dtype=np.uint8)
    cx, cy = int(round(cx)), int(round(cy))
    rx, ry = max(1, int(round(rx))), max(1, int(round(ry)))
    try:
        cv2.ellipse(m, (cx, cy), (rx, ry), 0.0, 0, 360, 255, thickness=-1, lineType=cv2.LINE_AA)
    except Exception:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        mask = ((xx - cx) ** 2) / (rx * rx) + ((yy - cy) ** 2) / (ry * ry) <= 1.0
        m[mask] = 255
    return m

# ------------------------
# public API
# ------------------------

def build_dynamic_mouth_mask(face_resolution, fsi, feather_px=0, width_scale=1.40, height_scale=1.00):
    """Build a binary mouth keep-out mask from aligned landmarks.
    Supports 68pt (48..67) and FaceMesh 468 indices (outer lips approx).
    Returns float32 (H,W) in [0,1].
    """
    h, w = int(face_resolution[0]), int(face_resolution[1])
    mask = np.zeros((h, w), dtype=np.float32)

    # pull landmarks from typical fields
    lm = None
    for name in ('face_align_ulmrks','aligned_ulmrks','face_align_lmrks','ulmrks','lmrks'):
        lm = _as_pts2(getattr(fsi, name, None))
        if lm is not None:
            break
    if lm is None:
        return mask
    lm = _maybe_denorm(lm, w, h)

    n = lm.shape[0]
    if n >= 68 and n < 100:
        mouth = lm[48:68]
    elif n >= 468:
        # FaceMesh outer mouth rough ring
        OUT = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308]
        try:
            mouth = lm[np.asarray(OUT, dtype=np.int32)]
        except Exception:
            mouth = None
    else:
        mouth = None

    if mouth is None or mouth.size == 0:
        return mask

    c = mouth.mean(axis=0)
    # radii from spread, then scaled by width/height
    x = (mouth - c).astype(np.float32)
    if x.shape[0] >= 3:
        cov = np.cov(x.T)
        evals, _ = np.linalg.eigh(cov)
        rx = max(2.0, float(np.sqrt(max(evals[-1], 1e-6))) * width_scale)
        ry = max(2.0, float(np.sqrt(max(evals[0],  1e-6))) * height_scale)
    else:
        rx = 20.0 * width_scale; ry = 12.0 * height_scale

    m = _ellipse_mask(h, w, c[0], c[1], rx, ry).astype(np.float32) / 255.0
    mask = np.maximum(mask, m)

    if feather_px and feather_px > 0 and np.any(mask > 0):
        k = int(max(1, feather_px)); k = k if (k % 2) == 1 else (k + 1)
        try:
            mask = cv2.GaussianBlur(mask, (k, k), 0)
        except Exception:
            pass
    return np.clip(mask, 0.0, 1.0)


def build_manual_mouth_mask(face_resolution, center_xy, radius, x_offset=0.0, y_offset=0.0,
                             width_scale=1.40, height_scale=1.00, feather_px=0):
    """Manual mouth mask as centered ellipse with offsets and radius.
    center_xy can be None; if None, the ellipse is placed by offsets from image center.
    radius is the base scalar for rx/ry before width/height scaling.
    Returns float32 (H,W) in [0,1].
    """
    h, w = int(face_resolution[0]), int(face_resolution[1])
    mask = np.zeros((h, w), dtype=np.float32)

    cx = w * 0.5 if center_xy is None else float(center_xy[0])
    cy = h * 0.6 if center_xy is None else float(center_xy[1])

    cx += float(x_offset) * w
    cy += float(y_offset) * h

    r = max(1.0, float(radius) * max(w, h))
    rx = max(1.0, r * float(width_scale))
    ry = max(1.0, r * float(height_scale))

    m = _ellipse_mask(h, w, cx, cy, rx, ry).astype(np.float32) / 255.0
    mask = np.maximum(mask, m)

    if feather_px and feather_px > 0 and np.any(mask > 0):
        k = int(max(1, feather_px)); k = k if (k % 2) == 1 else (k + 1)
        try:
            mask = cv2.GaussianBlur(mask, (k, k), 0)
        except Exception:
            pass
    return np.clip(mask, 0.0, 1.0)
