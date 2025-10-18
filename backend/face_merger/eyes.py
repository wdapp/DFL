import numpy as np
import cv2

# MediaPipe FaceMesh inner-lip indices (commonly used subset)
_INNER_LIP_IDX = [
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191
]

def _points_from_landmarks(landmarks, idxs, img_shape):
    h, w = img_shape[:2]
    pts = []
    if landmarks is None:
        return np.zeros((0, 2), dtype=np.int32)

    lmk = np.asarray(landmarks)
    if lmk.max() <= 1.5:  # normalized
        lmk = lmk.copy()
        lmk[:, 0] = np.clip(lmk[:, 0] * w, 0, w - 1)
        lmk[:, 1] = np.clip(lmk[:, 1] * h, 0, h - 1)

    for i in idxs:
        if 0 <= i < len(lmk):
            x, y = lmk[i]
            pts.append((int(round(x)), int(round(y))))
    if not pts:
        return np.zeros((0, 2), dtype=np.int32)
    return np.array(pts, dtype=np.int32)

def _scaled_poly(poly: np.ndarray, scale: float) -> np.ndarray:
    if poly.size == 0:
        return poly
    c = poly.mean(axis=0, keepdims=True)
    scaled = (poly - c) * float(scale) + c
    return np.clip(scaled, 0, None).astype(np.int32)

def build_teeth_mask(img_shape, landmarks, scale: float = 0.90, feather: int = 7, debug: bool = False):
    """
    Build a uint8 mask (H, W) focusing on the teeth region by shrinking the inner-lip polygon.

    Parameters
    ----------
    img_shape : tuple|np.ndarray
        Image shape (H, W) or an array with .shape
    landmarks : np.ndarray
        Landmarks (468x2 typical). Either pixel coords or normalized [0..1].
    scale : float
        Shrink factor around centroid; typical 0.85~0.95 (smaller -> tighter teeth area).
    feather : int
        Gaussian blur kernel size for soft edges; 0 disables.
    debug : bool
        If True, returns a tuple (mask, debug_bgr).
    """
    if hasattr(img_shape, "shape"):
        h, w = img_shape.shape[:2]
    else:
        h, w = img_shape[:2]

    mask = np.zeros((h, w), dtype=np.uint8)

    inner_poly = _points_from_landmarks(landmarks, _INNER_LIP_IDX, (h, w))
    if inner_poly.size:
        inner_poly = _scaled_poly(inner_poly, scale)
        cv2.fillConvexPoly(mask, cv2.convexHull(inner_poly), 255)

    if feather and feather >= 3 and feather % 2 == 1:
        mask = cv2.GaussianBlur(mask, (feather, feather), 0)

    if not debug:
        return mask

    dbg = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    if inner_poly.size:
        cv2.polylines(dbg, [cv2.convexHull(inner_poly)], True, (255, 255, 255), 1, cv2.LINE_AA)
    return mask, dbg

def apply_teeth_exclusion(base_mask: np.ndarray, teeth_mask: np.ndarray) -> np.ndarray:
    """
    Combine teeth mask into an exclusion/pre-mask by taking the max (logical OR for uint8).
    """
    if base_mask is None or base_mask.size == 0:
        return teeth_mask.copy()
    if base_mask.shape[:2] != teeth_mask.shape[:2]:
        raise ValueError("apply_teeth_exclusion: mask shapes differ")
    return np.maximum(base_mask, teeth_mask)
