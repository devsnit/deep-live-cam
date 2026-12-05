"""Optional live post-step: blend source forehead pixels onto swapped frame (tattoos/text on forehead)."""

from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np

from modules.typing import Frame


def _face_height_width(face: Any) -> tuple[float, float]:
    bbox = getattr(face, "bbox", None)
    if bbox is None or len(bbox) < 4:
        return 100.0, 100.0
    b = np.asarray(bbox, dtype=np.float64).ravel()
    fh = float(max(b[3] - b[1], 1.0))
    fw = float(max(b[2] - b[0], 1.0))
    return fh, fw


def _forehead_triangle(lm: np.ndarray, face: Any) -> Optional[np.ndarray]:
    """Three affine points: outer left brow, outer right brow, point above glabella."""
    if lm is None or not isinstance(lm, np.ndarray) or lm.shape[0] < 105:
        return None
    rb = lm[43:51].astype(np.float32)
    lb = lm[97:105].astype(np.float32)
    if not np.all(np.isfinite(rb)) or not np.all(np.isfinite(lb)):
        return None
    fh, _fw = _face_height_width(face)
    p0 = lb[0].copy()
    p1 = rb[7].copy()
    mid_x = (lb[:, 0].mean() + rb[:, 0].mean()) * 0.5
    y_brow_top = min(float(lb[:, 1].min()), float(rb[:, 1].min()))
    p2 = np.array([mid_x, y_brow_top - 0.1 * fh], dtype=np.float32)
    return np.stack([p0, p1, p2], axis=0)


def _forehead_quad_mask_poly(
    lm: np.ndarray, face: Any, frame_h: int, frame_w: int
) -> Optional[np.ndarray]:
    """Quad from upper forehead to just below brow line, in frame coordinates."""
    if lm is None or not isinstance(lm, np.ndarray) or lm.shape[0] < 105:
        return None
    rb = lm[43:51].astype(np.float32)
    lb = lm[97:105].astype(np.float32)
    if not np.all(np.isfinite(rb)) or not np.all(np.isfinite(lb)):
        return None
    fh, fw = _face_height_width(face)
    y_brow_top = min(float(lb[:, 1].min()), float(rb[:, 1].min()))
    y_top = y_brow_top - 0.14 * fh
    y_bottom = y_brow_top + 0.025 * fh
    x_min = min(float(lb[:, 0].min()), float(rb[:, 0].min())) - 0.05 * fw
    x_max = max(float(lb[:, 0].max()), float(rb[:, 0].max())) + 0.05 * fw
    poly = np.array(
        [
            [x_min, y_top],
            [x_max, y_top],
            [x_max, y_bottom],
            [x_min, y_bottom],
        ],
        dtype=np.float32,
    )
    poly[:, 0] = np.clip(poly[:, 0], 0, frame_w - 1)
    poly[:, 1] = np.clip(poly[:, 1], 0, frame_h - 1)
    return poly.astype(np.int32)


def composite_forehead_from_source(
    source_bgr: np.ndarray,
    source_face: Any,
    target_face: Any,
    frame_bgr: Frame,
) -> Frame:
    """Warp-align source forehead using 3-point affine; feather-blend into frame using a forehead quad mask."""
    if (
        source_bgr is None
        or source_face is None
        or target_face is None
        or frame_bgr is None
        or frame_bgr.size == 0
    ):
        return frame_bgr

    if not hasattr(source_face, "landmark_2d_106") or not hasattr(
        target_face, "landmark_2d_106"
    ):
        return frame_bgr

    lm_s = source_face.landmark_2d_106
    lm_t = target_face.landmark_2d_106
    src_tri = _forehead_triangle(lm_s, source_face)
    dst_tri = _forehead_triangle(lm_t, target_face)
    if src_tri is None or dst_tri is None:
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    poly = _forehead_quad_mask_poly(lm_t, target_face, h, w)
    if poly is None:
        return frame_bgr

    try:
        m = cv2.getAffineTransform(src_tri, dst_tri)
    except cv2.error:
        return frame_bgr

    warped = cv2.warpAffine(
        source_bgr,
        m,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, poly, 255)
    k = max(3, int(round(min(h, w) * 0.006)) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)

    alpha = (mask.astype(np.float32) / 255.0)[..., np.newaxis]
    base = frame_bgr.astype(np.float32)
    ov = warped.astype(np.float32)
    out = base * (1.0 - alpha) + ov * alpha
    return np.clip(out, 0, 255).astype(np.uint8)
