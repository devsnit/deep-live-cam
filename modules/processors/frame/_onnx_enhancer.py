"""Shared ONNX-based face enhancement utilities for GPEN-BFR models.

Provides session creation, pre/post processing, and the core
enhance-face-via-ONNX pipeline.
"""

import os
import platform
import threading
from typing import Any

import cv2
import numpy as np
import onnxruntime

import modules.globals
from modules.processors.frame.face_masking import apply_color_transfer
from modules.gpu_processing import gpu_gaussian_blur

IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"

# Limit concurrent ONNX calls to avoid VRAM exhaustion on multi-face frames
THREAD_SEMAPHORE = threading.Semaphore(min(max(1, (os.cpu_count() or 1)), 8))


def create_onnx_session(model_path: str) -> onnxruntime.InferenceSession:
    """Create an ONNX Runtime session using the configured execution providers."""
    providers = modules.globals.execution_providers
    session = onnxruntime.InferenceSession(model_path, providers=providers)
    return session


def warmup_session(session: onnxruntime.InferenceSession) -> None:
    """Run a dummy inference pass to trigger JIT / compile caching."""
    try:
        input_feed = {
            inp.name: np.zeros(
                [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape],
                dtype=np.float32,
            )
            for inp in session.get_inputs()
        }
        session.run(None, input_feed)
    except Exception as e:
        print(f"ONNX enhancer warmup skipped (non-fatal): {e}")


def preprocess_face(face_img: np.ndarray, input_size: int) -> np.ndarray:
    """Resize, normalize, and convert a BGR face crop to ONNX input blob.

    GPEN-BFR expects [1, 3, H, W] float32 in RGB, normalized to [-1, 1].
    """
    resized = cv2.resize(face_img, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    blob = rgb.astype(np.float32) / 255.0 * 2.0 - 1.0
    blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]
    return blob


def postprocess_face(output: np.ndarray) -> np.ndarray:
    """Convert ONNX output [1, 3, H, W] float32 back to BGR uint8 image."""
    img = output[0].transpose(1, 2, 0)
    img = ((img + 1.0) / 2.0 * 255.0)
    img = np.clip(img, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


def _get_face_affine(face: Any, input_size: int):
    """Compute affine transform to align a face to GPEN input space.

    Returns (M, inv_M) — forward and inverse affine matrices.
    """
    template = np.array([
        [0.31556875, 0.4615741],
        [0.68262291, 0.4615741],
        [0.50009375, 0.6405054],
        [0.34947187, 0.8246919],
        [0.65343645, 0.8246919],
    ], dtype=np.float32) * input_size

    landmarks = None
    if hasattr(face, "kps") and face.kps is not None:
        landmarks = face.kps.astype(np.float32)
    elif hasattr(face, "landmark_2d_106") and face.landmark_2d_106 is not None:
        lm106 = face.landmark_2d_106
        landmarks = np.array([
            lm106[38],  # left eye
            lm106[88],  # right eye
            lm106[86],  # nose tip
            lm106[52],  # left mouth
            lm106[61],  # right mouth
        ], dtype=np.float32)

    if landmarks is None or len(landmarks) < 5:
        return None, None

    M = cv2.estimateAffinePartial2D(landmarks, template, method=cv2.LMEDS)[0]
    if M is None:
        return None, None
    inv_M = cv2.invertAffineTransform(M)
    return M, inv_M


def _transform_points(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Apply a 2x3 affine matrix M to Nx2 landmark points."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    return (np.hstack([pts, ones]) @ M.T).astype(np.float32)


def _rect_feather_mask(input_size: int) -> np.ndarray:
    """Rectangular feathered mask in aligned space — the legacy fallback."""
    mask = np.ones((input_size, input_size), dtype=np.float32)
    border = max(1, input_size // 16)
    ramp_up = np.linspace(0.0, 1.0, border, dtype=np.float32)
    ramp_down = np.linspace(1.0, 0.0, border, dtype=np.float32)
    mask[:border, :] = ramp_up[:, None]
    mask[-border:, :] = ramp_down[:, None]
    mask[:, :border] = np.minimum(mask[:, :border], ramp_up[None, :])
    mask[:, -border:] = np.minimum(mask[:, -border:], ramp_down[None, :])
    return mask


def _face_shape_mask_aligned(face: Any, M: np.ndarray, input_size: int) -> np.ndarray | None:
    """Face-shaped convex hull mask in aligned space (needs landmark_2d_106)."""
    lm = getattr(face, "landmark_2d_106", None)
    if lm is None:
        return None
    # face outline landmarks 0..32
    outline = _transform_points(lm[0:33], M)
    hull = cv2.convexHull(outline.astype(np.int32))
    mask = np.zeros((input_size, input_size), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    # Feather ~4% of the face size
    k = max(3, (input_size // 25) | 1)  # odd kernel
    mask = gpu_gaussian_blur(mask, (k, k), k / 3.0)
    return mask.astype(np.float32) / 255.0


def _mouth_mask_aligned(face: Any, M: np.ndarray, input_size: int) -> np.ndarray | None:
    """Feathered mouth polygon (landmarks 52..71) in aligned space."""
    lm = getattr(face, "landmark_2d_106", None)
    if lm is None or lm.shape[0] < 72:
        return None
    mouth = _transform_points(lm[52:72], M)
    # Slight outward expansion so the whole lip line is covered
    center = mouth.mean(axis=0)
    mouth_exp = (center + (mouth - center) * 1.15).astype(np.int32)
    mask = np.zeros((input_size, input_size), dtype=np.uint8)
    cv2.fillPoly(mask, [mouth_exp], 255)
    k = max(5, (input_size // 30) | 1)
    mask = gpu_gaussian_blur(mask, (k, k), k / 3.0)
    return mask.astype(np.float32) / 255.0


def blend_enhanced_into_frame(
    orig_frame: np.ndarray,
    face: Any,
    aligned_enhanced: np.ndarray,
    aligned_original: np.ndarray,
    inv_M: np.ndarray,
    M: np.ndarray,
    input_size: int,
) -> np.ndarray:
    """Paste an aligned, enhanced face back onto the original frame.

    Applies user-controlled quality options from modules.globals:
      * enhancer_color_match       — LAB-space tone match to original
      * enhancer_strength          — blend enhanced with original aligned face
      * enhancer_face_shape_mask   — face-shaped mask instead of rectangle
      * enhancer_preserve_mouth    — keep original mouth region (fixes teeth)
    """
    # 1) Color-match enhanced to original aligned face (tone/lighting)
    if getattr(modules.globals, "enhancer_color_match", True):
        try:
            aligned_enhanced = apply_color_transfer(aligned_enhanced, aligned_original)
        except Exception:
            pass

    # 2) Strength blend in aligned space (dial back "plastic" look)
    strength = float(np.clip(getattr(modules.globals, "enhancer_strength", 1.0), 0.0, 1.0))
    if strength < 0.999:
        aligned_enhanced = cv2.addWeighted(
            aligned_enhanced, strength, aligned_original, 1.0 - strength, 0.0
        )

    # 3) Build the aligned-space alpha mask
    face_mask = None
    if getattr(modules.globals, "enhancer_face_shape_mask", True):
        face_mask = _face_shape_mask_aligned(face, M, input_size)
    if face_mask is None:
        face_mask = _rect_feather_mask(input_size)

    # 4) Mouth preservation — subtract mouth region from mask so original teeth show
    preserve = float(np.clip(getattr(modules.globals, "enhancer_preserve_mouth", 0.0), 0.0, 1.0))
    if preserve > 0.001:
        mouth_mask = _mouth_mask_aligned(face, M, input_size)
        if mouth_mask is not None:
            face_mask = face_mask * (1.0 - mouth_mask * preserve)

    # 5) Inverse warp back to frame space
    h, w = orig_frame.shape[:2]
    warped_enhanced = cv2.warpAffine(
        aligned_enhanced, inv_M, (w, h),
        flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0),
    )
    warped_mask = cv2.warpAffine(
        face_mask, inv_M, (w, h),
        flags=cv2.INTER_LINEAR, borderValue=0,
    )
    warped_mask = np.clip(warped_mask, 0.0, 1.0)[:, :, np.newaxis]

    result = (warped_enhanced.astype(np.float32) * warped_mask +
              orig_frame.astype(np.float32) * (1.0 - warped_mask))
    return np.clip(result, 0, 255).astype(np.uint8)


def enhance_face_onnx(
    frame: np.ndarray,
    face: Any,
    session: onnxruntime.InferenceSession,
    input_size: int,
) -> np.ndarray:
    """Enhance a single face in the frame using an ONNX face restoration model."""
    M, inv_M = _get_face_affine(face, input_size)
    if M is None:
        return frame

    face_crop = cv2.warpAffine(
        frame, M, (input_size, input_size),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )

    blob = preprocess_face(face_crop, input_size)
    with THREAD_SEMAPHORE:
        output = session.run(None, {session.get_inputs()[0].name: blob})[0]
    enhanced = postprocess_face(output)

    return blend_enhanced_into_frame(
        frame, face, enhanced, face_crop, inv_M, M, input_size
    )
