import os
import shutil
from typing import Any, List, Optional, Tuple
import insightface
import threading

import cv2
import numpy as np
import modules.globals
from tqdm import tqdm
from modules.typing import Frame
from modules.cluster_analysis import find_cluster_centroids, find_closest_centroid
from modules.ort_providers import configured_ort_provider_list
from modules.utilities import (
    get_temp_directory_path,
    create_temp,
    extract_frames,
    clean_temp,
    get_temp_frame_paths,
    ort_inference_guard,
)
from pathlib import Path

from insightface.app.common import Face as InsightFaceFace

# Keys not copied onto blended source Face — normed_embedding is a Face @property from embedding.
_FACE_CLONE_SKIP_KEYS = frozenset({"normed_embedding", "embedding"})
# Blend: weight photos by det_score; mix mean with best shot for sharper identity.
_BLEND_BETA_MEAN = 0.78  # higher = more stable multi-photo average

FACE_ANALYSER = None
FACE_ANALYSER_LOCK = threading.Lock()

LIVE_FACE_ANALYSER = None
LIVE_FACE_DET_SIZE_KEY: int | None = None


def _face_analyser_for_live_preview() -> Any:
    """Use a smaller det_size for webcam preview when configured; otherwise the main analyser."""
    det = getattr(modules.globals, "live_face_det_size", None)
    if det is None or det >= 640:
        return get_face_analyser()
    global LIVE_FACE_ANALYSER, LIVE_FACE_DET_SIZE_KEY
    with FACE_ANALYSER_LOCK:
        if LIVE_FACE_ANALYSER is not None and LIVE_FACE_DET_SIZE_KEY == det:
            return LIVE_FACE_ANALYSER
        LIVE_FACE_ANALYSER = insightface.app.FaceAnalysis(
            name="buffalo_l",
            providers=configured_ort_provider_list(),
            allowed_modules=["detection", "recognition", "landmark_2d_106"],
        )
        LIVE_FACE_ANALYSER.prepare(ctx_id=0, det_size=(det, det))
        LIVE_FACE_DET_SIZE_KEY = det
        return LIVE_FACE_ANALYSER


def get_face_analyser() -> Any:
    """Get face analyser with thread-safe initialization."""
    global FACE_ANALYSER

    if FACE_ANALYSER is None:
        with FACE_ANALYSER_LOCK:
            # Double-check after acquiring lock
            if FACE_ANALYSER is None:
                FACE_ANALYSER = insightface.app.FaceAnalysis(
                    name='buffalo_l',
                    providers=configured_ort_provider_list(),
                    allowed_modules=['detection', 'recognition', 'landmark_2d_106']
                )
                FACE_ANALYSER.prepare(ctx_id=0, det_size=(640, 640))
    return FACE_ANALYSER


def get_one_face(frame: Frame) -> Any:
    with ort_inference_guard():
        face = get_face_analyser().get(frame)
    try:
        return min(face, key=lambda x: x.bbox[0])
    except ValueError:
        return None


def get_many_faces(frame: Frame) -> Any:
    try:
        with ort_inference_guard():
            return get_face_analyser().get(frame)
    except IndexError:
        return None


def get_one_face_live(frame: Frame) -> Any:
    """Face detection for live webcam thread only (may use faster/smaller det_size)."""
    with ort_inference_guard():
        face = _face_analyser_for_live_preview().get(frame)
    try:
        return min(face, key=lambda x: x.bbox[0])
    except ValueError:
        return None


def get_many_faces_live(frame: Frame) -> Any:
    try:
        with ort_inference_guard():
            return _face_analyser_for_live_preview().get(frame)
    except IndexError:
        return None


def effective_source_paths() -> List[str]:
    """Resolved list of source image paths (multi-source or single source_path)."""
    raw = getattr(modules.globals, "source_paths", None) or []
    paths = [p for p in raw if p and isinstance(p, str) and os.path.isfile(p)]
    if paths:
        return paths
    sp = modules.globals.source_path
    if sp and isinstance(sp, str) and os.path.isfile(sp):
        return [sp]
    return []


def source_paths_fingerprint() -> tuple:
    return tuple(effective_source_paths())


def _clone_face_replace_embedding(template: Any, embedding: np.ndarray) -> Any:
    """InsightFace Face subclasses dict but breaks copy.copy (TypeError on __setstate__).

    Skip derived/stale keys; set only ``embedding`` (L2-normalized) so ``normed_embedding``
    @property matches. Nested plain dicts are skipped to avoid Face.__setattr__ wrapping bugs.
    """
    data: dict = {}
    for k, v in template.items():
        if k in _FACE_CLONE_SKIP_KEYS:
            continue
        if isinstance(v, dict) and not isinstance(v, InsightFaceFace):
            continue
        if isinstance(v, list) and v and isinstance(v[0], dict):
            continue
        if isinstance(v, np.ndarray):
            data[k] = v.copy()
        else:
            data[k] = v
    out = InsightFaceFace(data)
    emb = np.asarray(embedding, dtype=np.float32)
    out.embedding = emb
    return out


def build_blended_source_face_and_texture(
    image_paths: List[str],
) -> Tuple[Optional[Any], Optional[np.ndarray]]:
    """Return (blended_or_single_face, BGR of best-det photo for texture overlay)."""
    image_paths = [p for p in image_paths if p and os.path.isfile(p)]
    if not image_paths:
        return None, None
    entries: list[tuple[str, np.ndarray, Any]] = []
    for p in image_paths:
        img = cv2.imread(p)
        if img is None:
            print(f"[face_analyser] Could not read source image: {p}")
            continue
        f = get_one_face(img)
        if f is None:
            print(f"[face_analyser] No face in source image, skipping: {p}")
            continue
        if f.normed_embedding is None:
            continue
        entries.append((p, img, f))
    if not entries:
        return None, None
    if len(entries) == 1:
        _p, img, f = entries[0]
        return f, img.copy()
    faces = [e[2] for e in entries]
    best_entry = max(
        entries,
        key=lambda e: float(e[2].det_score)
        if getattr(e[2], "det_score", None) is not None
        else 0.0,
    )
    best = best_entry[2]
    best_bgr = best_entry[1].copy()
    best_normed = best.normed_embedding.astype(np.float32)
    weights = []
    for f in faces:
        ds = getattr(f, "det_score", None)
        w = float(ds) if ds is not None else 1.0
        weights.append(max(w, 0.01))
    w_sum = float(sum(weights))
    w_arr = np.array([w / w_sum for w in weights], dtype=np.float32)
    embs = np.stack([f.normed_embedding.astype(np.float32) for f in faces], axis=0)
    combined = np.tensordot(w_arr, embs, axes=(0, 0))
    n = float(np.linalg.norm(combined))
    if n < 1e-8:
        return best, best_bgr
    mean_unit = (combined / n).astype(np.float32)
    beta = float(_BLEND_BETA_MEAN)
    mixed = beta * mean_unit + (1.0 - beta) * best_normed
    n2 = float(np.linalg.norm(mixed))
    if n2 < 1e-8:
        return best, best_bgr
    combined = (mixed / n2).astype(np.float32)
    return _clone_face_replace_embedding(best, combined), best_bgr


def build_blended_source_face(image_paths: List[str]) -> Any:
    """Weighted mean of normed ArcFace embeddings; template geometry from best face."""
    face, _ = build_blended_source_face_and_texture(image_paths)
    return face


def load_source_face_for_simple_mode() -> Any:
    """One face from a single image, or blended identity from multiple images.

    Sets ``modules.globals.cached_source_bgr`` to the BGR image whose landmarks
    match ``source_face`` (single file or best-det file when multi-source).
    """
    paths = effective_source_paths()
    modules.globals.cached_source_bgr = None
    if not paths:
        return None
    if len(paths) == 1:
        img = cv2.imread(paths[0])
        if img is None:
            return None
        f = get_one_face(img)
        if f is not None:
            modules.globals.cached_source_bgr = img.copy()
        return f
    face, bgr = build_blended_source_face_and_texture(paths)
    if bgr is not None:
        modules.globals.cached_source_bgr = bgr
    return face


def has_valid_map() -> bool:
    for map in modules.globals.source_target_map:
        if "source" in map and "target" in map:
            return True
    return False

def default_source_face() -> Any:
    for map in modules.globals.source_target_map:
        if "source" in map:
            return map['source']['face']
    return None

def simplify_maps() -> Any:
    centroids = []
    faces = []
    for map in modules.globals.source_target_map:
        if "source" in map and "target" in map:
            centroids.append(map['target']['face'].normed_embedding)
            faces.append(map['source']['face'])

    modules.globals.simple_map = {'source_faces': faces, 'target_embeddings': centroids}
    return None

def add_blank_map() -> Any:
    try:
        max_id = -1
        if len(modules.globals.source_target_map) > 0:
            max_id = max(modules.globals.source_target_map, key=lambda x: x['id'])['id']

        modules.globals.source_target_map.append({
                'id' : max_id + 1
                })
    except ValueError:
        return None
    
def get_unique_faces_from_target_image() -> Any:
    try:
        modules.globals.source_target_map = []
        target_frame = cv2.imread(modules.globals.target_path)
        many_faces = get_many_faces(target_frame)
        i = 0

        for face in many_faces:
            x_min, y_min, x_max, y_max = face['bbox']
            modules.globals.source_target_map.append({
                'id' : i, 
                'target' : {
                            'cv2' : target_frame[int(y_min):int(y_max), int(x_min):int(x_max)],
                            'face' : face
                            }
                })
            i = i + 1
    except ValueError:
        return None
    
    
def get_unique_faces_from_target_video() -> Any:
    try:
        modules.globals.source_target_map = []
        frame_face_embeddings = []
        face_embeddings = []
    
        print('Creating temp resources...')
        clean_temp(modules.globals.target_path)
        create_temp(modules.globals.target_path)
        print('Extracting frames...')
        extract_frames(modules.globals.target_path)

        temp_frame_paths = get_temp_frame_paths(modules.globals.target_path)

        i = 0
        for temp_frame_path in tqdm(temp_frame_paths, desc="Extracting face embeddings from frames"):
            temp_frame = cv2.imread(temp_frame_path)
            many_faces = get_many_faces(temp_frame)

            for face in many_faces:
                face_embeddings.append(face.normed_embedding)
            
            frame_face_embeddings.append({'frame': i, 'faces': many_faces, 'location': temp_frame_path})
            i += 1

        centroids = find_cluster_centroids(face_embeddings)

        for frame in frame_face_embeddings:
            for face in frame['faces']:
                closest_centroid_index, _ = find_closest_centroid(centroids, face.normed_embedding)
                face['target_centroid'] = closest_centroid_index

        for i in range(len(centroids)):
            modules.globals.source_target_map.append({
                'id' : i
            })

            temp = []
            for frame in tqdm(frame_face_embeddings, desc=f"Mapping frame embeddings to centroids-{i}"):
                temp.append({'frame': frame['frame'], 'faces': [face for face in frame['faces'] if face['target_centroid'] == i], 'location': frame['location']})

            modules.globals.source_target_map[i]['target_faces_in_frame'] = temp

        # dump_faces(centroids, frame_face_embeddings)
        default_target_face()
    except ValueError:
        return None
    

def default_target_face():
    for map in modules.globals.source_target_map:
        best_face = None
        best_frame = None
        for frame in map['target_faces_in_frame']:
            if len(frame['faces']) > 0:
                best_face = frame['faces'][0]
                best_frame = frame
                break

        for frame in map['target_faces_in_frame']:
            for face in frame['faces']:
                if face['det_score'] > best_face['det_score']:
                    best_face = face
                    best_frame = frame

        x_min, y_min, x_max, y_max = best_face['bbox']

        target_frame = cv2.imread(best_frame['location'])
        map['target'] = {
                        'cv2' : target_frame[int(y_min):int(y_max), int(x_min):int(x_max)],
                        'face' : best_face
                        }


def dump_faces(centroids: Any, frame_face_embeddings: list):
    temp_directory_path = get_temp_directory_path(modules.globals.target_path)

    for i in range(len(centroids)):
        if os.path.exists(temp_directory_path + f"/{i}") and os.path.isdir(temp_directory_path + f"/{i}"):
            shutil.rmtree(temp_directory_path + f"/{i}")
        Path(temp_directory_path + f"/{i}").mkdir(parents=True, exist_ok=True)

        for frame in tqdm(frame_face_embeddings, desc=f"Copying faces to temp/./{i}"):
            temp_frame = cv2.imread(frame['location'])

            j = 0
            for face in frame['faces']:
                if face['target_centroid'] == i:
                    x_min, y_min, x_max, y_max = face['bbox']

                    if temp_frame[int(y_min):int(y_max), int(x_min):int(x_max)].size > 0:
                        cv2.imwrite(temp_directory_path + f"/{i}/{frame['frame']}_{j}.png", temp_frame[int(y_min):int(y_max), int(x_min):int(x_max)])
                j += 1