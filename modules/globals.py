# --- START OF FILE globals.py ---

import os
import threading
from typing import List, Dict, Any

# Serialize ONNX Runtime inference when using DirectML (not thread-safe across concurrent session.run).
ort_inference_lock = threading.Lock()

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKFLOW_DIR = os.path.join(ROOT_DIR, "workflow")

file_types = [
    ("Image", ("*.png", "*.jpg", "*.jpeg", "*.gif", "*.bmp")),
    ("Video", ("*.mp4", "*.mkv")),
]

# Face Mapping Data
source_target_map: List[Dict[str, Any]] = [] # Stores detailed map for image/video processing
simple_map: Dict[str, Any] = {}             # Stores simplified map (embeddings/faces) for live/simple mode

# Paths
source_path: str | None = None
# Multiple source images (same person): embeddings averaged for inswapper. If empty, use source_path only.
source_paths: List[str] = []
target_path: str | None = None
output_path: str | None = None

# Processing Options
frame_processors: List[str] = []
keep_fps: bool = True
keep_audio: bool = True
keep_frames: bool = False
many_faces: bool = False         # Process all detected faces with default source
map_faces: bool = False          # Use source_target_map or simple_map for specific swaps
poisson_blend: bool = False      # Enable Poisson Blending for smoother face swaps
color_correction: bool = False   # Enable color correction (implementation specific)
nsfw_filter: bool = False

# Video Output Options
video_encoder: str | None = None
video_quality: int | None = None # Typically a CRF value or bitrate

# Live Mode Options
live_mirror: bool = False
live_resizable: bool = True
camera_input_combobox: Any | None = None # Placeholder for UI element if needed
webcam_preview_running: bool = False
show_fps: bool = False
# Webcam capture size (None = use ui.PREVIEW_DEFAULT_*). Lower = higher FPS.
live_capture_width: int | None = None
live_capture_height: int | None = None
live_capture_fps: int | None = None
# MJPEG before width/height helps many USB webcams at 4K (e.g. Insta360 Link 2).
live_prefer_mjpeg: bool = False
# Min seconds between InsightFace detections in live preview (0 = unlimited). Reduces GPU contention.
live_detection_min_interval: float = 0.0
# Smaller = faster face detection for live only (e.g. 320). None = same as file pipeline (640).
live_face_det_size: int | None = None
# Max long side (px) for live detection + face swap; full-res capture can stay higher. 0 = no cap.
live_process_max_side: int | None = 1280
# Live only: after swap, blend forehead region from source photo (tattoos/text); uses cached_source_bgr.
preserve_source_forehead_live: bool = False
# BGR image matching source_face landmarks (best photo when multi-source); set by load_source_face_for_simple_mode.
cached_source_bgr: Any = None

# System Configuration
max_memory: int | None = None        # Memory limit in GB? (Needs clarification)
execution_providers: List[str] = []  # e.g., ['CUDAExecutionProvider', 'CPUExecutionProvider']
execution_threads: int | None = None # Number of threads for CPU execution
headless: bool | None = None         # Run without UI?
log_level: str = "error"             # Logging level (e.g., 'debug', 'info', 'warning', 'error')

# Face Processor UI Toggles (Example)
fp_ui: Dict[str, bool] = {"face_enhancer": False, "face_enhancer_gpen256": False, "face_enhancer_gpen512": False}

# Face Swapper Specific Options
face_swapper_enabled: bool = True # General toggle for the swapper processor
opacity: float = 1.0              # Blend factor for the swapped face (0.0-1.0)
sharpness: float = 0.0            # Sharpness enhancement for swapped face (0.0-1.0+)

# Mouth Mask Options
mouth_mask: bool = False           # Enable mouth area masking/pasting
show_mouth_mask_box: bool = False  # Visualize the mouth mask area (for debugging)
mask_feather_ratio: int = 12       # Denominator for feathering calculation (higher = smaller feather)
mask_down_size: float = 0.1        # Expansion factor for lower lip mask (relative)
mask_size: float = 1.0             # Expansion factor for upper lip mask (relative)
mouth_mask_size: float = 0.0       # Mouth mask size (0-100; 0=off, 100=mouth to chin)

# --- START: Added for Frame Interpolation ---
enable_interpolation: bool = True # Toggle temporal smoothing
interpolation_weight: float = 0  # Blend weight for current frame (0.0-1.0). Lower=smoother.
# --- END: Added for Frame Interpolation ---

# Face Enhancer Quality Controls (shared by GFPGAN + GPEN)
enhancer_strength: float = 1.0            # 0..1 — blend enhanced face with original aligned face
enhancer_preserve_mouth: float = 0.0      # 0..1 — how much of the original mouth region to keep over enhanced
enhancer_color_match: bool = True         # Match tone/color of enhanced face to original aligned face
enhancer_face_shape_mask: bool = True     # Use face-shaped convex hull mask instead of rectangular feather

# --- END OF FILE globals.py ---
