import contextlib
import glob
import mimetypes
import os
import platform
import shutil
import ssl
import subprocess
import urllib
from pathlib import Path
from typing import List, Any
from tqdm import tqdm

import modules.globals

TEMP_FILE = "temp.mp4"


def ort_inference_guard():
    """DirectML EP is not safe for concurrent session.run from multiple threads (live preview crash)."""
    if "DmlExecutionProvider" in modules.globals.execution_providers:
        return modules.globals.ort_inference_lock
    return contextlib.nullcontext()
TEMP_DIRECTORY = "temp"


def _cudnn_bin_cuda_version(dirname: str) -> tuple[int, int]:
    """NVIDIA cuDNN installer layout: .../CUDNN/v9.x/bin/13.2/x64. Prefer higher CUDA version on PATH."""
    parts = dirname.replace("\\", "/").rstrip("/").split("/")
    try:
        i = parts.index("x64")
        if i > 0:
            ver = parts[i - 1]
            if ver.replace(".", "").isdigit():
                seg = ver.split(".", 1)
                major = int(seg[0])
                minor = int(seg[1]) if len(seg) > 1 else 0
                return (major, minor)
    except (ValueError, IndexError):
        pass
    return (0, 0)


def prepend_cuda_toolkit_bin_to_path() -> None:
    """Prepends CUDA / cuDNN bin dirs so onnxruntime-gpu can load cublas/cudnn DLLs on Windows."""
    if platform.system().lower() != "windows":
        return
    ordered: List[str] = []
    extra_bin = os.environ.get("DEEP_LIVE_CAM_CUDA_BIN")
    if extra_bin and os.path.isdir(extra_bin):
        ordered.append(extra_bin.rstrip(os.sep))
    cudnn_extra = os.environ.get("DEEP_LIVE_CAM_CUDNN_BIN")
    if cudnn_extra and os.path.isdir(cudnn_extra):
        ordered.insert(0, cudnn_extra.rstrip(os.sep))
    _cublas_names = ("cublasLt64_12.dll", "cublasLt64_13.dll")

    def _dir_has_cublas(d: str) -> bool:
        return any(os.path.isfile(os.path.join(d, n)) for n in _cublas_names)

    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        conda_bin = os.path.join(conda_prefix, "Library", "bin")
        conda_x64 = os.path.join(conda_bin, "x64")
        for cand in (conda_bin, conda_x64):
            if _dir_has_cublas(cand):
                ordered.append(cand)
                break
    for env_key in ("CUDA_PATH", "CUDA_HOME"):
        root = os.environ.get(env_key)
        if root:
            for parts in (("bin",), ("bin", "x64")):
                b = os.path.join(root, *parts)
                if _dir_has_cublas(b) and b not in ordered:
                    ordered.append(b)
    cublas_patterns = []
    for dll in _cublas_names:
        cublas_patterns.extend(
            [
                rf"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\{dll}",
                rf"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\{dll}",
                rf"D:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\{dll}",
                rf"D:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\{dll}",
                rf"E:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\{dll}",
                rf"E:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\{dll}",
            ]
        )
    cuda_bins: List[str] = []
    for pat in cublas_patterns:
        cuda_bins.extend(glob.glob(pat))
    for d in sorted({os.path.dirname(p) for p in cuda_bins}, reverse=True):
        if d not in ordered:
            ordered.append(d)
    cudnn_patterns = [
        r"C:\Program Files\NVIDIA\CUDNN\*\bin\cudnn*.dll",
        r"C:\Program Files\NVIDIA\CUDNN\*\bin\*\x64\cudnn*.dll",
        r"D:\Program Files\NVIDIA\CUDNN\*\bin\cudnn*.dll",
        r"D:\Program Files\NVIDIA\CUDNN\*\bin\*\x64\cudnn*.dll",
        r"E:\Program Files\NVIDIA\CUDNN\*\bin\cudnn*.dll",
        r"E:\Program Files\NVIDIA\CUDNN\*\bin\*\x64\cudnn*.dll",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\cudnn64_9.dll",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\cudnn64_9.dll",
        r"D:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\cudnn64_9.dll",
        r"D:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\cudnn64_9.dll",
        r"E:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\cudnn64_9.dll",
        r"E:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\cudnn64_9.dll",
    ]
    cudnn_bins: List[str] = []
    for pat in cudnn_patterns:
        cudnn_bins.extend(glob.glob(pat))
    cudnn_dirs = sorted(
        {os.path.dirname(d) for d in cudnn_bins},
        key=_cudnn_bin_cuda_version,
    )
    for b in cudnn_dirs:
        if b not in ordered:
            ordered.insert(0, b)
    if not ordered:
        return
    unique: List[str] = []
    for x in ordered:
        if x not in unique:
            unique.append(x)
    os.environ["PATH"] = os.pathsep.join(unique) + os.pathsep + os.environ.get("PATH", "")


def run_ffmpeg(args: List[str]) -> bool:
    """Run ffmpeg with hardware acceleration and optimized settings."""
    commands = [
        "ffmpeg",
        "-hide_banner",
        "-hwaccel", "auto",  # Auto-detect hardware acceleration
        "-hwaccel_output_format", "auto",  # Use hardware format when possible
        "-threads", str(modules.globals.execution_threads or 0),  # 0 = auto-detect optimal thread count
        "-loglevel", modules.globals.log_level,
    ]
    commands.extend(args)
    try:
        subprocess.check_output(commands, stderr=subprocess.STDOUT)
        return True
    except Exception:
        pass
    return False


def detect_fps(target_path: str) -> float:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=r_frame_rate",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        target_path,
    ]
    output = subprocess.check_output(command).decode().strip().split("/")
    try:
        numerator, denominator = map(int, output)
        return numerator / denominator
    except Exception:
        pass
    return 30.0


def extract_frames(target_path: str) -> None:
    """Extract frames with hardware acceleration and optimized settings."""
    temp_directory_path = get_temp_directory_path(target_path)
    
    # Use hardware-accelerated decoding and optimized pixel format
    run_ffmpeg(
        [
            "-i", target_path,
            "-vf", "format=rgb24",  # Use video filter for format conversion (faster)
            "-vsync", "0",  # Prevent frame duplication
            "-frame_pts", "1",  # Preserve frame timing
            os.path.join(temp_directory_path, "%04d.png"),
        ]
    )


def create_video(target_path: str, fps: float = 30.0) -> None:
    """Create video with hardware-accelerated encoding and optimized settings."""
    temp_output_path = get_temp_output_path(target_path)
    temp_directory_path = get_temp_directory_path(target_path)
    
    # Determine optimal encoder based on available hardware
    encoder = modules.globals.video_encoder
    encoder_options = []
    
    # GPU-accelerated encoding options
    if 'CUDAExecutionProvider' in modules.globals.execution_providers:
        # NVIDIA GPU encoding
        if encoder == 'libx264':
            encoder = 'h264_nvenc'
            encoder_options = [
                "-preset", "p7",  # Highest quality preset for NVENC
                "-tune", "hq",  # High quality tuning
                "-rc", "vbr",  # Variable bitrate
                "-cq", str(modules.globals.video_quality),  # Quality level
                "-b:v", "0",  # Let CQ control bitrate
                "-multipass", "fullres",  # Two-pass encoding for better quality
            ]
        elif encoder == 'libx265':
            encoder = 'hevc_nvenc'
            encoder_options = [
                "-preset", "p7",
                "-tune", "hq",
                "-rc", "vbr",
                "-cq", str(modules.globals.video_quality),
                "-b:v", "0",
            ]
    elif 'DmlExecutionProvider' in modules.globals.execution_providers:
        # AMD/Intel GPU encoding (DirectML on Windows)
        if encoder == 'libx264':
            # Try AMD AMF encoder
            encoder = 'h264_amf'
            encoder_options = [
                "-quality", "quality",  # Quality mode
                "-rc", "vbr_latency",
                "-qp_i", str(modules.globals.video_quality),
                "-qp_p", str(modules.globals.video_quality),
            ]
        elif encoder == 'libx265':
            encoder = 'hevc_amf'
            encoder_options = [
                "-quality", "quality",
                "-rc", "vbr_latency",
                "-qp_i", str(modules.globals.video_quality),
                "-qp_p", str(modules.globals.video_quality),
            ]
    else:
        # CPU encoding with optimized settings
        if encoder == 'libx264':
            encoder_options = [
                "-preset", "medium",  # Balance speed/quality
                "-crf", str(modules.globals.video_quality),
                "-tune", "film",  # Optimize for film content
            ]
        elif encoder == 'libx265':
            encoder_options = [
                "-preset", "medium",
                "-crf", str(modules.globals.video_quality),
                "-x265-params", "log-level=error",
            ]
        elif encoder == 'libvpx-vp9':
            encoder_options = [
                "-crf", str(modules.globals.video_quality),
                "-b:v", "0",  # Constant quality mode
                "-cpu-used", "2",  # Speed vs quality (0-5, lower=slower/better)
            ]
    
    # Build ffmpeg command
    ffmpeg_args = [
        "-r", str(fps),
        "-i", os.path.join(temp_directory_path, "%04d.png"),
        "-c:v", encoder,
    ]
    
    # Add encoder-specific options
    ffmpeg_args.extend(encoder_options)
    
    # Add common options
    ffmpeg_args.extend([
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",  # Enable fast start for web playback
        "-vf", "colorspace=bt709:iall=bt601-6-625:fast=1",
        "-y",
        temp_output_path,
    ])
    
    # Try with hardware encoder first, fallback to software if it fails
    success = run_ffmpeg(ffmpeg_args)
    
    if not success and encoder in ['h264_nvenc', 'hevc_nvenc', 'h264_amf', 'hevc_amf']:
        # Fallback to software encoding
        print(f"Hardware encoding with {encoder} failed, falling back to software encoding...")
        fallback_encoder = 'libx264' if 'h264' in encoder else 'libx265'
        ffmpeg_args_fallback = [
            "-r", str(fps),
            "-i", os.path.join(temp_directory_path, "%04d.png"),
            "-c:v", fallback_encoder,
            "-preset", "medium",
            "-crf", str(modules.globals.video_quality),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-vf", "colorspace=bt709:iall=bt601-6-625:fast=1",
            "-y",
            temp_output_path,
        ]
        run_ffmpeg(ffmpeg_args_fallback)


def restore_audio(target_path: str, output_path: str) -> None:
    temp_output_path = get_temp_output_path(target_path)
    done = run_ffmpeg(
        [
            "-i",
            temp_output_path,
            "-i",
            target_path,
            "-c:v",
            "copy",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-y",
            output_path,
        ]
    )
    if not done:
        move_temp(target_path, output_path)


def get_temp_frame_paths(target_path: str) -> List[str]:
    temp_directory_path = get_temp_directory_path(target_path)
    return glob.glob((os.path.join(glob.escape(temp_directory_path), "*.png")))


def get_temp_directory_path(target_path: str) -> str:
    target_name, _ = os.path.splitext(os.path.basename(target_path))
    target_directory_path = os.path.dirname(target_path)
    return os.path.join(target_directory_path, TEMP_DIRECTORY, target_name)


def get_temp_output_path(target_path: str) -> str:
    temp_directory_path = get_temp_directory_path(target_path)
    return os.path.join(temp_directory_path, TEMP_FILE)


def normalize_output_path(source_path: str, target_path: str, output_path: str) -> Any:
    if source_path and target_path:
        source_name, _ = os.path.splitext(os.path.basename(source_path))
        target_name, target_extension = os.path.splitext(os.path.basename(target_path))
        if os.path.isdir(output_path):
            return os.path.join(
                output_path, source_name + "-" + target_name + target_extension
            )
    return output_path


def create_temp(target_path: str) -> None:
    temp_directory_path = get_temp_directory_path(target_path)
    Path(temp_directory_path).mkdir(parents=True, exist_ok=True)


def move_temp(target_path: str, output_path: str) -> None:
    temp_output_path = get_temp_output_path(target_path)
    if os.path.isfile(temp_output_path):
        if os.path.isfile(output_path):
            os.remove(output_path)
        shutil.move(temp_output_path, output_path)


def clean_temp(target_path: str) -> None:
    temp_directory_path = get_temp_directory_path(target_path)
    parent_directory_path = os.path.dirname(temp_directory_path)
    if not modules.globals.keep_frames and os.path.isdir(temp_directory_path):
        shutil.rmtree(temp_directory_path)
    if os.path.exists(parent_directory_path) and not os.listdir(parent_directory_path):
        os.rmdir(parent_directory_path)


def has_image_extension(image_path: str) -> bool:
    return image_path.lower().endswith(("png", "jpg", "jpeg"))


def is_image(image_path: str) -> bool:
    if image_path and os.path.isfile(image_path):
        mimetype, _ = mimetypes.guess_type(image_path)
        return bool(mimetype and mimetype.startswith("image/"))
    return False


def is_video(video_path: str) -> bool:
    if video_path and os.path.isfile(video_path):
        mimetype, _ = mimetypes.guess_type(video_path)
        return bool(mimetype and mimetype.startswith("video/"))
    return False


def conditional_download(download_directory_path: str, urls: List[str]) -> None:
    if not os.path.exists(download_directory_path):
        os.makedirs(download_directory_path)
    for url in urls:
        download_file_path = os.path.join(
            download_directory_path, os.path.basename(url)
        )
        if not os.path.exists(download_file_path):
            request = urllib.request.Request(url)
            
            # Create a specific SSL context for macOS to avoid globally disabling verification
            ctx = None
            if platform.system().lower() == "darwin":
                ctx = ssl._create_unverified_context()
                
            response = urllib.request.urlopen(request, context=ctx)
            total = int(response.headers.get("Content-Length", 0))
            with tqdm(
                total=total,
                desc="Downloading",
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
            ) as progress:
                with open(download_file_path, "wb") as f:
                    while True:
                        buffer = response.read(8192)
                        if not buffer:
                            break
                        f.write(buffer)
                        progress.update(len(buffer))


def resolve_relative_path(path: str) -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), path))
