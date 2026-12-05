#!/usr/bin/env python3
"""
Diagnostic for Deep-Live-Cam: locate CUDA/cuBLAS/cuDNN DLLs and verify ONNX Runtime CUDA EP.

Run from repo root:
  python scripts/check_cuda_ort.py

Windows — two common setups:
  • PyPI onnxruntime-gpu: CUDA 12.x (cublasLt64_12.dll) + cuDNN 9 for CUDA 12.
  • CUDA 13 Toolkit only: install onnxruntime-gpu from the CUDA 13 nightly feed
    (see https://onnxruntime.ai/docs/install/#install-onnx-runtime-gpu-cuda-or-tensorrt ),
    then you need cublasLt64_13.dll (Toolkit bin\\x64) + cudnn64_9.dll (cuDNN 9) on PATH.

Optional: set DEEP_LIVE_CAM_CUDA_BIN to a folder containing CUDA/cuDNN DLLs before running.
"""
from __future__ import annotations

import glob
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _print_cublas_status() -> list[str]:
    print("=== cuBLAS (CUDA 12 vs 13 — must match your onnxruntime-gpu build) ===")
    print("--- cublasLt64_12.dll (PyPI onnxruntime-gpu, CUDA 12) ---")
    cuda13_patterns = [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\cublasLt64_13.dll",
        r"D:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\cublasLt64_13.dll",
        r"E:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\cublasLt64_13.dll",
    ]
    only_13 = any(glob.glob(p) for p in cuda13_patterns)
    candidates: list[str] = []
    for key in ("CUDA_PATH", "CUDA_HOME"):
        root = os.environ.get(key)
        if root:
            candidates.append(os.path.join(root, "bin", "cublasLt64_12.dll"))
            candidates.append(os.path.join(root, "bin", "x64", "cublasLt64_12.dll"))
    candidates += [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\cublasLt64_12.dll",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\cublasLt64_12.dll",
        r"D:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\cublasLt64_12.dll",
        r"D:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\cublasLt64_12.dll",
        r"E:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\cublasLt64_12.dll",
        r"E:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\cublasLt64_12.dll",
    ]
    found: list[str] = []
    for c in candidates:
        if "*" in c:
            found.extend(glob.glob(c))
        elif os.path.isfile(c):
            found.append(c)
    if found:
        print("Found:")
        for f in sorted(set(found)):
            print(" ", f)
    else:
        print(
            "NOT FOUND. The PyPI onnxruntime-gpu wheel for Windows links against CUDA 12.x (cublasLt64_12.dll),\n"
            "not CUDA 13. Install CUDA Toolkit 12.x in parallel (e.g. v12.6), set CUDA_PATH to that version,\n"
            "add cuDNN 9 for CUDA 12, then restart the terminal.\n"
            "  https://developer.nvidia.com/cuda-12-6-0-download-archive\n"
            "  ONNX CUDA EP: https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html"
        )
        if only_13:
            print(
                "\nNote: CUDA 13.x Toolkit found. For ORT on CUDA 13 use the nightly wheel:\n"
                "  pip install --pre --index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/ort-cuda-13-nightly/pypi/simple/ onnxruntime-gpu\n"
                "Otherwise install CUDA 12.x in parallel for the default PyPI onnxruntime-gpu."
            )
    print("--- cublasLt64_13.dll (CUDA 13 nightly onnxruntime-gpu) ---")
    p13 = [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\cublasLt64_13.dll",
        r"D:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\cublasLt64_13.dll",
        r"E:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\cublasLt64_13.dll",
    ]
    f13 = []
    for p in p13:
        f13.extend(glob.glob(p))
    if f13:
        for f in sorted(set(f13)):
            print(" ", f)
    else:
        print(" (not found under standard Toolkit paths)")
    return found


def _print_cudnn64_9_status() -> None:
    print("\n=== cudnn64_9.dll (cuDNN 9 — required for CUDA EP) ===")
    patterns = [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\cudnn64_9.dll",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\cudnn64_9.dll",
        r"D:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\cudnn64_9.dll",
        r"D:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\cudnn64_9.dll",
        r"E:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\cudnn64_9.dll",
        r"E:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\cudnn64_9.dll",
        r"C:\Program Files\NVIDIA\CUDNN\*\bin\cudnn64_9.dll",
        r"C:\Program Files\NVIDIA\CUDNN\*\bin\*\x64\cudnn64_9.dll",
        r"D:\Program Files\NVIDIA\CUDNN\*\bin\cudnn64_9.dll",
        r"D:\Program Files\NVIDIA\CUDNN\*\bin\*\x64\cudnn64_9.dll",
        r"E:\Program Files\NVIDIA\CUDNN\*\bin\cudnn64_9.dll",
        r"E:\Program Files\NVIDIA\CUDNN\*\bin\*\x64\cudnn64_9.dll",
    ]
    hits: list[str] = []
    for p in patterns:
        hits.extend(glob.glob(p))
    if hits:
        print("Found:")
        for f in sorted(set(hits))[:8]:
            print(" ", f)
    else:
        print(
            "NOT FOUND. Download cuDNN 9 for CUDA 13 from NVIDIA, unzip, then copy every file from\n"
            "the inner cudnn\\bin folder into:\n"
            "  C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.2\\bin\\x64\n"
            "(merge/replace when prompted). Or add that cudnn\\bin folder to system PATH, or set:\n"
            "  DEEP_LIVE_CAM_CUDNN_BIN=<full path to cudnn bin>\n"
            "Restart the terminal after copying or changing PATH."
        )


def _print_cudnn_status() -> None:
    print("\n=== cuDNN (cudnn*.dll) ===")
    patterns = [
        r"C:\Program Files\NVIDIA\CUDNN\*\bin\cudnn*.dll",
        r"C:\Program Files\NVIDIA\CUDNN\*\bin\*\x64\cudnn*.dll",
        r"D:\Program Files\NVIDIA\CUDNN\*\bin\cudnn*.dll",
        r"D:\Program Files\NVIDIA\CUDNN\*\bin\*\x64\cudnn*.dll",
        r"E:\Program Files\NVIDIA\CUDNN\*\bin\cudnn*.dll",
        r"E:\Program Files\NVIDIA\CUDNN\*\bin\*\x64\cudnn*.dll",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\cudnn*.dll",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\cudnn*.dll",
        r"D:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\cudnn*.dll",
        r"D:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\cudnn*.dll",
        r"E:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\cudnn*.dll",
        r"E:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\cudnn*.dll",
    ]
    hits: list[str] = []
    for p in patterns:
        hits.extend(glob.glob(p))
    if hits:
        dirs = sorted({os.path.dirname(h) for h in hits})
        print("Sample DLL dirs:", dirs[:5])
    else:
        print(
            "No cudnn*.dll under Program Files\\NVIDIA\\CUDNN (optional if merged into CUDA folder)."
        )
        print("  https://developer.nvidia.com/cudnn")


def _print_ort_providers() -> None:
    print("\n=== onnxruntime-gpu ===")
    try:
        import onnxruntime as ort
    except ImportError as e:
        print("Import failed:", e)
        print("Install: pip install onnxruntime-gpu (see requirements.txt)")
        return
    if sys.platform == "win32" and REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    try:
        from modules.utilities import prepend_cuda_toolkit_bin_to_path

        prepend_cuda_toolkit_bin_to_path()
        print("(Applied prepend_cuda_toolkit_bin_to_path like run.py)")
    except Exception as e:
        print("(Could not apply prepend_cuda_toolkit_bin_to_path:", e, ")")
    print("get_available_providers():", ort.get_available_providers())
    model = os.path.join(REPO_ROOT, "models", "inswapper_128_fp16.onnx")
    if not os.path.isfile(model):
        print("Skip session test (missing models/inswapper_128_fp16.onnx)")
        return
    try:
        sess = ort.InferenceSession(
            model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        print("inswapper session.get_providers():", sess.get_providers())
        if sess.get_providers()[0] != "CUDAExecutionProvider":
            print(
                "\nWARNING: First provider is not CUDA — inference will be slow (CPU).\n"
                "Fix CUDA Toolkit/cuDNN PATH, then restart the terminal."
            )
    except Exception as e:
        print("InferenceSession error:", e)


def main() -> int:
    if sys.platform != "win32":
        print("This script targets Windows CUDA layout; other platforms may differ.")
    _print_cublas_status()
    _print_cudnn64_9_status()
    _print_cudnn_status()
    print("\n=== Environment hints ===")
    print("CUDA_PATH =", os.environ.get("CUDA_PATH", "(not set)"))
    print("CONDA_PREFIX =", os.environ.get("CONDA_PREFIX", "(not set)"))
    print("DEEP_LIVE_CAM_CUDA_BIN =", os.environ.get("DEEP_LIVE_CAM_CUDA_BIN", "(not set)"))
    print("DEEP_LIVE_CAM_CUDNN_BIN =", os.environ.get("DEEP_LIVE_CAM_CUDNN_BIN", "(not set)"))
    _print_ort_providers()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
