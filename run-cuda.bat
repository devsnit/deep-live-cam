@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
REM If cuDNN DLLs are NOT merged into CUDA Toolkit, set folder that contains cudnn64_9.dll:
REM set DEEP_LIVE_CAM_CUDNN_BIN=C:\path\to\cudnn\bin
REM Optional: set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2"
REM Verify GPU: python scripts\check_cuda_ort.py  (first provider must be CUDAExecutionProvider)
REM --live-4k = Insta360 Link 2; use --live-fast for low-res / max FPS.
python run.py --execution-provider cuda --live-4k --live-resizable
