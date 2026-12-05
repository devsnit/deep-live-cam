@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
REM DirectML = GPU on Windows without CUDA Toolkit (recommended if onnxruntime-gpu falls back to CPU)
python run.py --execution-provider dml --live-fast
