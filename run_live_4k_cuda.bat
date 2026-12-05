@echo off
cd /d "%~dp0"
rem Optional: full 4K capture (heavier). Default daily driver: run_live_cuda.bat
.\venv\Scripts\python.exe run.py --execution-provider cuda --live-4k
