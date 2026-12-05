@echo off
cd /d "%~dp0"
.\venv\Scripts\python.exe run.py --execution-provider cuda --live-width 1280 --live-height 720
