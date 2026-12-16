@echo off
cd /d "%~dp0"
set "USE_TF=0"
set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
"%PYTHON%" launch.py
if errorlevel 1 pause
