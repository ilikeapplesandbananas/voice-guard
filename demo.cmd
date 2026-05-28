@echo off
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src"
python scripts\demo_synthetic.py
pause
