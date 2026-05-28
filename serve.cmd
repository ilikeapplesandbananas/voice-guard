@echo off
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src"
echo Open http://127.0.0.1:8765 in your browser
python -m voiceguard.app.cli serve
pause
