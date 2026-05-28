@echo off
REM VoiceGuard CLI launcher for Windows Command Prompt (cmd.exe)
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src"
python -m voiceguard.app.cli %*
