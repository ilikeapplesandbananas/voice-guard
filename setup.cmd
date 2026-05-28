@echo off
cd /d "%~dp0"
echo Installing VoiceGuard (editable)...
python -m pip install -e .
if errorlevel 1 (
  echo pip install failed
  pause
  exit /b 1
)
echo.
echo Done. You can now run:
echo   voiceguard.cmd devices
echo   voiceguard.cmd file samples\test_voice.wav
echo   voiceguard.cmd live --device 1
echo   serve.cmd
pause
