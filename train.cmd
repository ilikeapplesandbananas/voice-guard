@echo off
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src"
if not exist "data\real" mkdir "data\real"
if not exist "data\fake" mkdir "data\fake"
echo Put human WAVs in data\real and AI WAVs in data\fake, then press a key.
pause
python scripts\train_finetune.py %*
echo.
echo When happy: copy weights\finetuned\rawnet2_finetuned.pth weights\rawnet2_asvspoof.pth
echo Then: python scripts\export_onnx.py
pause
