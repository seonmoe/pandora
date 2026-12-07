@echo off
rem Downloads the NVIDIA Streamline SDK and licence files for Pandora.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\get-nvidia-sdks.ps1" %*
echo.
pause