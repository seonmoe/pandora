@echo off
rem Downloads the AMD FidelityFX SDK files and licence for Pandora.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\get-amd-fsr.ps1" %*
echo.
pause
