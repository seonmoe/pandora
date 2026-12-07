@echo off
rem Downloads the pinned Microsoft D3D12 Agility SDK beside the release build.
rem pandora get-d3d12 installs beside the running executable.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\get-d3d12.ps1" %*
echo.
pause