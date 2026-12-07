@echo off
setlocal
set "runner=%~dp0pandora.exe"
if not exist "%runner%" set "runner=%~dp0target\release\pandora.exe"
if not exist "%runner%" (
  echo Extract the Windows release or run cargo build --release --locked -p pandora. 1>&2
  exit /b 2
)
"%runner%" play %*
exit /b %errorlevel%
