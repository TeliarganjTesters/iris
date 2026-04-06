@echo off
setlocal EnableExtensions

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
set "PS1_FILE=%SCRIPT_DIR%\start_all.ps1"
set "PS_ARGS=%*"

if /I "%~1"=="--setup-only" set "PS_ARGS=-SetupOnly"

if not exist "%PS1_FILE%" (
  echo start_all.ps1 not found at %PS1_FILE%
  exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%PS1_FILE%" %PS_ARGS%
exit /b %errorlevel%
