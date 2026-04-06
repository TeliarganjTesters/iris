@echo off
setlocal EnableExtensions

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"

echo Stopping Iris services...

call :stop_service fastapi
call :stop_service celery_worker
call :stop_service flower

echo Cleaning up remaining instances via window title...
taskkill /FI "WINDOWTITLE eq Iris - FastAPI*" /T /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq Iris - Celery Worker*" /T /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq Iris - Flower*" /T /F >nul 2>&1

echo All services have been stopped successfully.
exit /b 0

:stop_service
set "SERVICE_NAME=%~1"
set "PID_FILE=%SCRIPT_DIR%\%SERVICE_NAME%.pid"

if not exist "%PID_FILE%" goto :eof

set "PID="
set /p PID=<"%PID_FILE%"
if not defined PID goto cleanup_pid

echo Killing %SERVICE_NAME% (PID: %PID%)...
taskkill /PID %PID% /T /F >nul 2>&1

:cleanup_pid
del /f /q "%PID_FILE%" >nul 2>&1
goto :eof
