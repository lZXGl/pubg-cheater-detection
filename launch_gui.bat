@echo off
setlocal
title PUBG Anti-Cheat ML — Telemetry & Anomaly Console
cd /d "%~dp0"

where uv >nul 2>&1
if errorlevel 1 (
    echo [ERROR] 'uv' is not installed or not in PATH.
    echo Install uv first in PowerShell:
    echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    pause
    exit /b 1
)

echo ================================================================
echo   PUBG Anti-Cheat ML — Starting Local Server (127.0.0.1:8000)
echo   Browser will open automatically in 3 seconds...
echo   Press Ctrl+C in this window to stop the server.
echo ================================================================
echo.

start "" /b cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8000"
uv run uvicorn app.server:app --host 127.0.0.1 --port 8000

pause
