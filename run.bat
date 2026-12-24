@echo off
title VaaniFlow Launcher
echo ========================================================
echo               VaaniFlow Local Launcher
echo ========================================================
echo.

:: 1. Check FFmpeg availability
where ffmpeg >nul 2>&1
if %errorlevel% neq 0 (
    echo [!] WARNING: ffmpeg not found on PATH. Install LGPL FFmpeg ^>= 8.1.3 for full audio/video support.
) else (
    for /f "tokens=3" %%V in ('ffmpeg -version 2^>nul ^| findstr /b /c:"ffmpeg version"') do echo [*] Found FFmpeg %%V
)

:: 2. Check if venv exists
if not exist "venv" (
    echo [!] Virtual environment not found. Creating venv...
    python -m venv venv
)

:: 3. Activate venv
echo [*] Activating virtual environment...
call venv\Scripts\activate.bat

:: 4. Install dependencies only if missing (safe for offline launches)
python -c "import fastapi, uvicorn, sqlalchemy, aiosqlite, faster_whisper" >nul 2>&1
if %errorlevel% neq 0 (
    echo [*] Core dependencies missing. Installing editable core+dev package...
    python -m pip install -e ".[core,dev]" --quiet
) else (
    echo [*] Core dependencies already installed (skipping pip install).
)

:: 5. Ensure VAANIFLOW_API_KEY is set for fail-closed local auth
if "%VAANIFLOW_API_KEY%"=="" (
    for /f "delims=" %%K in ('python -c "import secrets; print(secrets.token_urlsafe(32))"') do set "VAANIFLOW_API_KEY=%%K"
    echo [*] Generated ephemeral session VAANIFLOW_API_KEY: %VAANIFLOW_API_KEY%
    echo [*] Paste this key into the Web UI Auth dialog or pass X-API-Key header.
) else (
    echo [*] Using configured VAANIFLOW_API_KEY from environment.
)

:: 6. Launch browser after server health endpoint responds
echo [*] Waiting for server at http://127.0.0.1:8000/health/ ...
start "" /b cmd /c "for /l %%i in (1,1,30) do (curl -fsS http://127.0.0.1:8000/health/ >nul 2>&1 && (start "" http://127.0.0.1:8000/ & exit /b 0) & timeout /t 1 /nobreak >nul)"

:: 7. Launch FastAPI Uvicorn Server (single worker, loopback-only, no auto-reload)
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
