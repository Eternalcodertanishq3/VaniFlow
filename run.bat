@echo off
title VaaniFlow Launcher
echo ========================================================
echo               VaaniFlow Local Launcher
echo ========================================================
echo.

:: 1. Check if venv exists
if not exist "venv" (
    echo [!] Virtual environment not found. Creating venv...
    python -m venv venv
)

:: 2. Activate venv
echo [*] Activating virtual environment...
call venv\Scripts\activate.bat

:: 3. Ensure pip and dependencies are installed
echo [*] Checking dependencies...
python -m pip install -e ".[dev]" --quiet

:: 4. Ensure spaCy model exists
echo [*] Checking spaCy model...
python -m spacy info en_core_web_sm >nul 2>&1
if %errorlevel% neq 0 (
    echo [*] Downloading spaCy model en_core_web_sm...
    python -m spacy download en_core_web_sm
)

:: 5. Ensure VAANIFLOW_API_KEY is set for fail-closed local auth
if "%VAANIFLOW_API_KEY%"=="" (
    for /f "delims=" %%K in ('python -c "import secrets; print(secrets.token_urlsafe(32))"') do set "VAANIFLOW_API_KEY=%%K"
    echo [*] Generated ephemeral session VAANIFLOW_API_KEY: %VAANIFLOW_API_KEY%
    echo [*] Paste this key into Advanced Controls ^> API Key in the Web UI or pass X-API-Key header.
) else (
    echo [*] Using configured VAANIFLOW_API_KEY from environment.
)

:: 6. Open Browser automatically
echo [*] Starting server at http://127.0.0.1:8000/ui ...
start "" "http://127.0.0.1:8000/ui"

:: 7. Launch FastAPI Uvicorn Server (bound strictly to loopback)
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
