# VaaniFlow One-Click PowerShell Launcher
$Host.UI.RawUI.WindowTitle = "VaaniFlow Launcher"

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "              VaaniFlow Local Launcher                  " -ForegroundColor Green
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""

# 1. Check venv
if (-not (Test-Path "venv")) {
    Write-Host "[!] Virtual environment not found. Creating venv..." -ForegroundColor Yellow
    python -m venv venv
}

# 2. Activate venv
Write-Host "[*] Activating virtual environment..." -ForegroundColor Cyan
& ".\venv\Scripts\Activate.ps1"

# 3. Check dependencies
Write-Host "[*] Checking dependencies..." -ForegroundColor Cyan
python -m pip install -e ".[dev]" --quiet

# 4. Check spaCy model
Write-Host "[*] Checking spaCy model..." -ForegroundColor Cyan
$spacyCheck = python -m spacy info en_core_web_sm 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "[*] Downloading spaCy model en_core_web_sm..." -ForegroundColor Yellow
    python -m spacy download en_core_web_sm
}

# 5. Ensure VAANIFLOW_API_KEY is set for fail-closed local auth
if ([string]::IsNullOrWhiteSpace($env:VAANIFLOW_API_KEY)) {
    $env:VAANIFLOW_API_KEY = python -c "import secrets; print(secrets.token_urlsafe(32))"
    Write-Host "[*] Generated ephemeral session VAANIFLOW_API_KEY: $env:VAANIFLOW_API_KEY" -ForegroundColor Yellow
    Write-Host "[*] Paste this key into Advanced Controls > API Key in the Web UI or pass X-API-Key header." -ForegroundColor Yellow
} else {
    Write-Host "[*] Using configured VAANIFLOW_API_KEY from environment." -ForegroundColor Cyan
}

# 6. Open browser
Write-Host "[*] Starting server at http://127.0.0.1:8000/ui ..." -ForegroundColor Green
Start-Process "http://127.0.0.1:8000/ui"

# 7. Run server (bound strictly to loopback)
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
