# VaaniFlow One-Click PowerShell Launcher
$Host.UI.RawUI.WindowTitle = "VaaniFlow Launcher"

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "              VaaniFlow Local Launcher                  " -ForegroundColor Green
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""

# 1. Check FFmpeg on PATH
$ffmpegCmd = Get-Command ffmpeg -ErrorAction SilentlyContinue
if (-not $ffmpegCmd) {
    Write-Host "[!] WARNING: ffmpeg not found on PATH. Install LGPL FFmpeg >= 8.1.3 for full audio/video support." -ForegroundColor Yellow
} else {
    $ffmpegVer = (ffmpeg -version 2>$null | Select-Object -First 1)
    Write-Host "[*] Found $ffmpegVer" -ForegroundColor Cyan
}

# 2. Check venv
if (-not (Test-Path "venv")) {
    Write-Host "[!] Virtual environment not found. Creating venv..." -ForegroundColor Yellow
    python -m venv venv
}

# 3. Activate venv
Write-Host "[*] Activating virtual environment..." -ForegroundColor Cyan
& ".\venv\Scripts\Activate.ps1"

# 4. Install dependencies only if missing (safe for offline launches)
python -c "import fastapi, uvicorn, sqlalchemy, aiosqlite, faster_whisper" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[*] Core dependencies missing. Installing editable core+dev package..." -ForegroundColor Yellow
    python -m pip install -e ".[core,dev]" --quiet
} else {
    Write-Host "[*] Core dependencies already installed (skipping pip install)." -ForegroundColor Cyan
}

# 5. Ensure VAANIFLOW_API_KEY is set for fail-closed local auth
if ([string]::IsNullOrWhiteSpace($env:VAANIFLOW_API_KEY)) {
    $env:VAANIFLOW_API_KEY = python -c "import secrets; print(secrets.token_urlsafe(32))"
    Write-Host "[*] Generated ephemeral session VAANIFLOW_API_KEY: $env:VAANIFLOW_API_KEY" -ForegroundColor Yellow
    Write-Host "[*] Paste this key into the Web UI Auth dialog or pass X-API-Key header." -ForegroundColor Yellow
} else {
    Write-Host "[*] Using configured VAANIFLOW_API_KEY from environment." -ForegroundColor Cyan
}

# 6. Open browser only once /health/ responds
Write-Host "[*] Waiting for server at http://127.0.0.1:8000/health/ ..." -ForegroundColor Green
Start-Job -ScriptBlock {
    for ($i = 0; $i -lt 30; $i++) {
        try {
            $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8000/health/" -TimeoutSec 2 -UseBasicParsing
            if ($resp.StatusCode -eq 200) {
                Start-Process "http://127.0.0.1:8000/"
                return
            }
        } catch {}
        Start-Sleep -Seconds 1
    }
} | Out-Null

# 7. Run server (single worker, loopback-only, no auto-reload)
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
