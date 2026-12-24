# VaaniFlow Desktop (Tauri v2)

Cross-platform desktop wrapper embedding the compiled React/Vite workstation UI (`../frontend/dist`) and a hardened loopback Python FastAPI + SQLite WAL sidecar (`vaaniflow.sidecar`).

## Key Safety Features
- **Loopback-only binding:** sidecar binds strictly to `127.0.0.1:<ephemeral_port>`.
- **CSPRNG session key:** Rust generates a fresh 256-bit OS-entropy `VAANIFLOW_API_KEY` per launch and exposes it to the embedded UI via the `get_sidecar_config` Tauri command.
- **Zero-zombie lifecycle:**
  - **Windows:** assigns the Python sidecar to a Win32 Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. Even a forced close/crash kills the API, worker, and FFmpeg subtree.
  - **macOS/Linux:** spawns in an isolated process group and sends `SIGTERM` → `SIGKILL` on exit, backed by a Python `--parent-pid` watchdog thread.
- **Offline-first privacy defaults:** `OFFLINE_MODE=true`, `STRICT_PRIVACY_MODE=true`, `ALLOW_UNAUTHENTICATED_CONSUMER_FALLBACK=false`.
- **LGPL FFmpeg:** bundle FFmpeg `>= 8.1.3` alongside your release installer (`CVE-2026-107697`).

## Development & Build
```bash
# 1. Build the React workstation SPA
npm --prefix ../frontend run build

# 2. Run Rust lifecycle tests (standalone, no Tauri CLI needed)
cd src-tauri && cargo test

# 3. Install Tauri CLI & build desktop bundle
cd ..
npm install
npm run build
```

## Optional Frozen Sidecar Binary
```bash
pip install pyinstaller
python ../scripts/build_sidecar.py
```
Then add `"externalBin": ["binaries/vaaniflow-sidecar"]` under `"bundle"` in `src-tauri/tauri.conf.json` to ship a fully standalone installer without requiring a system Python installation.
