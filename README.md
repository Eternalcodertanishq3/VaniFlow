<p align="center">
  <img src="assets/logo.svg?v=2" alt="VaaniFlow Logo" width="600">
</p>

# 🎙️ VaaniFlow

**Local-first, offline-capable multilingual async dubbing workstation** for **English + 10 Indian languages** (`hi`, `bn`, `te`, `mr`, `ta`, `gu`, `kn`, `ml`, `pa`, `or`), with optional cloud burst providers.

> Extract → Ambient Separation → Diarize & Transcribe → Boundary Optimize → Translate → Back-Translation QE → Emotion & Pronunciation → TTS / Cloning → QC → Stitch & Remix → Video Mux → Subtitles & Lip-Sync Manifest.

[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-576%20collected-brightgreen.svg)](#-running-tests)
[![Version](https://img.shields.io/badge/version-2.0.0-orange.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## ✨ Key Capabilities (Phases 1–8)

| Area | What Is Implemented |
|---|---|
| **Offline-First Local AI Core** | Commercial-safe manifest (`models/manifest.json`) with SHA-256 verification, `vaaniflow models` CLI, hardware tier profiler (`tier1`/`tier2`/`tier3`), VRAM lease manager, `faster-whisper`, `IndicConformer-600M`, `IndicTrans2`, `indic-parler-tts`, `Kokoro`, and `Piper`. |
| **Multi-Speaker Diarization & Cloning** | Speaker diarization (`SPEAKER_00`..`SPEAKER_N`), persistent `SpeakerProfile` voice casting, consented voice cloning (`IndicF5` / `Chatterbox`), forced alignment, and speaker-aware boundary merging. |
| **Indic NLP & Pronunciation** | Code-switch normalization (`vaaniflow/normalization/code_switch_normalizer.py`), glossary locking, and pronunciation lexicon (**54** Latin-script entries + **11** Indic-script entries in `vaaniflow/pronunciation/indian_lexicon.py`). |
| **Long-Form (30–120m) Orchestration** | Streaming uploads, chunked ambient separation (`Demucs` + spectral fallback), concat-demuxer stitching, bounded provider concurrency, and CPS-wrapped SRT/VTT/burn-in subtitles. |
| **Durability & Cooperative Cancellation** | SQLite WAL + Alembic relational database (PostgreSQL-ready via `DATABASE_URL`), dedicated worker process (`python -m vaaniflow.worker`), lease heartbeats, crash recovery, checkpoint resume, and artifact GC. |
| **Security & Privacy Containment** | Fail-closed auth (`VAANIFLOW_API_KEY` + constant-time compare + ephemeral dev token), BOLA ownership checks, UUIDv4 validation, managed path containment, `TrustedHostMiddleware`, strict CORS/CSP headers, magic-byte upload checks, FFmpeg `-protocol_whitelist file,pipe`, and `STRICT_PRIVACY_MODE=true` blocking silent `gtx`/`gTTS` egress. |
| **Workstation Web UI & Desktop Shell** | Animated React/TypeScript/Vite SPA (`frontend/dist/index.html`, zero runtime CDNs, WCAG 2.2 AA) with SSE job progress, segment editor, models/hardware panel, and a **Tauri v2** desktop wrapper (`desktop-tauri/`) with Win32 Job Object / Unix watchdog sidecar lifecycle (`vaaniflow/sidecar.py`). |
| **Tiered Packaging & CI/CD** | Single-source `pyproject.toml` + hash-pinned `uv.lock`, `requirements-core.lock`, `requirements-neural.lock`; hardened `core`/`gpu`/`offline` Dockerfiles with LGPL FFmpeg `>= 8.1.3` (`CVE-2026-107697`); SHA-pinned GitHub Actions (`3.11`/`3.12` + Windows smoke, `ruff`, `mypy`, `pip-audit`, `bandit`, `gitleaks`, `trivy`, CycloneDX/SPDX SBOM, Tauri builds). |

---

## ⚡ Quick Start

### Local Development (Python 3.11+)

```bash
git clone https://github.com/Eternalcodertanishq3/VaniFlow.git
cd VaniFlow
cp .env.example .env

# Install slim core + dev tools (no torch/demucs bloat)
pip install -e ".[core,dev]"

# Optional extras
pip install -e ".[neural]"       # torch, torchaudio, demucs, transformers, sentence-transformers
pip install -e ".[diarization]"  # pyannote.audio, speechbrain
pip install -e ".[e2e]"          # playwright browser E2E tests
pip install -e ".[security]"     # pip-audit, bandit, cyclonedx-bom
```

Launch on Windows:
```powershell
.\run.ps1   # checks ffmpeg, skips pip install if present, generates ephemeral VAANIFLOW_API_KEY, waits for /health/
```

Or manually (API + separate durable worker):
```bash
export VAANIFLOW_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
# In a second terminal:
python -m vaaniflow.worker
```

### Docker Profiles (`core`, `gpu`, `offline`)

All container images run as non-root `USER vaaniflow`, include `HEALTHCHECK`, use `--workers 1` with a separate `worker` service, exclude `.env`/`.git`/`outputs/`/`AUDIT_REPORT/` via `.dockerignore`, and install LGPL FFmpeg `>= 8.1.3`:

```bash
cp .env.example .env
# Set VAANIFLOW_API_KEY and REDIS_PASSWORD in .env

# Profile 1: Lightweight CPU/cloud core
docker compose -f docker/docker-compose.yml up --build

# Profile 2: CUDA 12.4 GPU workstation
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml up --build

# Profile 3: Air-gapped offline bundle (zero external egress)
docker compose -f docker/docker-compose.yml -f docker/docker-compose.offline.yml up --build
```

### Desktop App (Tauri v2)

See [desktop-tauri/README.md](desktop-tauri/README.md):
```bash
npm --prefix frontend run build
cd desktop-tauri/src-tauri && cargo test --lib
cd .. && npm install && npm run build
```

---

## 🌍 Supported Languages

**11 codes = English (`en`) + 10 Indian languages** (plus `auto` detection):

| Language | Code | Whisper ASR | IndicConformer | IndicTrans2 | Cloud Burst |
|---|---|:---:|:---:|:---:|:---:|
| English | `en` | ✅ | — | ✅ | Sarvam / Google / ElevenLabs |
| Hindi | `hi` | ✅ | ✅ | ✅ | Sarvam / Google / ElevenLabs |
| Bengali | `bn` | ✅ | ✅ | ✅ | Sarvam / Google |
| Telugu | `te` | ✅ | ✅ | ✅ | Sarvam / Google |
| Marathi | `mr` | ✅ | ✅ | ✅ | Sarvam / Google |
| Tamil | `ta` | ✅ | ✅ | ✅ | Sarvam / Google / ElevenLabs |
| Gujarati | `gu` | ✅ | ✅ | ✅ | Sarvam / Google |
| Kannada | `kn` | ✅ | ✅ | ✅ | Sarvam / Google |
| Malayalam | `ml` | ✅ | ✅ | ✅ | Sarvam / Google |
| Punjabi | `pa` | ✅ | ✅ | ✅ | Sarvam / Google |
| Odia | `or` | — *(routed)* | ✅ | ✅ | Sarvam / Google |

---

## 📡 Key API Endpoints

- `GET /health/` — public minimal liveness probe (`{"status": "ok"}`, always `200`).
- `GET /health/ready` — **auth-gated** readiness probe (returns **`503 Service Unavailable`** when DB, FFmpeg, Whisper, or required `OFFLINE_MODE` manifest checks fail; pass `?strict_weights=true` to also require installed tier weights).
- `GET /metrics` — **auth-gated** Prometheus metrics (accepts `X-API-Key` or `METRICS_SCRAPE_TOKEN`).
- `POST /jobs/` — submit a dubbing job (`202 Accepted`, durable `queued` state).
- `GET /jobs/`, `GET /jobs/{job_id}`, `DELETE /jobs/{job_id}` — tenant/owner-scoped listing, status, and cooperative cancellation.
- `GET /jobs/{job_id}/events` — SSE live stage/progress stream.
- `GET /jobs/{job_id}/download`, `GET /jobs/{job_id}/subtitles/{srt|vtt}` — contained artifact downloads.
- `GET /voices/`, `GET /models/status`, `GET /stats` — voice catalog, offline manifest status, and persistent DB cost ledger.

---

## 🧪 Running Tests

The repository contains **576 collected tests** across **46 test files** (`40` unit, `5` integration, `1` Playwright E2E):

```bash
# Fast deterministic offline suite (matches CI gate, excludes real-model benchmarks)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest tests/unit tests/integration -m "not slow_models" --cov=vaaniflow --cov=api --cov-fail-under=80

# Include real cached ML/HF model tests
pytest -m slow_models -v

# Playwright browser E2E smoke test (requires `pip install -e ".[e2e]"`)
pytest tests/e2e -m e2e -v

# Static quality gates
ruff check vaaniflow/ api/ tests/
ruff format --check vaaniflow/ api/ tests/
mypy --check-untyped-defs --ignore-missing-imports vaaniflow/ api/
uv lock --check
```

---

## 📁 Project Structure

```text
VaniFlow/
├── vaaniflow/              # Core pipeline (12 stages), DB, worker, runtime, providers, sidecar
├── api/                    # FastAPI app, routes, auth/BOLA/rate-limit/upload middleware
├── frontend/               # Modular React + TypeScript + Vite workstation SPA (dist/index.html)
├── desktop-tauri/          # Tauri v2 desktop shell + Win32 Job Object / Unix sidecar watchdog
├── docker/                 # Hardened Dockerfile.{core,gpu,offline}, compose overlays, FFmpeg LGPL script
├── models/                 # Commercial-safe models/manifest.json with pinned SHA-256 digests
├── scripts/                # Emotion validation & PyInstaller sidecar build helpers
├── tests/                  # 46 test files (40 unit, 5 integration, 1 e2e; 576 collected tests)
├── .github/workflows/      # SHA-pinned ci.yml and release.yml
├── pyproject.toml          # Single-source metadata, extras, pytest/ruff/coverage config
├── uv.lock                 # Hash-pinned dependency lockfile
├── requirements-core.lock  # Exported SHA-256 locked slim core deps
├── requirements-neural.lock# Exported SHA-256 locked neural + diarization deps
└── requirements.txt        # Synced no-hash export from uv.lock
```

---

## ⚠️ Honest Limitations & Deferred Items (Phases 9–10)

- **MuseTalk lip-sync:** Remains an optional stub/manifest exporter until Phase 10 isolates a Python 3.10 GPU sidecar and replaces non-commercial `face-parse-bisent` (`CelebAMask-HQ`) weights.
- **Emotion detection:** Rule-based prosodic fallback runs on CPU without neural weights; `indicwav2vec_v1_hindi` is an ASR model whose embeddings use heuristic calibration rather than a labeled Indic SER classifier.
- **Enterprise cryptography & compliance (Phase 9):** TLS 1.3 + hybrid PQC (`X25519MLKEM768`), KMS `AES-256-GCM` envelope encryption, hashed `vf_` multi-key rotation, DPDP/GDPR consent ledger + crypto-shredding, and C2PA v2.2 Content Credentials / `ML-DSA` signing are planned next.
- **Multi-tenant SSO/RBAC (Phase 10):** Optional OIDC JWT auth, team workspaces, and S3/MinIO object storage are not yet implemented.
- **Local Docker daemon note:** Container images and CI workflows are syntax- and policy-verified locally, `bandit`, `pip-audit` (`core` clean; `neural` reports `pillow` + `transformers` advisories), and `cyclonedx-py` SBOM generation execute cleanly via `uv tool run`, and Tauri Rust builds/tests pass locally on Windows; full `docker build` / `trivy` / `gitleaks` / `cdxgen` execution runs in GitHub Actions where those binaries exist.

---

## 📝 License

MIT
