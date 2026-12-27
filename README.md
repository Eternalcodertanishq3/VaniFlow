<p align="center">
  <img src="assets/hero-banner.svg" alt="VaaniFlow — Local-first multilingual AI dubbing workstation" width="100%">
</p>

<p align="center">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%20%7C%203.12-3B82F6.svg" alt="Python 3.11 | 3.12"></a>
  <a href="#-running-tests"><img src="https://img.shields.io/badge/tests-665%20collected%20%C2%B7%2084.5%25%20cov-10B981.svg" alt="665 tests collected, 84.5% coverage"></a>
  <a href="#-real-benchmarks-vaaniflow-bench"><img src="https://img.shields.io/badge/benchmarks-FLEURS%20n%3D25%2Flang-0F766E.svg" alt="FLEURS n=25/lang benchmarks"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/version-2.0.0-F59E0B.svg" alt="Version 2.0.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-EAB308.svg" alt="License: MIT"></a>
</p>

# 🎙️ VaaniFlow

**Local-first, offline-capable multilingual async dubbing workstation** for **English + 10 Indian languages** (`hi`, `bn`, `te`, `mr`, `ta`, `gu`, `kn`, `ml`, `pa`, `or`), with optional cloud burst providers and enterprise-grade cryptographic provenance.

> **What VaaniFlow actually builds (honest scope):** VaaniFlow does not train foundation speech or translation weights from scratch. It engineers the **systems layer around them** — a local-first, offline-capable dubbing platform that orchestrates open-weight and cloud ASR/MT/TTS/separation models inside a **6 GB VRAM budget**, with durable crash-resumable workers, multi-speaker continuity, streaming `AES-256-GCM` encryption, DPDP/GDPR consent & erasure, C2PA v2.2 signed provenance, and a reproducible Indic benchmark harness (`vaaniflow-bench`).

<p align="center">
  <img src="assets/pipeline-flow.svg" alt="VaaniFlow 12-stage streaming dubbing pipeline" width="100%">
</p>

<p align="center">
  <img src="assets/architecture-offline-hybrid.svg" alt="VaaniFlow Zero-Egress Offline vs Hybrid Cloud Burst Architecture" width="100%">
</p>

---

## ✨ Key Capabilities (Phases 1–9)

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
| **Enterprise Crypto, Compliance & Provenance *(Phase 9, merged in PR #3)*** | TLS 1.3 + hybrid PQC (`X25519MLKEM768`) reverse-proxy configs (`docker/caddy/Caddyfile.pqc`, `docker/nginx/vaaniflow-tls13.conf`, `docker/docker-compose.prod.yml`), KMS `AES-256-GCM` envelope encryption (`vaaniflow/crypto/envelope.py`), hashed `vf_` multi-key rotation (`vaaniflow/crypto/api_keys.py`), DPDP/GDPR consent ledger & crypto-shredding (`vaaniflow/compliance/`, `api/routes/compliance.py`, migration `0003`), and C2PA v2.2 Content Credentials / `ML-DSA` signing + audio watermarking (`vaaniflow/provenance/`). |

---

## 📊 Real Benchmarks (`vaaniflow-bench`)

Zero fabricated or placeholder numbers. Every value below comes from real parallel **Google FLEURS (CC BY 4.0)** human speech (`n=25` clips/language, **125 clips total** across `en`, `hi`, `ta`, `bn`, `or`) evaluated on an **`NVIDIA GeForce RTX 4050 Laptop GPU` (6.0 GiB VRAM)** with `cuda/float16`, untimed CUDA warmup, deterministic bootstrap 95% CIs (`1,000` resamples, `seed=42`), and `nvidia-smi` memory tracking.

<p align="center">
  <img src="benchmarks/reports/charts/fleurs_n25_turbo_dashboard_summary.png" alt="VaaniFlow FLEURS n=25 Benchmark Dashboard (large-v3-turbo vs Sarvam mayura:v1)" width="100%">
</p>

### 1. Offline ASR: `faster-whisper large-v3-turbo` vs `medium` (Identical `n=25`/lang Subset)

| Language | `medium` WER (micro) | `large-v3-turbo` WER (micro) | `medium` CER (micro) | `large-v3-turbo` CER (micro) | `medium` RTF | `large-v3-turbo` RTF | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| **English (`en`, n=25)** | 4.91% | **4.52%** | 2.45% | **2.08%** | 0.149× | **0.101×** | **1.48× faster** |
| **Hindi (`hi`, n=25)** | 34.26% | **27.87%** | 12.70% | **9.03%** | 0.325× | **0.152×** | **2.14× faster** |
| **Tamil (`ta`, n=25)** | **50.67%** | 64.00% | **13.66%** | 22.01% | 0.558× | **0.226×** | **2.46× faster** |
| **Bengali (`bn`, n=25)** | 108.14% | **83.20%** | 58.43% | **31.84%** | 1.033× | **0.182×** | **5.68× faster** |
| **Odia (`or`, n=25)** | *unavail* | *unavail* | *unavail* | *unavail* | — | — | Needs gated `IndicConformer-600M` |

*Peak GPU memory (`nvidia-smi`, sampled before/during/after run): `2381 MiB` (`large-v3-turbo`) / `2253 MiB` (`medium`) — fits comfortably in **6 GB VRAM**. Cold model load & CUDA warmup are excluded from per-clip `end_to_end_rtf`, and reused local ASR latency is included in hybrid `end_to_end_rtf` (`0.27×–0.43×`). Notice the honest Tamil trade-off: `large-v3-turbo`'s 4-layer decoder is **1.5×–5.7× faster** and improves `en`/`hi`/`bn`, while `medium`'s 32-layer decoder remains more accurate on agglutinative Tamil (`ta`).*

<p align="center">
  <img src="benchmarks/reports/charts/fleurs_n25_medium_vs_turbo.png" alt="Whisper medium vs large-v3-turbo accuracy and speedup comparison on FLEURS n=25" width="100%">
</p>

### 2. Hybrid Translation: `Sarvam mayura:v1` (Oracle Reference Transcripts)

| Direction | Clips Scored | Mean chrF++ (0–100) | 95% Bootstrap CI | Mean Latency | Offline `IndicTrans2` |
|---|---:|---:|---:|---:|---|
| **`en → hi`** | 15 / 25 *(10 HTTP 500s)* | **53.65** | `[46.15, 61.75]` | 1,851 ms *(incl. retries)* | *unavail (gated `HF_TOKEN`)* |
| **`hi → en`** | 25 / 25 | **57.51** | `[52.62, 62.03]` | 1,224 ms | *unavail (gated `HF_TOKEN`)* |
| **`ta → en`** | 25 / 25 | **52.97** | `[48.89, 57.35]` | 1,153 ms | *unavail (gated `HF_TOKEN`)* |
| **`bn → en`** | 25 / 25 | **61.64** | `[54.68, 68.40]` | 1,091 ms | *unavail (gated `HF_TOKEN`)* |
| **`or → en`** | 25 / 25 | **54.01** | `[49.20, 59.80]` | 1,148 ms | *unavail (gated `HF_TOKEN`)* |

- Full reports & reproduction commands: [`benchmarks/README.md`](benchmarks/README.md) · [`fleurs-n25-large-v3-turbo-gpu.md`](benchmarks/reports/fleurs-n25-large-v3-turbo-gpu.md) · [`fleurs-n25-medium-vs-turbo.md`](benchmarks/reports/fleurs-n25-medium-vs-turbo.md) · [`fleurs-offline-vs-hybrid-gpu.md` (pilot `n=5`)](benchmarks/reports/fleurs-offline-vs-hybrid-gpu.md).
- Reproduce on GPU: `WHISPER_DEVICE=cuda WHISPER_COMPUTE_TYPE=float16 vaaniflow-bench run --manifest benchmarks/data/fleurs_n25/manifest.json --profiles offline,hybrid --allow-cloud --warmup-asr --whisper-model large-v3-turbo --stages asr,mt`
- **Still pending gated `HF_TOKEN`:** AI4Bharat `IndicConformer-600M` (Odia `or` & stronger Bengali `bn` ASR), offline `IndicTrans2`, and `IndicParler` TTS.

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

### Docker Profiles (`core`, `gpu`, `offline`, `prod`)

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

# Profile 4: Production TLS 1.3 + hybrid PQC edge proxy
docker compose -f docker/docker-compose.yml -f docker/docker-compose.prod.yml up --build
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
- `/compliance/*` — Phase 9 DPDP/GDPR consent recording, audit export, and crypto-shredding erasure routes.

---

## 🧪 Running Tests

The repository contains **665 collected tests** across **52 test files** (`45` unit, `6` integration, `1` Playwright E2E) with **84.53% coverage** on the fast offline suite:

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
├── vaaniflow/              # Core pipeline (12 stages), bench harness, crypto, compliance, provenance, DB, worker
├── api/                    # FastAPI app, routes (incl. compliance), auth/BOLA/rate-limit/upload middleware
├── frontend/               # Modular React + TypeScript + Vite workstation SPA (dist/index.html)
├── desktop-tauri/          # Tauri v2 desktop shell + Win32 Job Object / Unix sidecar watchdog
├── docker/                 # Hardened Dockerfile.{core,gpu,offline}, compose overlays (incl. prod TLS/PQC), FFmpeg LGPL
├── models/                 # Commercial-safe models/manifest.json with pinned SHA-256 digests
├── benchmarks/             # vaaniflow-bench docs, FLEURS fetcher, JSON/MD reports, PNG/SVG charts
├── assets/                 # Animated SVG hero banner, pipeline flow, architecture diagram, and logo
├── scripts/                # Emotion validation & PyInstaller sidecar build helpers
├── tests/                  # 52 test files (45 unit, 6 integration, 1 e2e; 665 collected tests)
├── .github/workflows/      # SHA-pinned ci.yml and release.yml
├── pyproject.toml          # Single-source metadata, extras, pytest/ruff/coverage config
├── uv.lock                 # Hash-pinned dependency lockfile
├── requirements-core.lock  # Exported SHA-256 locked slim core deps
├── requirements-neural.lock# Exported SHA-256 locked neural + diarization deps
└── requirements.txt        # Synced no-hash export from uv.lock
```

---

## ⚠️ Honest Limitations & Deferred Items (Phase 10)

- **Gated AI4Bharat weights (`HF_TOKEN` empty on local host):** Offline `IndicConformer-600M` (needed for Odia `or` and lower-WER Bengali `bn`), offline `IndicTrans2`, and `IndicParler` TTS require accepting Hugging Face model licenses and setting `HF_TOKEN`.
- **Optional-neural dependency advisory (`pillow==13.0.0`):** Slim `core` dependency lock is clean; optional `neural` lock (`requirements-neural.lock` / `uv.lock`) currently pins `pillow==13.0.0` which surfaces upstream advisories in `pip-audit` (review/upgrade alongside `transformers` when updating neural extras).
- **MuseTalk lip-sync:** Remains an optional stub/manifest exporter until Phase 10 isolates a Python 3.10 GPU sidecar and replaces non-commercial `face-parse-bisent` (`CelebAMask-HQ`) weights.
- **Emotion detection:** Rule-based prosodic fallback runs on CPU without neural weights; `indicwav2vec_v1_hindi` is an ASR model whose embeddings use heuristic calibration rather than a labeled Indic SER classifier.
- **Multi-tenant SSO/RBAC (Phase 10):** Optional OIDC JWT auth, team workspaces, and S3/MinIO object storage are not yet implemented.
- **Sarvam `en→hi` transient 500s:** Across the two `n=25` benchmark runs, `hi→en`, `ta→en`, `bn→en`, and `or→en` all succeeded `25/25`, while `en→hi` returned intermittent HTTP 500s after retry (`6/25` first run, `10/25` second run; reported honestly as `n=15/25`), inflating `en→hi` mean latency (`1,851 ms` vs `~1,154 ms` on clean Indic→English calls).
- **Local Docker daemon note:** Container images and CI workflows are syntax- and policy-verified locally, `bandit`, `pip-audit`, and `cyclonedx-py` SBOM generation execute via `uv tool run`, and Tauri Rust builds/tests pass locally on Windows; full `docker build` / `trivy` / `gitleaks` / `cdxgen` execution runs in GitHub Actions.

---

## 📝 License

MIT
