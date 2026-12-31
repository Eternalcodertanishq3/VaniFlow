# Changelog

All notable changes to VaaniFlow are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [2.0.0] — Unreleased (Release Prep)

> **Scope note:** VaaniFlow does not train foundation speech or translation weights from scratch. v2.0.0 delivers the **systems layer** around open-weight and optional cloud models — offline orchestration inside a 6 GB VRAM budget, durable workers, security/compliance controls, C2PA v2.2 provenance, and reproducible Indic benchmarks.

### Added

#### Benchmark-Backed Whisper Language Routing
- Added `WHISPER_BENCHMARK_LANGUAGE_OVERRIDES` (`{"ta": "medium"}`) and `WHISPER_LANGUAGE_ROUTING_ENABLED` (default `true`) in `vaaniflow/config.py`.
- On Tier 2 / Tier 3 GPUs, Tamil (`ta`) automatically routes to Whisper `medium` (`50.67%` WER / `13.66%` CER vs `64.00%` / `22.01%` on `large-v3-turbo` in FLEURS `n=25` RTX 4050 testing), while `en`, `hi`, and `bn` stay on `large-v3-turbo` (`1.48×–5.68×` faster).
- Tier 1 CPU (`small`), explicit `WHISPER_MODEL_SIZE`, and explicit `WhisperProvider(model_size=...)` overrides remain strictly respected.
- Long-lived `WhisperProvider` instances now track `_loaded_model_size` and switch models cleanly when the language changes, with `_unload_stage_object` resetting it on VRAM eviction.
- In `OFFLINE_MODE=true`, if auto-routed `medium` is not cached locally, `WhisperProvider` logs a warning and falls back to manifest-verified `large-v3-turbo` instead of failing air-gapped jobs.
- Pipeline VRAM leases now report `("faster-whisper-medium", 2.3)` for routed Tamil jobs and `("faster-whisper-large-v3-turbo", 2.5)` for `en`/`hi`/`bn`.

#### Offline-First Local AI Core (Phase 4, PR #2)
- `OFFLINE_MODE=true` with SHA-256 verified `models/manifest.json` and `vaaniflow models` CLI.
- 3-tier `HardwareProfiler` (`tier1` CPU, `tier2` 6–14.9 GB GPU, `tier3` ≥15 GB GPU) and `StageModelLeaseManager` for VRAM-budgeted load/eviction.
- Local provider integrations: `faster-whisper`, `IndicConformer-600M` (Odia `or` routing), `IndicTrans2`, `indic-parler-tts`, `Kokoro`, `Piper`, and chunked `HTDemucs` ambient preservation.

#### Multi-Speaker, Indic NLP & Long-Form Streaming (Phases 5–6, PR #2)
- Local speaker diarization (`SPEAKER_00`..`SPEAKER_N`), persistent `SpeakerProfile` voice casting, consented voice cloning hooks (`IndicF5` / `Chatterbox`), and forced word alignment.
- Code-switch normalization, glossary locking, and Indian pronunciation lexicon (54 Latin-script + 11 Indic-script entries).
- Streaming uploads, chunked ambient separation, concat-demuxer stitching, bounded provider concurrency, and CPS-wrapped SRT/VTT/burn-in subtitles.

#### Durable Worker, Workstation UI & Packaging (Phases 3, 7 & 8, PR #2)
- SQLite WAL + Alembic relational persistence (PostgreSQL-ready via `DATABASE_URL`) with a separate `python -m vaaniflow.worker` process, heartbeat lease fencing, cooperative cancellation, checkpoint resume, and artifact GC.
- Animated React/TypeScript/Vite workstation SPA (`frontend/dist/index.html`, zero runtime CDNs, WCAG 2.2 AA) with SSE progress, segment editor, and models/hardware panel.
- Tauri v2 desktop wrapper (`desktop-tauri/`) with Win32 Job Object / Unix watchdog sidecar lifecycle.
- Hardened `core`/`gpu`/`offline` Dockerfiles (non-root user, LGPL FFmpeg `>= 8.1.3`), hash-pinned `uv.lock` + `requirements-core.lock` + `requirements-neural.lock`, and SHA-pinned GitHub Actions CI/Release workflows (tests, `ruff`, `mypy`, `pip-audit`, `bandit`, `gitleaks`, `trivy`, CycloneDX/SPDX SBOM, Tauri builds).

#### Enterprise Crypto, Consent & Provenance (Phase 9, PR #3)
- Outbound TLS 1.3 `SSLContext` + Caddy/Nginx TLS 1.3 & hybrid PQC (`X25519MLKEM768`) proxy templates (`docker/docker-compose.prod.yml`).
- Streaming chunked `AES-256-GCM` envelope encryption (`vaaniflow/crypto/envelope.py`) with unique nonces, AAD binding, and key rotation.
- Hashed `vf_` multi-key API auth (`vaaniflow/crypto/api_keys.py`) with expiry and revocation.
- DPDP/GDPR consent ledger and cryptographic erasure routes (`/compliance/*`, Alembic migration `0003`), plus `ENTERPRISE_ZERO_RETENTION` gating.
- Detached signed C2PA v2.2 manifests (`vaaniflow/provenance/c2pa_signer.py`) and high-SNR spread-spectrum WAV audio watermarking (`vaaniflow/provenance/watermark.py`).

#### Real-Media Benchmark Harness & Documentation (PR #4, PR #5)
- Added `vaaniflow-bench` CLI with deterministic bootstrap 95% CIs, VRAM tracking, and PNG/SVG chart generation.
- Published real Google FLEURS (CC BY 4.0, `n=25`/lang, 125 clips) RTX 4050 GPU benchmarks and 22 PNG/SVG charts comparing Whisper `medium` vs `large-v3-turbo` and `Sarvam mayura:v1`.
- Added animated SVG architecture/pipeline diagrams and an honest-scope callout in `README.md`.

#### Community & Release Prep
- Added `CONTRIBUTING.md`, `SECURITY.md`, GitHub issue templates (bug report, feature request, benchmark submission), and `.github/PULL_REQUEST_TEMPLATE.md`.

### Changed
- Upgraded `transformers>=5.25.0` (clearing `CVE-2026-145808` in `requirements-core.lock`).
- Tightened `StrEnum` models, translation/TTS provider contracts, emotion source-language routing, and bounded retry/cleanup semantics (Phase 1, PR #2).

### Security
- Fail-closed `VAANIFLOW_API_KEY` authentication with constant-time compare, BOLA ownership checks, UUIDv4 validation, managed path containment, `TrustedHostMiddleware`, strict CORS/CSP headers, magic-byte upload checks, FFmpeg `-protocol_whitelist file,pipe`, subtitle escaping, rate/concurrency limits, and `STRICT_PRIVACY_MODE=true` blocking silent `gtx`/`gTTS` egress (Phase 2, PR #2).

### Known Limitations
- **Gated AI4Bharat weights (`HF_TOKEN`):** Offline `IndicConformer-600M` (Odia `or` and improved Bengali `bn`), `IndicTrans2`, and `IndicParler` TTS require accepting Hugging Face model licenses and setting `HF_TOKEN`.
- **`faster-whisper-medium` manifest entry:** Routed automatically on Tier 2/3 GPUs when online or locally cached, with safe fallback to manifest-verified `large-v3-turbo` when uncached offline; not yet SHA-256 pinned in `models/manifest.json`.
- **Optional neural lock advisory:** `requirements-core.lock` has 0 known advisories; optional `requirements-neural.lock` currently pins `pillow==13.0.0` pending upstream fix.
- **MuseTalk lip-sync:** Optional manifest stub until a commercial-safe Python 3.10 GPU sidecar replaces `face-parse-bisent`.
- **Sarvam `en→hi` transient 500s:** Observed intermittently in FLEURS `n=25` runs (reported honestly in `benchmarks/reports/`).
- **Multi-tenant SSO/RBAC & S3/MinIO storage:** Deferred beyond v2.0.0.
