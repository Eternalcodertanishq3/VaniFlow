# VaaniFlow Architectural Roadmap (Synced with Phase 1–8 State)

## Completed Through Phase 8
- **Correctness, Security & Persistence (Phases 1–3):** `StrEnum` serialization, fail-closed auth (`VAANIFLOW_API_KEY`), BOLA ownership, UUIDv4 validation, path containment, `STRICT_PRIVACY_MODE`, FFmpeg `-protocol_whitelist file,pipe`, SQLite WAL + Alembic durability, dedicated worker process, cooperative cancellation, and artifact GC.
- **Offline-First Local AI Core (Phase 4):** Commercial-safe manifest (`models/manifest.json`) with SHA-256 verification, `vaaniflow models` CLI, hardware profiler, VRAM stage lease manager, `faster-whisper`, `IndicConformer-600M`, `IndicTrans2`, `indic-parler-tts`, `Kokoro`, and `Piper`.
- **Multi-Speaker Diarization, Cloning & Indic NLP (Phase 5):** Speaker diarization (`SPEAKER_00`..`SPEAKER_N`), persistent `SpeakerProfile` voice casting, consented voice cloning (`IndicF5` / `Chatterbox`), forced alignment, code-switch normalization, glossary locking, and Indic pronunciation hints.
- **Long-Form (30–120m) Streaming & Performance (Phase 6):** Streaming uploads, chunked ambient separation, concat-demuxer stitching, bounded provider concurrency, and CPS-wrapped subtitles.
- **Workstation Web UI & WCAG 2.2 AA (Phase 7):** Modular React/TypeScript/Vite workstation SPA (`frontend/dist/index.html`) with SSE progress, models/hardware status, segment editor, and WCAG 2.2 AA compliance (Lighthouse 100/100 across all 4 views).
- **Testing, CI/CD & Tiered Packaging (Phase 8):** Hardened SHA-pinned GitHub Actions (Python `3.11`/`3.12` matrix + Windows smoke, `ruff`, `mypy`, `pip-audit`, `bandit`, `gitleaks`, `trivy`, CycloneDX/SPDX SBOM), single-source `pyproject.toml` + `uv.lock`, HTTP `503` `/health/ready` probe, hardened `core`/`gpu`/`offline` Dockerfiles with LGPL FFmpeg `>= 8.1.3`, and Tauri v2 desktop wrapper (`desktop-tauri/`).

## Planned Next (Phases 9–10)
1. **Commercial Cryptography, NIST PQC & Provenance (Phase 9):** TLS 1.3 + `X25519MLKEM768`, KMS `AES-256-GCM` envelope encryption with 90-day rotation, hashed `vf_` API keys, DPDP/GDPR biometric consent ledger + crypto-shredding erasure, C2PA v2.2 Content Credentials, audio watermarking, and `ML-DSA`/`SLH-DSA` signing.
2. **Commercial-Safe Lip-Sync Sidecar (Phase 10):** Isolated Python 3.10 GPU sidecar for `MuseTalk v1.5` replacing NC-tainted `face-parse-bisent` with Apache-2.0 MediaPipe FaceMesh, plus multi-face active-speaker tracking and chunked long-form lip-sync.
3. **Multi-Tenant Team Studio (Phase 10):** Optional OIDC/SSO JWT auth, RBAC roles (`viewer`/`editor`/`producer`/`admin`), PostgreSQL + S3/MinIO object storage, shared team glossaries, and HITL review sign-off.
