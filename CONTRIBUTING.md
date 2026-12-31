# Contributing to VaaniFlow

Thank you for helping improve VaaniFlow! Contributions of all sizes are welcome — from bug fixes and Indic pronunciation entries to real-hardware `vaaniflow-bench` runs.

## Quick Setup

```bash
git clone https://github.com/Eternalcodertanishq3/VaniFlow.git
cd VaniFlow
cp .env.example .env

# Slim core + dev tools (no torch/demucs required for fast tests)
pip install -e ".[core,dev]"
```

Optional extras:
- `pip install -e ".[neural]"` — `torch`, `torchaudio`, `demucs`, `transformers`, `sentence-transformers`
- `pip install -e ".[diarization]"` — `pyannote.audio`, `speechbrain`
- `pip install -e ".[e2e]"` — Playwright browser E2E tests
- `pip install -e ".[security]"` — `pip-audit`, `bandit`, `cyclonedx-bom`

## Branch & Pull Request Workflow

1. Create a feature branch from `main` (e.g., `feat/...`, `fix/...`, `docs/...`, `bench/...`).
2. Keep changes focused and small. Do not commit `.env`, API keys, tokens, or raw audio/video fixtures under `benchmarks/data/`.
3. Run the local quality gates before opening a PR:

```bash
ruff check vaaniflow/ api/ tests/
ruff format --check vaaniflow/ api/ tests/
mypy --check-untyped-defs --ignore-missing-imports vaaniflow/ api/
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest tests/unit tests/integration -m "not slow_models" --cov=vaaniflow --cov=api --cov-fail-under=80
```

If you touch `frontend/`:
```bash
npm --prefix frontend run build
```

If you touch `pyproject.toml` dependencies, refresh the lockfile and verify:
```bash
uv lock --check
```

4. Open a PR against `main` using the PR template. All GitHub Actions checks must pass before merge.

## Benchmark Contributions (`vaaniflow-bench`)

Hardware diversity is one of the most valuable contributions you can make (Apple Silicon MPS, CPU-only laptops, 8–24 GB GPUs):

1. Only submit **real, measured runs** — never fabricated, extrapolated, or placeholder numbers.
2. Document your exact GPU/CPU, RAM, OS, `WHISPER_DEVICE`, `WHISPER_COMPUTE_TYPE`, dataset, sample count (`n`), and failures/timeouts honestly.
3. Never commit downloaded audio files or secrets. Open an issue with the **Benchmark Submission** template or a PR under `benchmarks/reports/`.

See [`benchmarks/README.md`](benchmarks/README.md) for reproduction commands.

## Good Places to Start

- Adding/improving Indic pronunciation entries in `vaaniflow/pronunciation/indian_lexicon.py`
- Submitting `vaaniflow-bench` reports on new hardware (CPU, Apple Silicon M-series, RTX 3060/4090, etc.)
- Adding unit tests and documentation for edge cases in Indic scripts (`hi`, `bn`, `te`, `mr`, `ta`, `gu`, `kn`, `ml`, `pa`, `or`)
- Helping reproduce and diagnose provider flakiness or subtitle wrapping edge cases

## Reporting Security Issues

Please do **not** open public issues for security vulnerabilities. See [`SECURITY.md`](SECURITY.md).
