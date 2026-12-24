#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export VAANIFLOW_DISABLE_DOTENV=1
export REDIS_URL="${REDIS_URL:-redis://127.0.0.1:6399}"

python -B -m pytest tests/ -p no:cacheprovider "$@"
