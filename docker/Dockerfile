# Default VaaniFlow image (aligned with hardened Profile 1: core CPU/cloud).
# For CUDA GPU builds use docker/Dockerfile.gpu.
# For air-gapped offline builds use docker/Dockerfile.offline.

FROM node:22-alpine AS frontend-builder
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS builder
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml requirements-core.lock ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip wheel --no-cache-dir --wheel-dir /wheels -r requirements-core.lock

FROM python:3.12-slim AS runtime

ARG FFMPEG_MIN_VERSION=8.1.3
ARG FFMPEG_VARIANT=btbn
ARG FFMPEG_SHA256=""

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/app/data \
    OUTPUT_DIR=/app/outputs \
    MODELS_DIR=/app/models \
    ENVIRONMENT=production \
    STRICT_PRIVACY_MODE=true

COPY docker/install_ffmpeg_lgpl.sh /tmp/install_ffmpeg_lgpl.sh
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    xz-utils \
    fonts-noto-core \
    libsndfile1 \
    && chmod +x /tmp/install_ffmpeg_lgpl.sh \
    && FFMPEG_MIN_VERSION="${FFMPEG_MIN_VERSION}" \
       FFMPEG_VARIANT="${FFMPEG_VARIANT}" \
       FFMPEG_SHA256="${FFMPEG_SHA256}" \
       FFMPEG_USE_SYSTEM_IF_PATCHED=0 \
       /tmp/install_ffmpeg_lgpl.sh \
    && rm -f /tmp/install_ffmpeg_lgpl.sh \
    && apt-get purge -y --auto-remove curl xz-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /wheels /wheels
COPY pyproject.toml requirements-core.lock ./
RUN pip install --no-cache-dir --no-index --find-links=/wheels -r requirements-core.lock \
    && rm -rf /wheels

COPY --chown=1000:1000 vaaniflow ./vaaniflow
COPY --chown=1000:1000 api ./api
COPY --chown=1000:1000 models/manifest.json ./models/manifest.json
COPY --chown=1000:1000 assets ./assets
COPY --chown=1000:1000 alembic.ini ./alembic.ini
COPY --from=frontend-builder --chown=1000:1000 /frontend/dist ./frontend/dist

RUN pip install --no-cache-dir --no-deps . \
    && useradd -m -u 1000 -s /usr/sbin/nologin vaaniflow \
    && mkdir -p /app/data /app/outputs /app/models \
    && chown -R vaaniflow:vaaniflow /app \
    && chown -R vaaniflow:vaaniflow /app/data /app/outputs

USER vaaniflow

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/', timeout=3)"]

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
