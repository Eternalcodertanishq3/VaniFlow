"""
Phase 8 verification tests covering:
- /health/ready HTTP 503 readiness semantics (P2-19)
- Container hardening & tiered Dockerfiles + compose topology (P2-19, P2-20)
- CI/Release workflows: 40-char SHA-pinned Actions, 3.11/3.12 matrix, no mypy || true (P2-16, P2-20)
- Single-source packaging metadata & version parity (P2-18)
- Desktop sidecar loopback enforcement & parent-PID watchdog (P2-20)
- Tauri v2 desktop configuration & generated icons (P2-20)
"""

from __future__ import annotations

import json
import re
import threading
import tomllib
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import yaml
from fastapi.testclient import TestClient

import vaaniflow
from api.main import create_app
from vaaniflow.config import Settings
from vaaniflow.sidecar import (
    build_parser,
    merge_cors_origins,
    start_parent_watchdog,
    validate_sidecar_host,
)

ROOT = Path(__file__).resolve().parent.parent.parent
SHA_PIN_RE = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")


def _extract_uses_refs(obj: object) -> list[str]:
    refs: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "uses" and isinstance(v, str):
                refs.append(v)
            else:
                refs.extend(_extract_uses_refs(v))
    elif isinstance(obj, list):
        for item in obj:
            refs.extend(_extract_uses_refs(item))
    return refs


def test_packaging_single_source_metadata_and_version_parity():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]

    assert project["version"] == vaaniflow.__version__ == "2.0.0"
    deps_lower = [d.lower() for d in project["dependencies"]]
    assert not any(d.startswith("ffmpeg-python") for d in deps_lower)
    assert any(d.startswith("spacy>=3.8") for d in deps_lower)
    assert not any(d.startswith("redis[asyncio]") for d in deps_lower)

    extras = project["optional-dependencies"]
    for name in ("core", "neural", "diarization", "dev", "e2e", "security"):
        assert name in extras, f"Missing optional extra [{name}]"

    for fname in ("uv.lock", "requirements-core.lock", "requirements-neural.lock", "requirements.txt"):
        assert (ROOT / fname).is_file(), f"Missing lockfile/requirements: {fname}"
    assert "--hash=sha256:" in (ROOT / "requirements-core.lock").read_text(encoding="utf-8")
    assert "--hash=sha256:" in (ROOT / "requirements-neural.lock").read_text(encoding="utf-8")


def test_dockerignore_excludes_secrets_and_artifacts():
    lines = [
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    for required in (".env", ".env.*", ".git", "outputs/", "data/", "AUDIT_REPORT/", "tests/"):
        assert required in lines, f".dockerignore missing entry: {required}"


@pytest.mark.parametrize(
    "dockerfile_name",
    ["Dockerfile", "Dockerfile.core", "Dockerfile.gpu", "Dockerfile.offline"],
)
def test_tiered_dockerfiles_are_hardened(dockerfile_name: str):
    text = (ROOT / "docker" / dockerfile_name).read_text(encoding="utf-8")
    assert "USER vaaniflow" in text
    assert "HEALTHCHECK " in text
    assert '"--workers", "1"' in text
    assert "--workers 4" not in text
    assert '"--workers", "4"' not in text
    assert "install_ffmpeg_lgpl.sh" in text
    assert "8.1.3" in text
    assert "chown -R vaaniflow:vaaniflow /app" in text
    assert "requirements.txt" not in text, f"{dockerfile_name} should use locked files, not requirements.txt"

    if dockerfile_name == "Dockerfile.gpu":
        assert "ensurepip" in text, "Dockerfile.gpu must bootstrap pip for deadsnakes python3.12"
    if dockerfile_name == "Dockerfile.offline":
        assert "OFFLINE_MODE=true" in text
        assert "HF_HUB_OFFLINE=1" in text
        assert "TRANSFORMERS_OFFLINE=1" in text
        assert "STRICT_PRIVACY_MODE=true" in text


def test_docker_compose_topology_and_overlays():
    compose = yaml.safe_load((ROOT / "docker" / "docker-compose.yml").read_text(encoding="utf-8"))
    assert "version" not in compose
    services = compose["services"]
    assert {"api", "worker", "redis"}.issubset(services.keys())

    api_svc = services["api"]
    assert api_svc["depends_on"]["redis"]["condition"] == "service_healthy"
    assert "healthcheck" in api_svc
    assert api_svc["ports"] == ["127.0.0.1:8000:8000"]
    assert "no-new-privileges:true" in api_svc["security_opt"]
    assert api_svc["deploy"]["resources"]["limits"]["memory"]
    assert any("VAANIFLOW_API_KEY" in e for e in api_svc["environment"])

    worker_svc = services["worker"]
    assert worker_svc["depends_on"]["redis"]["condition"] == "service_healthy"
    assert worker_svc["depends_on"]["api"]["condition"] == "service_healthy"
    assert "no-new-privileges:true" in worker_svc["security_opt"]

    redis_svc = services["redis"]
    assert "ports" not in redis_svc, "Redis must not expose host port 6379"
    assert "healthcheck" in redis_svc

    gpu = yaml.safe_load((ROOT / "docker" / "docker-compose.gpu.yml").read_text(encoding="utf-8"))
    assert gpu["services"]["api"]["build"]["dockerfile"] == "docker/Dockerfile.gpu"
    offline = yaml.safe_load((ROOT / "docker" / "docker-compose.offline.yml").read_text(encoding="utf-8"))
    assert offline["networks"]["offline_internal"]["internal"] is True


@pytest.mark.parametrize("workflow_name", ["ci.yml", "release.yml"])
def test_github_workflows_pin_shas_and_enforce_gates(workflow_name: str):
    path = ROOT / ".github" / "workflows" / workflow_name
    raw = path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw)

    uses_refs = _extract_uses_refs(parsed)
    assert len(uses_refs) >= 4
    for ref in uses_refs:
        assert SHA_PIN_RE.match(ref), f"Action not pinned to 40-char commit SHA in {workflow_name}: {ref}"

    if workflow_name == "ci.yml":
        assert "|| true" not in raw
        assert '"3.11"' in raw and '"3.12"' in raw
        assert "ruff check vaaniflow/ api/ tests/" in raw
        assert "ruff format --check vaaniflow/ api/ tests/" in raw
        assert "mypy --check-untyped-defs" in raw
        assert "--cov-fail-under=80" in raw
        assert "pip-audit" in raw
        assert "bandit" in raw
        assert "cyclonedx-py" in raw
        assert "--sv 1.5" in raw
        assert "--schema-version" not in raw
        assert "sbom.spdx.json" in raw
        assert "cargo test --lib" in raw
    else:
        assert "docker/Dockerfile.core" in raw
        assert "docker/Dockerfile.gpu" in raw
        assert "docker/Dockerfile.offline" in raw
        assert "cosign sign-blob" in raw
        assert "build_sidecar.py" in raw
        assert "tauri.bundle.conf.json" in raw
        assert "tauri-desktop-release" in parsed["jobs"]


def test_health_ready_returns_503_when_required_dependencies_fail(tmp_path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    data_dir.mkdir()
    out_dir.mkdir()

    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        ENVIRONMENT="development",
        VAANIFLOW_API_KEY="ready-test-key",
        OFFLINE_MODE=False,
        DATA_DIR=str(data_dir),
        OUTPUT_DIR=str(out_dir),
        DATABASE_URL=f"sqlite+aiosqlite:///{(data_dir / 'ready.db').as_posix()}",
    )
    app = create_app(cfg)
    headers = {"X-API-Key": "ready-test-key"}

    with TestClient(app, base_url="http://localhost", headers=headers) as client:
        # Missing FFmpeg -> 503 degraded, while /health/ remains 200
        with patch("api.routes.health.shutil.which", return_value=None):
            resp = client.get("/health/ready")
            assert resp.status_code == 503
            body = resp.json()
            assert body["status"] == "degraded"
            assert body["checks"]["ffmpeg"]["available"] is False
            assert body["checks"]["ffmpeg"]["required"] is True
        assert client.get("/health/").status_code == 200

        # Database unreachable -> 503 degraded
        with patch.object(app.state.container.db_manager, "ping", new=AsyncMock(return_value=False)):
            resp_db = client.get("/health/ready")
            assert resp_db.status_code == 503
            assert resp_db.json()["checks"]["database"]["available"] is False

        # Whisper missing -> 503 degraded
        with patch("api.routes.health._check_whisper", new=AsyncMock(return_value=False)):
            resp_w = client.get("/health/ready")
            assert resp_w.status_code == 503
            assert resp_w.json()["checks"]["whisper"]["available"] is False


def test_health_ready_offline_manifest_and_strict_weights_503(tmp_path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    data_dir.mkdir()
    out_dir.mkdir()
    missing_manifest = tmp_path / "does_not_exist.json"

    cfg_missing = Settings(
        _env_file=None,  # type: ignore[call-arg]
        ENVIRONMENT="development",
        VAANIFLOW_API_KEY="offline-ready-key",
        OFFLINE_MODE=True,
        MODEL_MANIFEST_PATH=str(missing_manifest),
        DATA_DIR=str(data_dir),
        OUTPUT_DIR=str(out_dir),
        DATABASE_URL=f"sqlite+aiosqlite:///{(data_dir / 'off1.db').as_posix()}",
    )
    app_missing = create_app(cfg_missing)
    with TestClient(app_missing, base_url="http://localhost", headers={"X-API-Key": "offline-ready-key"}) as client:
        resp = client.get("/health/ready")
        assert resp.status_code == 503
        assert resp.json()["checks"]["models_manifest"]["available"] is False

    cfg_valid = Settings(
        _env_file=None,  # type: ignore[call-arg]
        ENVIRONMENT="development",
        VAANIFLOW_API_KEY="offline-ready-key",
        OFFLINE_MODE=True,
        MODELS_DIR=str(tmp_path / "empty_models"),
        DATA_DIR=str(data_dir),
        OUTPUT_DIR=str(out_dir),
        DATABASE_URL=f"sqlite+aiosqlite:///{(data_dir / 'off2.db').as_posix()}",
    )
    app_valid = create_app(cfg_valid)
    with TestClient(app_valid, base_url="http://localhost", headers={"X-API-Key": "offline-ready-key"}) as client:
        resp_default = client.get("/health/ready")
        assert resp_default.status_code == 200
        assert resp_default.json()["models_manifest"]["tier_weights_installed"] is False

        resp_strict = client.get("/health/ready?strict_weights=true")
        assert resp_strict.status_code == 503
        assert resp_strict.json()["checks"]["models_manifest"]["available"] is False


def test_sidecar_loopback_validation_and_parent_watchdog():
    assert validate_sidecar_host("127.0.0.1") == "127.0.0.1"
    assert validate_sidecar_host("localhost") == "localhost"
    assert validate_sidecar_host("::1") == "::1"
    with pytest.raises(ValueError, match="non-loopback"):
        validate_sidecar_host("0.0.0.0")
    assert validate_sidecar_host("0.0.0.0", allow_non_loopback=True) == "0.0.0.0"

    args = build_parser().parse_args(["--host", "127.0.0.1", "--port", "9001", "--parent-pid", "1234", "--no-worker"])
    assert args.port == 9001
    assert args.parent_pid == 1234
    assert args.no_worker is True

    exited = threading.Event()
    checks = iter([True, True, False])
    thread = start_parent_watchdog(
        parent_pid=999999,
        on_parent_exit=exited.set,
        poll_interval_seconds=0.01,
        alive_checker=lambda _pid: next(checks, False),
    )
    assert exited.wait(timeout=1.0)
    thread.join(timeout=1.0)

    merged_cors = merge_cors_origins("http://127.0.0.1:8000,*")
    assert "http://tauri.localhost" in merged_cors
    assert "https://tauri.localhost" in merged_cors
    assert "tauri://localhost" in merged_cors
    assert "*" not in merged_cors


def test_sidecar_cors_allows_tauri_webview_origin(tmp_path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    data_dir.mkdir()
    out_dir.mkdir()
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        ENVIRONMENT="development",
        VAANIFLOW_API_KEY="tauri-cors-key",
        OFFLINE_MODE=True,
        DATA_DIR=str(data_dir),
        OUTPUT_DIR=str(out_dir),
        DATABASE_URL=f"sqlite+aiosqlite:///{(data_dir / 'cors.db').as_posix()}",
        CORS_ORIGINS=merge_cors_origins(None),
    )
    app = create_app(cfg)
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        for origin in ("http://tauri.localhost", "tauri://localhost"):
            resp = client.options(
                "/config",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "GET",
                    "Access-Control-Request-Headers": "X-API-Key",
                },
            )
            assert resp.status_code == 200
            assert resp.headers.get("access-control-allow-origin") == origin


def test_tauri_desktop_config_and_assets():
    tauri_dir = ROOT / "desktop-tauri" / "src-tauri"
    conf = json.loads((tauri_dir / "tauri.conf.json").read_text(encoding="utf-8"))
    assert conf["version"] == vaaniflow.__version__
    assert conf["build"]["frontendDist"] == "../../frontend/dist"
    assert "frame-ancestors 'none'" in conf["app"]["security"]["csp"]
    assert "script-src 'self'" in conf["app"]["security"]["csp"]
    for icon_rel in conf["bundle"]["icon"]:
        icon_path = tauri_dir / icon_rel
        assert icon_path.is_file() and icon_path.stat().st_size > 100
    assert (tauri_dir / "src" / "watchdog.rs").is_file()
    assert (tauri_dir / "src" / "sidecar.rs").is_file()
    assert (tauri_dir / "Cargo.toml").is_file()
    bundle_conf = json.loads((tauri_dir / "tauri.bundle.conf.json").read_text(encoding="utf-8"))
    assert "binaries/vaaniflow-sidecar" in bundle_conf["bundle"]["externalBin"]
    assert (ROOT / "scripts" / "build_sidecar.py").is_file()
