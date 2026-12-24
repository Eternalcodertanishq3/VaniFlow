"""
Core resilience unit tests covering rate limiting, cooperative cancellation,
translation cache LRU/TTL fallback, and model status/pull API guards.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.middleware.rate_limit import SlidingWindowRateLimiter
from vaaniflow.cache.redis_cache import TranslationCache
from vaaniflow.cancellation import (
    CancellationToken,
    JobCancelledError,
    terminate_subprocess_tree,
)
from vaaniflow.config import Settings


def test_rate_limiter_edge_cases_pruning_and_eviction():
    limiter = SlidingWindowRateLimiter(max_keys=4)

    # Zero/negative window always allows; zero limit always denies
    assert limiter.check_and_consume("k", limit=1, window_seconds=0.0) == (True, 0)
    allowed, retry_after = limiter.check_and_consume("k", limit=0, window_seconds=10.0)
    assert allowed is False and retry_after >= 1

    # Fill past max_keys with short windows to trigger stale pruning
    for i in range(4):
        assert limiter.check_and_consume(f"u{i}", limit=2, window_seconds=0.05) == (True, 0)
    time.sleep(0.06)
    assert limiter.check_and_consume("u_new", limit=2, window_seconds=10.0) == (True, 0)

    # Fill past max_keys with active windows to trigger capacity eviction branch
    for i in range(6):
        limiter.check_and_consume(f"active_{i}", limit=5, window_seconds=60.0)
    assert len(limiter._buckets) <= 4

    # Normal rate limit exhaustion returns Retry-After >= 1
    rl = SlidingWindowRateLimiter()
    assert rl.check_and_consume("tenant:ip", limit=1, window_seconds=30.0) == (True, 0)
    denied, wait_s = rl.check_and_consume("tenant:ip", limit=1, window_seconds=30.0)
    assert denied is False and wait_s >= 1
    rl.reset()
    assert rl.check_and_consume("tenant:ip", limit=1, window_seconds=30.0) == (True, 0)


@pytest.mark.asyncio
async def test_cancellation_token_upgrade_wait_and_process_lifecycle():
    token = CancellationToken()
    assert token.is_cancelled is False
    assert token.is_user_cancelled is False

    # Non-user interruption can be upgraded to explicit user cancellation
    token.cancel("Worker shutdown", user_requested=False)
    assert token.is_cancelled is True
    assert token.is_user_cancelled is False
    token.cancel("Cancelled by user", user_requested=True)
    assert token.is_user_cancelled is True
    assert token.reason == "Cancelled by user"

    await asyncio.wait_for(token.wait_cancelled(), timeout=1.0)
    with pytest.raises(JobCancelledError, match="Cancelled by user"):
        token.raise_if_cancelled()

    # Already-exited process returns immediately from terminate_subprocess_tree
    exited_proc = MagicMock()
    exited_proc.returncode = 0
    exited_proc.pid = 12345
    await terminate_subprocess_tree(exited_proc)

    no_pid_proc = MagicMock()
    no_pid_proc.returncode = None
    no_pid_proc.pid = None
    await terminate_subprocess_tree(no_pid_proc)

    # Registering an active proc on an already-cancelled token schedules kill & unregisters cleanly
    active_proc = MagicMock()
    active_proc.returncode = None
    active_proc.pid = 999999
    with patch("vaaniflow.cancellation.terminate_subprocess_tree", new_callable=AsyncMock) as mock_term:
        token.register_process(active_proc)
        await token.cancel_and_wait_processes("done")
        token.unregister_process(active_proc)
        assert mock_term.await_count >= 1


@pytest.mark.asyncio
async def test_translation_cache_memory_lru_ttl_and_key_isolation():
    cache = TranslationCache()
    cache._max_fallback_items = 2
    cache._using_fallback = True
    cache._next_retry_ts = time.monotonic() + 300.0  # Force in-memory fallback

    k1 = cache.build_key("en", "hi", "Hello world", tenant_id="tenant_1")
    k2 = cache.build_key("en", "hi", "Hello world", tenant_id="tenant_2")
    assert k1 != k2
    assert "Hello world" not in k1

    assert await cache.set(k1, "नमस्ते", ttl=1) is True
    assert await cache.get(k1) == "नमस्ते"

    # LRU capacity eviction when inserting 3rd entry
    k3 = cache.build_key("en", "hi", "Good morning", tenant_id="tenant_1")
    await cache.set(k2, "नमस्ते 2", ttl=60)
    await cache.set(k3, "सुप्रभात", ttl=60)
    assert len(cache._fallback_cache) <= 2

    await cache.close()


def test_models_status_and_pull_offline_and_not_found(tmp_path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    data_dir.mkdir()
    out_dir.mkdir()
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        ENVIRONMENT="development",
        VAANIFLOW_API_KEY="models-cov-key",
        OFFLINE_MODE=True,
        DATA_DIR=str(data_dir),
        OUTPUT_DIR=str(out_dir),
        DATABASE_URL=f"sqlite+aiosqlite:///{(data_dir / 'models.db').as_posix()}",
    )
    app = create_app(cfg)
    with TestClient(
        app,
        base_url="http://127.0.0.1:8000",
        headers={"X-API-Key": "models-cov-key"},
    ) as client:
        status_resp = client.get("/models/status")
        assert status_resp.status_code == 200
        body = status_resp.json()
        assert body["offline_mode"] is True
        assert isinstance(body["models"], list)

        invalid_pull = client.get("/models/pull/nonexistent-pull-id")
        assert invalid_pull.status_code == 422

        missing_pull = client.get("/models/pull/00000000-0000-4000-8000-000000000000")
        assert missing_pull.status_code == 404

        blocked_pull = client.post("/models/pull", json={"model_id": "faster-whisper-small"})
        assert blocked_pull.status_code in (400, 403, 409)

        unknown_model = client.post("/models/pull", json={"model_id": "does-not-exist-xyz"})
        assert unknown_model.status_code in (400, 404)


def test_demucs_check_without_torch_and_redis_cache_build_kwargs():
    from vaaniflow.audio.demucs_separator import DemucsAmbientPreserver
    from vaaniflow.cache.redis_cache import TranslationCache as TC

    fake_spec = lambda name, *a, **kw: None if name == "torch" else SimpleNamespace()  # noqa: E731
    with patch("importlib.util.find_spec", side_effect=fake_spec):
        p = DemucsAmbientPreserver(enabled=True)
        assert p._demucs_available is False

    tc = TC()
    assert tc.build_key("en", "ta", "test") != ""
