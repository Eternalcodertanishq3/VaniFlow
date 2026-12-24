"""
Core resilience unit tests covering rate limiting, cooperative cancellation,
translation cache & job repository Redis/fallback paths, ambient audio decoding,
worker lifecycle, subprocess cancellation, and model pull API flows.
"""

from __future__ import annotations

import asyncio
import io
import signal
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.middleware.rate_limit import SlidingWindowRateLimiter
from vaaniflow.audio.ambient_separator import (
    AmbientAudioPreserver,
    _decode_audio_to_float32,
)
from vaaniflow.cache.redis_cache import TranslationCache
from vaaniflow.cancellation import (
    CancellationToken,
    JobCancelledError,
    terminate_subprocess_tree,
)
from vaaniflow.config import Settings
from vaaniflow.exceptions import AudioProcessingError
from vaaniflow.models import DubbingJob, DubbingJobConfig, JobStatus, SupportedLanguage
from vaaniflow.repository.job_repository import DubbingJobRepository
from vaaniflow.storage.artifact_store import ArtifactStore
from vaaniflow.utils.subprocess_utils import _popen_group_kwargs, run_subprocess_cancellable
from vaaniflow.worker.runner import WorkerRunner, default_worker_id


def _make_wav_bytes_dtype(dtype: np.dtype, channels: int = 1, sr: int = 16000, frames: int = 400) -> bytes:
    from scipy.io import wavfile

    t = np.linspace(0.0, 0.05, frames, endpoint=False)
    wave_f = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    if dtype == np.uint8:
        arr = np.clip((wave_f * 127.0) + 128.0, 0, 255).astype(np.uint8)
    elif dtype == np.int16:
        arr = (wave_f * 32767.0).astype(np.int16)
    elif dtype == np.int32:
        arr = (wave_f * 2147483647.0).astype(np.int32)
    else:
        arr = wave_f.astype(np.float32)

    if channels == 2:
        arr = np.stack([arr, arr], axis=1)
    buf = io.BytesIO()
    wavfile.write(buf, sr, arr)
    return buf.getvalue()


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
async def test_terminate_subprocess_tree_windows_and_posix_branches():
    # Windows branch: taskkill succeeds
    proc_win = MagicMock()
    proc_win.returncode = None
    proc_win.pid = 4321
    proc_win.wait = AsyncMock(return_value=0)
    killer = MagicMock()
    killer.wait = AsyncMock(return_value=0)
    with (
        patch("vaaniflow.cancellation.sys.platform", "win32"),
        patch("vaaniflow.cancellation.asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=killer),
    ):
        await terminate_subprocess_tree(proc_win)

    # Windows branch: taskkill raises -> falls back to proc.kill()
    proc_win_fb = MagicMock()
    proc_win_fb.returncode = None
    proc_win_fb.pid = 4322
    proc_win_fb.wait = AsyncMock(return_value=0)
    with (
        patch("vaaniflow.cancellation.sys.platform", "win32"),
        patch(
            "vaaniflow.cancellation.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            side_effect=OSError("no taskkill"),
        ),
    ):
        await terminate_subprocess_tree(proc_win_fb)
    proc_win_fb.kill.assert_called_once()

    # POSIX branch: SIGTERM succeeds
    proc_posix = MagicMock()
    proc_posix.returncode = None
    proc_posix.pid = 5555
    proc_posix.wait = AsyncMock(return_value=0)
    with (
        patch("vaaniflow.cancellation.sys.platform", "linux"),
        patch("vaaniflow.cancellation.os.getpgid", return_value=5555, create=True),
        patch("vaaniflow.cancellation.os.killpg", create=True) as mock_killpg,
    ):
        await terminate_subprocess_tree(proc_posix, grace_seconds=0.05)
    mock_killpg.assert_called_with(5555, signal.SIGTERM)

    # POSIX branch: SIGTERM times out -> escalates to SIGKILL
    proc_posix_kill = MagicMock()
    proc_posix_kill.returncode = None
    proc_posix_kill.pid = 5556
    proc_posix_kill.wait = AsyncMock(side_effect=[asyncio.TimeoutError(), 0])
    with (
        patch("vaaniflow.cancellation.sys.platform", "linux"),
        patch("vaaniflow.cancellation.os.getpgid", return_value=5556, create=True),
        patch("vaaniflow.cancellation.os.killpg", create=True) as mock_killpg,
        patch("vaaniflow.cancellation.signal.SIGKILL", 9, create=True),
    ):
        await terminate_subprocess_tree(proc_posix_kill, grace_seconds=0.01)
    assert mock_killpg.call_count >= 2

    # POSIX branch: ProcessLookupError exits cleanly
    proc_gone = MagicMock()
    proc_gone.returncode = None
    proc_gone.pid = 5557
    with (
        patch("vaaniflow.cancellation.sys.platform", "linux"),
        patch("vaaniflow.cancellation.os.getpgid", return_value=5557, create=True),
        patch("vaaniflow.cancellation.os.killpg", side_effect=ProcessLookupError, create=True),
    ):
        await terminate_subprocess_tree(proc_gone)


def test_cancellation_schedule_tree_kill_without_running_loop():
    token = CancellationToken()
    proc = MagicMock()
    proc.returncode = None
    proc.pid = 7777
    with patch("vaaniflow.cancellation.sys.platform", "win32"):
        token._schedule_tree_kill(proc)
    proc.kill.assert_called_once()
    token._schedule_tree_kill(proc)  # Duplicate pid ignored


@pytest.mark.asyncio
async def test_run_subprocess_cancellable_timeout_and_cancel():
    assert _popen_group_kwargs()

    # Cancel fires while process is still communicating
    token = CancellationToken()
    fake_proc = MagicMock()
    fake_proc.returncode = None
    fake_proc.pid = 8888

    async def slow_comm(input=None):
        await asyncio.sleep(5.0)
        return (b"", b"")

    fake_proc.communicate = slow_comm
    with (
        patch(
            "vaaniflow.utils.subprocess_utils.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=fake_proc,
        ),
        patch("vaaniflow.cancellation.terminate_subprocess_tree", new_callable=AsyncMock),
        patch("vaaniflow.utils.subprocess_utils.terminate_subprocess_tree", new_callable=AsyncMock),
    ):
        loop = asyncio.get_running_loop()
        loop.call_later(0.03, lambda: token.cancel("stop now", user_requested=True))
        with pytest.raises(JobCancelledError, match="stop now"):
            await run_subprocess_cancellable(["dummy"], timeout=5.0, cancellation_token=token)

    # Timeout fires with cancellation token attached
    token2 = CancellationToken()
    with (
        patch(
            "vaaniflow.utils.subprocess_utils.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=fake_proc,
        ),
        patch("vaaniflow.utils.subprocess_utils.terminate_subprocess_tree", new_callable=AsyncMock) as mock_term,
    ):
        with pytest.raises(asyncio.TimeoutError):
            await run_subprocess_cancellable(["dummy"], timeout=0.03, cancellation_token=token2)
    mock_term.assert_awaited()

    # Timeout fires without cancellation token
    with (
        patch(
            "vaaniflow.utils.subprocess_utils.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=fake_proc,
        ),
        patch("vaaniflow.utils.subprocess_utils.terminate_subprocess_tree", new_callable=AsyncMock) as mock_term2,
    ):
        with pytest.raises(asyncio.TimeoutError):
            await run_subprocess_cancellable(["dummy"], timeout=0.03)
    mock_term2.assert_awaited()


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
    assert await cache.set(k1, "नमस्ते अपडेट", ttl=1) is True  # move_to_end branch

    # LRU capacity eviction when inserting 3rd entry
    k3 = cache.build_key("en", "hi", "Good morning", tenant_id="tenant_1")
    await cache.set(k2, "नमस्ते 2", ttl=60)
    await cache.set(k3, "सुप्रभात", ttl=60)
    assert len(cache._fallback_cache) <= 2

    await cache.close()


@pytest.mark.asyncio
async def test_translation_cache_redis_connected_and_error_recovery():
    class _FakeRedis:
        def __init__(self, fail_ops: bool = False):
            self.store: dict[str, str] = {}
            self.fail_ops = fail_ops
            self.closed = False

        async def ping(self):
            return True

        async def get(self, key: str):
            if self.fail_ops:
                raise ConnectionError("boom get")
            return self.store.get(key)

        async def set(self, key: str, val: str, ex: int | None = None):
            if self.fail_ops:
                raise ConnectionError("boom set")
            self.store[key] = val

        async def delete(self, *keys: str):
            if self.fail_ops:
                raise ConnectionError("boom del")
            for k in keys:
                self.store.pop(k, None)

        async def scan_iter(self, match: str = "*"):
            if self.fail_ops:
                raise ConnectionError("boom scan")
            for k in list(self.store.keys()):
                yield k

        async def close(self):
            self.closed = True
            if self.fail_ops:
                raise RuntimeError("boom close")

    fake_ok = _FakeRedis()
    cache = TranslationCache()
    with patch("redis.asyncio.from_url", return_value=fake_ok):
        assert await cache._get_redis() is fake_ok
        assert await cache._get_redis() is fake_ok  # reuse branch
        assert await cache.set("en:hi:abc", "नमस्ते", ttl=30) is True
        assert await cache.get("en:hi:abc") == "नमस्ते"
        assert await cache.invalidate("en:hi:abc") is True
        await cache.set("en:hi:xyz", "दुनिया", ttl=30)
        assert await cache.clear_all() is True
        await cache.close()
        assert fake_ok.closed is True

    # Error branches trigger cooldown + safe close + in-memory fallback
    fake_bad = _FakeRedis(fail_ops=True)
    cache_err = TranslationCache()
    cache_err._redis = fake_bad
    assert await cache_err.get("k") is None
    cache_err._redis = fake_bad
    assert await cache_err.set("k", "v", ttl=10) is True
    cache_err._redis = fake_bad
    assert await cache_err.invalidate("k") is True
    cache_err._redis = fake_bad
    assert await cache_err.clear_all() is True
    cache_err._redis = fake_bad
    await cache_err.close()


@pytest.mark.asyncio
async def test_job_repository_redis_connected_and_error_recovery():
    class _FakeRedis:
        def __init__(self, fail_ops: bool = False):
            self.store: dict[str, str] = {}
            self.fail_ops = fail_ops

        async def ping(self):
            return True

        async def set(self, key: str, val: str, ex: int | None = None):
            if self.fail_ops:
                raise ConnectionError("save boom")
            self.store[key] = val

        async def get(self, key: str):
            if self.fail_ops:
                raise ConnectionError("get boom")
            return self.store.get(key)

        async def scan_iter(self, pattern: str):
            if self.fail_ops:
                raise ConnectionError("scan boom")
            for k in list(self.store.keys()):
                yield k

        async def mget(self, *keys: str):
            if self.fail_ops:
                raise ConnectionError("mget boom")
            return [self.store.get(k) for k in keys]

        async def delete(self, key: str):
            if self.fail_ops:
                raise ConnectionError("del boom")
            self.store.pop(key, None)

        async def close(self):
            if self.fail_ops:
                raise RuntimeError("close boom")

    repo = DubbingJobRepository()
    fake_ok = _FakeRedis()
    job = DubbingJob(config=DubbingJobConfig(target_language=SupportedLanguage.HINDI))
    with patch("redis.asyncio.from_url", return_value=fake_ok):
        assert await repo._get_redis() is fake_ok
        assert await repo._get_redis() is fake_ok  # reuse branch
        assert await repo.list_all() == []
        assert await repo.save(job) is True
        fetched = await repo.get(job.job_id)
        assert fetched is not None and fetched.job_id == job.job_id
        assert len(await repo.list_all()) == 1
        assert await repo.delete(job.job_id) is True
        await repo.close()

    # Error branches fall back safely without raising
    fake_bad = _FakeRedis(fail_ops=True)
    repo_err = DubbingJobRepository()
    repo_err._redis = fake_bad
    assert await repo_err.save(job) is True
    repo_err._redis = fake_bad
    assert await repo_err.get(job.job_id) is not None
    repo_err._redis = fake_bad
    assert len(await repo_err.list_all()) == 1
    repo_err._redis = fake_bad
    assert await repo_err.delete(job.job_id) is True
    repo_err._redis = fake_bad
    await repo_err.close()


def test_ambient_decode_all_wav_dtypes_channels_and_ffmpeg_fallback():
    with pytest.raises(AudioProcessingError, match="Empty audio"):
        _decode_audio_to_float32(b"")

    for dt in (np.uint8, np.int16, np.int32, np.float32):
        wav_mono = _make_wav_bytes_dtype(dt, channels=1, sr=16000)
        arr_m, sr_m = _decode_audio_to_float32(wav_mono, target_sr=8000, target_channels=1)
        assert sr_m == 8000 and arr_m.ndim == 1

        arr_m2s, sr_m2s = _decode_audio_to_float32(wav_mono, target_sr=None, target_channels=2)
        assert sr_m2s == 16000 and arr_m2s.shape[0] == 2

        wav_stereo = _make_wav_bytes_dtype(dt, channels=2, sr=16000)
        arr_s2m, _ = _decode_audio_to_float32(wav_stereo, target_sr=None, target_channels=1)
        assert arr_s2m.ndim == 1
        arr_s2s, _ = _decode_audio_to_float32(wav_stereo, target_sr=None, target_channels=2)
        assert arr_s2s.shape[0] == 2

    # Non-WAV missing ffmpeg
    with patch("vaaniflow.audio.ambient_separator.shutil.which", return_value=None):
        with pytest.raises(AudioProcessingError, match="ffmpeg not found"):
            _decode_audio_to_float32(b"ID3fakemp3bytes")

    # Non-WAV ffmpeg success (stereo)
    pcm = (np.zeros(200, dtype="<i2")).tobytes()
    with (
        patch("vaaniflow.audio.ambient_separator.shutil.which", return_value="/usr/bin/ffmpeg"),
        patch(
            "vaaniflow.audio.ambient_separator.subprocess.run",
            return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout=pcm, stderr=b""),
        ),
    ):
        arr, sr = _decode_audio_to_float32(b"ID3fakemp3bytes", target_sr=16000, target_channels=2)
        assert sr == 16000 and arr.shape == (2, 100)

    # Non-WAV ffmpeg failure & too-short output
    with (
        patch("vaaniflow.audio.ambient_separator.shutil.which", return_value="/usr/bin/ffmpeg"),
        patch(
            "vaaniflow.audio.ambient_separator.subprocess.run",
            return_value=subprocess.CompletedProcess(args=[], returncode=1, stdout=b"", stderr=b"bad input"),
        ),
    ):
        with pytest.raises(AudioProcessingError, match="ffmpeg decode failed"):
            _decode_audio_to_float32(b"ID3fakemp3bytes")

    with (
        patch("vaaniflow.audio.ambient_separator.shutil.which", return_value="/usr/bin/ffmpeg"),
        patch(
            "vaaniflow.audio.ambient_separator.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["ffmpeg"], timeout=60),
        ),
    ):
        with pytest.raises(AudioProcessingError, match="ffmpeg decode failed"):
            _decode_audio_to_float32(b"ID3fakemp3bytes")


@pytest.mark.asyncio
async def test_ambient_preserver_error_and_remix_length_branches(tmp_path):
    preserver = AmbientAudioPreserver(enabled=True)
    # _separate_sync handles invalid bytes gracefully
    res = preserver._separate_sync(b"")
    assert res.ambient_bytes == b"" and res.has_significant_ambient is False

    # remix_sync pads shorter ambient and trims longer ambient
    dubbed_wav = _make_wav_bytes_dtype(np.int16, channels=1, sr=16000, frames=400)
    short_amb = _make_wav_bytes_dtype(np.int16, channels=1, sr=16000, frames=150)
    long_amb = _make_wav_bytes_dtype(np.int16, channels=1, sr=16000, frames=900)
    assert len(await preserver.remix(dubbed_wav, short_amb)) > 44
    assert len(await preserver.remix(dubbed_wav, long_amb)) > 44

    # remix exception falls back to original dubbed bytes
    assert await preserver.remix(dubbed_wav, b"not-audio-at-all") == dubbed_wav

    # remix_files raises cleanly when ffmpeg missing or fails
    dub_p = tmp_path / "dub.wav"
    amb_p = tmp_path / "amb.wav"
    out_p = tmp_path / "out.wav"
    dub_p.write_bytes(dubbed_wav)
    amb_p.write_bytes(short_amb)
    with patch("vaaniflow.audio.ambient_separator.shutil.which", return_value=None):
        with pytest.raises(AudioProcessingError, match="ffmpeg not found"):
            await preserver.remix_files(dub_p, amb_p, out_p)

    with (
        patch("vaaniflow.audio.ambient_separator.shutil.which", return_value="/usr/bin/ffmpeg"),
        patch(
            "vaaniflow.audio.ambient_separator.run_subprocess_cancellable",
            new_callable=AsyncMock,
            return_value=(1, b"", b"filter error"),
        ),
    ):
        with pytest.raises(AudioProcessingError, match="FFmpeg ambient remix failed"):
            await preserver.remix_files(dub_p, amb_p, out_p)


@pytest.mark.asyncio
async def test_worker_runner_lifecycle_cancel_lease_loss_and_errors(tmp_path):
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        WORKER_ID="worker-unit-1",
        WORKER_POLL_INTERVAL_SECONDS=0.1,
        WORKER_HEARTBEAT_SECONDS=1,
        GC_INTERVAL_SECONDS=10.0,
    )
    object.__setattr__(cfg, "worker_heartbeat_seconds", 0.05)
    assert default_worker_id(cfg) == "worker-unit-1"

    store = ArtifactStore(data_dir=tmp_path / "data", output_dir=tmp_path / "out")
    fake_repo = MagicMock()
    fake_repo.claim_next_job = AsyncMock(return_value=None)
    fake_repo.is_cancel_requested = AsyncMock(return_value=False)
    fake_repo.heartbeat_lease = AsyncMock(return_value=True)
    fake_repo.mark_completed_if_not_cancelled = AsyncMock(return_value=False)
    fake_repo.mark_cancelled = AsyncMock(return_value=True)
    fake_repo.mark_failed_if_not_cancelled = AsyncMock(return_value=True)
    fake_repo.requeue_interrupted = AsyncMock(return_value="requeued")
    fake_repo.delete_job_artifacts = AsyncMock(return_value=None)

    fake_pipeline = MagicMock()
    runner = WorkerRunner(
        job_repo=fake_repo,
        pipeline=fake_pipeline,
        artifact_store=store,
        app_settings=cfg,
    )
    runner.reconciler.reconcile = AsyncMock(return_value={"requeued": [], "failed": []})
    runner.gc.run_once = AsyncMock(return_value=None)

    assert await runner.startup() == {"requeued": [], "failed": []}
    assert await runner.run_once() is False

    # Missing input file triggers mark_failed_if_not_cancelled
    missing_job = DubbingJob(
        config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
        input_path=str(tmp_path / "does_not_exist.mp4"),
    )
    fake_repo.claim_next_job = AsyncMock(return_value=missing_job)
    assert await runner.run_once() is True
    fake_repo.mark_failed_if_not_cancelled.assert_awaited()

    # Job completes pipeline but cancel was requested at commit
    valid_input = tmp_path / "input.wav"
    valid_input.write_bytes(b"RIFFdata")
    cancel_commit_job = DubbingJob(
        config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
        input_path=str(valid_input),
        status=JobStatus.TRANSLATING,
    )
    fake_repo.claim_next_job = AsyncMock(return_value=cancel_commit_job)
    fake_repo.mark_completed_if_not_cancelled = AsyncMock(return_value=False)
    fake_repo.is_cancel_requested = AsyncMock(return_value=True)
    fake_pipeline.run = AsyncMock(return_value=tmp_path / "out.wav")
    assert await runner.run_once() is True
    fake_repo.mark_cancelled.assert_awaited()
    fake_repo.delete_job_artifacts.assert_awaited()

    # Heartbeat detects lease lost when cancel_requested is False (deterministic poll -> no StopAsyncIteration)
    token = CancellationToken()
    done = asyncio.Event()
    poll_calls = 0

    async def _poll_err_then_false(_job_id: str) -> bool:
        nonlocal poll_calls
        poll_calls += 1
        if poll_calls == 1:
            raise RuntimeError("poll err")
        return False

    fake_repo.is_cancel_requested = AsyncMock(side_effect=_poll_err_then_false)
    fake_repo.heartbeat_lease = AsyncMock(return_value=False)
    await asyncio.wait_for(runner._heartbeat_and_cancel_watch("job-1", token, done), timeout=2.0)
    assert token.is_cancelled is True
    assert token.is_user_cancelled is False

    # Heartbeat detects user cancel on lost lease
    token_c = CancellationToken()
    c_calls = 0

    async def _poll_false_then_true(_job_id: str) -> bool:
        nonlocal c_calls
        c_calls += 1
        return c_calls >= 2

    fake_repo.is_cancel_requested = AsyncMock(side_effect=_poll_false_then_true)
    fake_repo.heartbeat_lease = AsyncMock(return_value=False)
    await asyncio.wait_for(runner._heartbeat_and_cancel_watch("job-2", token_c, asyncio.Event()), timeout=2.0)
    assert token_c.is_user_cancelled is True

    # run_forever handles loop error, runs GC when due, and stops cleanly
    call_count = 0

    async def boom_once():
        nonlocal call_count
        call_count += 1
        runner.stop()
        raise RuntimeError("transient loop boom")

    runner.run_once = boom_once  # type: ignore[method-assign]
    runner._last_gc_ts = 0.0
    await asyncio.wait_for(runner.run_forever(), timeout=2.0)
    assert call_count == 1


def test_models_status_and_pull_offline_and_online_lifecycle(tmp_path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    data_dir.mkdir()
    out_dir.mkdir()

    # Offline mode guards
    cfg_off = Settings(
        _env_file=None,  # type: ignore[call-arg]
        ENVIRONMENT="development",
        VAANIFLOW_API_KEY="models-cov-key",
        OFFLINE_MODE=True,
        DATA_DIR=str(data_dir),
        OUTPUT_DIR=str(out_dir),
        DATABASE_URL=f"sqlite+aiosqlite:///{(data_dir / 'models_off.db').as_posix()}",
    )
    app_off = create_app(cfg_off)
    with TestClient(
        app_off,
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

        blocked_pull = client.post("/models/pull", json={"model_ids": ["faster-whisper-small"]})
        assert blocked_pull.status_code == 400

    # Online mode: full pull validation, success, failure, and manifest unavailable
    cfg_on = Settings(
        _env_file=None,  # type: ignore[call-arg]
        ENVIRONMENT="development",
        VAANIFLOW_API_KEY="models-on-key",
        OFFLINE_MODE=False,
        DATA_DIR=str(data_dir),
        OUTPUT_DIR=str(out_dir),
        DATABASE_URL=f"sqlite+aiosqlite:///{(data_dir / 'models_on.db').as_posix()}",
    )
    app_on = create_app(cfg_on)
    with TestClient(
        app_on,
        base_url="http://127.0.0.1:8000",
        headers={"X-API-Key": "models-on-key"},
    ) as client:
        empty_ids = client.post("/models/pull", json={"model_ids": ["  "]})
        assert empty_ids.status_code == 422

        unknown_model = client.post("/models/pull", json={"model_ids": ["does-not-exist-xyz"]})
        assert unknown_model.status_code == 404

        mm = app_on.state.container.model_manager
        manifest = mm.load_manifest()
        first_id = manifest.models[0].id

        with patch.object(mm, "pull", return_value=[tmp_path / first_id]):
            accepted = client.post("/models/pull", json={"model_ids": [first_id]})
            assert accepted.status_code == 202
            pull_id = accepted.json()["pull_id"]
            # Poll briefly until background task completes
            final = None
            for _ in range(25):
                r = client.get(f"/models/pull/{pull_id}")
                assert r.status_code == 200
                final = r.json()
                if final["status"] in ("completed", "failed"):
                    break
                time.sleep(0.02)
            assert final is not None and final["status"] == "completed"
            assert final["pulled_count"] == 1

        with patch.object(mm, "pull", side_effect=RuntimeError("network down")):
            failed_req = client.post("/models/pull", json={"model_ids": [first_id]})
            assert failed_req.status_code == 202
            f_id = failed_req.json()["pull_id"]
            final_f = None
            for _ in range(25):
                r = client.get(f"/models/pull/{f_id}")
                final_f = r.json()
                if final_f["status"] in ("completed", "failed"):
                    break
                time.sleep(0.02)
            assert final_f is not None and final_f["status"] == "failed"

        with patch.object(mm, "load_manifest", side_effect=OSError("manifest corrupt")):
            degraded = client.get("/models/status")
            assert degraded.status_code == 200
            assert degraded.json()["available"] is False
            err_pull = client.post("/models/pull", json={"model_ids": [first_id]})
            assert err_pull.status_code == 503


def test_demucs_check_without_torch_and_redis_cache_build_kwargs():
    from vaaniflow.audio.demucs_separator import DemucsAmbientPreserver
    from vaaniflow.cache.redis_cache import TranslationCache as TC

    fake_spec = lambda name, *a, **kw: None if name == "torch" else SimpleNamespace()  # noqa: E731
    with patch("importlib.util.find_spec", side_effect=fake_spec):
        p = DemucsAmbientPreserver(enabled=True)
        assert p._demucs_available is False

    tc = TC()
    assert tc.build_key("en", "ta", "test") != ""
