"""
Tests for P1-02 (worker, leases, crash recovery), P1-03 (DI composition root & --workers 1),
P1-04 (real cooperative CancellationToken & process-tree termination), and
P1-05 (atomic writes, ArtifactGC, and wired DubbingJobConfig fields).
"""

from __future__ import annotations

import ast
import asyncio
import io
import os
import struct
import sys
import time
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from vaaniflow.audio.stitcher import AudioStitcher
from vaaniflow.cancellation import CancellationToken, JobCancelledError
from vaaniflow.config import Settings
from vaaniflow.db.engine import DatabaseManager
from vaaniflow.exceptions import AuthenticationError, RateLimitError
from vaaniflow.models import (
    AudioSegment,
    DubbingJob,
    DubbingJobConfig,
    JobStatus,
    SupportedLanguage,
    TranscriptionProvider,
    TranscriptionResult,
)
from vaaniflow.pipeline import PipelineDependencies, VaaniFlowPipeline
from vaaniflow.repository.sql_job_repository import SQLJobRepository
from vaaniflow.storage.artifact_store import ArtifactStore, write_bytes_atomic
from vaaniflow.utils.subprocess_utils import run_subprocess_cancellable
from vaaniflow.worker.gc import ArtifactGC
from vaaniflow.worker.reconciler import CrashReconciler
from vaaniflow.worker.runner import WorkerRunner


def _make_wav_bytes(duration_ms: int = 1000, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        n = int(sr * duration_ms / 1000.0)
        wf.writeframes(struct.pack("<" + "h" * n, *([5000] * n)))
    return buf.getvalue()


@pytest.mark.asyncio
async def test_cancellation_token_terminates_real_subprocess_under_2s():
    token = CancellationToken()
    cmd = [sys.executable, "-c", "import time; time.sleep(30)"]

    async def _cancel_soon():
        await asyncio.sleep(0.2)
        token.cancel("Cancelled by test")

    t0 = time.monotonic()
    cancel_task = asyncio.create_task(_cancel_soon())
    with pytest.raises(JobCancelledError):
        await run_subprocess_cancellable(cmd, timeout=15.0, cancellation_token=token)
    await cancel_task
    elapsed = time.monotonic() - t0
    assert elapsed < 2.5


@pytest.mark.asyncio
async def test_worker_executes_queued_job_and_handles_mid_flight_cancel(tmp_path):
    db = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'worker.db').as_posix()}")
    repo = SQLJobRepository(db)
    store = ArtifactStore(data_dir=tmp_path / "data", output_dir=tmp_path / "outputs")
    try:
        # Case 1: Successful execution
        in_path, sha = store.save_input("job-ok", _make_wav_bytes(), ".wav")
        job_ok = DubbingJob(
            job_id="job-ok",
            status=JobStatus.QUEUED,
            config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
            input_path=str(in_path),
            input_sha256=sha,
        )
        await repo.save(job_ok)

        out_file = tmp_path / "outputs" / "dubbed_job-ok.wav"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(_make_wav_bytes())

        mock_pipeline = AsyncMock()
        mock_pipeline.run = AsyncMock(return_value=out_file)

        runner = WorkerRunner(job_repo=repo, pipeline=mock_pipeline, artifact_store=store)
        processed = await runner.run_once()
        assert processed is True

        loaded = await repo.get("job-ok")
        assert loaded is not None
        assert loaded.status == JobStatus.COMPLETED
        assert loaded.progress_pct == 100.0
        assert not in_path.exists()

        # Case 2: Cancelled mid-flight — must stay permanently CANCELLED
        in_path2, sha2 = store.save_input("job-cancel", _make_wav_bytes(), ".wav")
        job_cancel = DubbingJob(
            job_id="job-cancel",
            status=JobStatus.QUEUED,
            config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
            input_path=str(in_path2),
            input_sha256=sha2,
        )
        await repo.save(job_cancel)

        async def _slow_pipeline(job, input_path, *, cancellation_token, job_repo):
            for _ in range(40):
                cancellation_token.raise_if_cancelled()
                await asyncio.sleep(0.05)
            return out_file

        mock_pipeline.run = AsyncMock(side_effect=_slow_pipeline)
        worker_task = asyncio.create_task(runner.run_once())
        await asyncio.sleep(0.15)
        await repo.request_cancel("job-cancel")
        await asyncio.wait_for(worker_task, timeout=3.0)

        cancelled = await repo.get("job-cancel")
        assert cancelled is not None
        assert cancelled.status == JobStatus.CANCELLED
        assert cancelled.cancel_requested is True
        assert not in_path2.exists()
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_crash_reconciler_recovers_expired_leases_preserving_checkpoints(tmp_path):
    db = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'reconcile.db').as_posix()}")
    repo = SQLJobRepository(db)
    try:
        expired_ts = datetime.now(timezone.utc) - timedelta(seconds=120)

        j_retry = DubbingJob(
            job_id="j-retry",
            status=JobStatus.TRANSLATING,
            worker_id="dead-worker",
            lease_expires_at=expired_ts,
            attempt_count=1,
            config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
        )
        j_maxed = DubbingJob(
            job_id="j-maxed",
            status=JobStatus.SYNTHESIZING,
            worker_id="dead-worker",
            lease_expires_at=expired_ts,
            attempt_count=3,
            config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
        )
        j_cancelled = DubbingJob(
            job_id="j-cancelled",
            status=JobStatus.CANCELLING,
            worker_id="dead-worker",
            lease_expires_at=expired_ts,
            cancel_requested=True,
            attempt_count=1,
            config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
        )
        for j in (j_retry, j_maxed, j_cancelled):
            await repo.save(j)
        await repo.save_stage("j-retry", "transcribe", "completed", 30.0)

        reconciler = CrashReconciler(repo, max_attempts=3)
        res = await reconciler.reconcile()
        assert res["requeued"] == ["j-retry"]
        assert res["failed"] == ["j-maxed"]
        assert res["cancelled"] == ["j-cancelled"]

        # Committed stage survives crash recovery
        stages = await repo.get_stages("j-retry")
        assert len(stages) == 1
        assert stages[0]["stage_name"] == "transcribe"

        assert (await repo.get("j-retry")).status == JobStatus.QUEUED
        assert (await repo.get("j-maxed")).status == JobStatus.FAILED
        assert (await repo.get("j-cancelled")).status == JobStatus.CANCELLED
    finally:
        await repo.close()


def test_atomic_write_leaves_zero_partial_or_temp_on_failure(tmp_path):
    target = tmp_path / "important.wav"
    target.write_bytes(b"original-good-data")

    with patch("vaaniflow.storage.artifact_store.os.replace", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            write_bytes_atomic(target, b"partial-new-data")

    assert target.read_bytes() == b"original-good-data"
    assert list(tmp_path.glob("*.tmp.*")) == []


@pytest.mark.asyncio
async def test_artifact_gc_purges_expired_artifacts_and_orphan_temps(tmp_path):
    db = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'gc.db').as_posix()}")
    repo = SQLJobRepository(db)
    store = ArtifactStore(data_dir=tmp_path / "data", output_dir=tmp_path / "outputs")
    try:
        job = DubbingJob(
            job_id="gc-job",
            status=JobStatus.COMPLETED,
            config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
        )
        await repo.save(job)
        expired_file, _ = store.save_artifact_bytes("gc-job", "old.wav", b"old")
        outside_file = tmp_path / "do_not_delete.wav"
        outside_file.write_bytes(b"keep")

        past = datetime.now(timezone.utc) - timedelta(hours=2)
        await repo.register_artifact(
            job_id="gc-job", kind="audio", storage_path=str(expired_file), expires_at=past
        )
        await repo.register_artifact(
            job_id="gc-job", kind="audio", storage_path=str(outside_file), expires_at=past
        )

        # Create an old orphan temp file
        orphan = store.artifact_dir("gc-job") / "x.wav.tmp.123.deadbeef"
        orphan.write_bytes(b"tmp")
        old_mtime = time.time() - 7200
        os.utime(orphan, (old_mtime, old_mtime))

        gc = ArtifactGC(repo, store, retention_seconds=86400, tmp_orphan_max_age_seconds=3600)
        summary = await gc.run_once()
        assert summary["expired_artifacts_deleted"] == 2
        assert summary["orphan_temps_deleted"] == 1
        assert not expired_file.exists()
        assert outside_file.exists()  # Containment refused deletion outside managed roots!
        assert not orphan.exists()
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_dubbing_job_config_ignored_fields_are_wired(tmp_path):
    """Verify transcription_provider, preserve_timing, timeout_seconds, and max_retries are honored."""
    # 1. transcription_provider=ASSEMBLY routes to AssemblyAI, not Whisper
    whisper = AsyncMock()
    assembly = AsyncMock()
    assembly.transcribe = AsyncMock(
        return_value=TranscriptionResult(
            segments=[
                AudioSegment(index=0, start_ms=0, end_ms=500, duration_ms=500, original_text="hi")
            ],
            source_language="en",
            total_duration_ms=500,
            provider_used=TranscriptionProvider.ASSEMBLY,
        )
    )
    pipeline = VaaniFlowPipeline(
        deps=PipelineDependencies(
            transcription_providers={
                TranscriptionProvider.WHISPER: whisper,
                TranscriptionProvider.ASSEMBLY: assembly,
            },
            transcription_provider=whisper,
        )
    )
    cfg = DubbingJobConfig(
        target_language=SupportedLanguage.HINDI,
        transcription_provider=TranscriptionProvider.ASSEMBLY,
        max_retries=2,
        timeout_seconds=10,
    )
    await pipeline._transcribe(tmp_path / "a.wav", cfg)
    assembly.transcribe.assert_awaited_once()
    whisper.transcribe.assert_not_awaited()

    # 2. max_retries retries transient RateLimitError; does NOT retry AuthenticationError
    calls = 0

    async def _flaky():
        nonlocal calls
        calls += 1
        if calls < 3:
            raise RateLimitError("sarvam", "429")
        return "ok"

    assert await pipeline._call_with_retry(_flaky, max_retries=3, timeout_seconds=5) == "ok"
    assert calls == 3

    auth_calls = 0

    async def _bad_auth():
        nonlocal auth_calls
        auth_calls += 1
        raise AuthenticationError("sarvam", "401")

    with pytest.raises(AuthenticationError):
        await pipeline._call_with_retry(_bad_auth, max_retries=3, timeout_seconds=5)
    assert auth_calls == 1

    # 3. timeout_seconds triggers TimeoutError
    async def _hang():
        await asyncio.sleep(5.0)

    with pytest.raises(asyncio.TimeoutError):
        await pipeline._call_with_retry(_hang, max_retries=1, timeout_seconds=0.1)  # type: ignore[arg-type]

    # 4. preserve_timing=False disables atempo filtergraph insertion in AudioStitcher
    stitcher = AudioStitcher(output_dir=tmp_path)
    captured_cmds: list[list[str]] = []

    async def fake_run(cmd, **kwargs):
        captured_cmds.append(cmd)
        Path(cmd[-1]).write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
        return (0, b"", b"")

    seg = AudioSegment(
        index=0, start_ms=0, end_ms=500, duration_ms=500, original_text="a", audio_bytes=_make_wav_bytes(1000)
    )
    with patch("vaaniflow.audio.stitcher._resolve_ffmpeg", return_value="ffmpeg"), \
         patch.object(stitcher, "_get_duration", return_value=1.0), \
         patch("vaaniflow.audio.stitcher.run_subprocess_cancellable", side_effect=fake_run):
        await stitcher.stitch([seg], total_duration_ms=500.0, job_id="notime", preserve_timing=False)
    assert captured_cmds
    assert all("atempo" not in " ".join(cmd) for cmd in captured_cmds)
    assert all("-filter_complex" not in cmd for cmd in captured_cmds)
    assert any("-f" in cmd and cmd[cmd.index("-f") + 1] == "concat" for cmd in captured_cmds)


def test_api_jobs_route_has_no_module_level_pipeline_or_repo_and_dockerfile_single_worker():
    root = Path(__file__).resolve().parent.parent.parent
    jobs_src = (root / "api" / "routes" / "jobs.py").read_text(encoding="utf-8")
    tree = ast.parse(jobs_src)
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            fn = node.value.func
            name = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", "")
            assert name not in {"VaaniFlowPipeline", "DubbingJobRepository", "SQLJobRepository"}, (
                f"Module-level {name}() instantiation forbidden in api/routes/jobs.py"
            )

    dockerfile = (root / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert '"--workers", "1"' in dockerfile
    assert '"--workers", "4"' not in dockerfile


@pytest.mark.asyncio
async def test_stats_and_readiness_persist_across_app_restart(tmp_path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    data_dir.mkdir()
    out_dir.mkdir()
    db_url = f"sqlite+aiosqlite:///{(data_dir / 'stats.db').as_posix()}"

    db = DatabaseManager(db_url)
    repo = SQLJobRepository(db)
    await repo.record_cost_event(
        job_id=None, tenant_id="local", provider="sarvam", operation="translation", units=5
    )
    await repo.record_cost_event(
        job_id=None, tenant_id="local", provider="pipeline", operation="job_completed", units=2
    )
    await repo.close()

    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        ENVIRONMENT="development",
        VAANIFLOW_API_KEY="stats-key",
        DATA_DIR=str(data_dir),
        OUTPUT_DIR=str(out_dir),
        DATABASE_URL=db_url,
    )
    app_instance = create_app(cfg)
    with TestClient(
        app_instance,
        base_url="http://localhost",
        headers={"X-API-Key": "stats-key"},
    ) as client:
        stats = client.get("/stats")
        assert stats.status_code == 200
        body = stats.json()
        assert body["source"] == "database"
        assert body["cost_optimization"]["translation_api_calls_made"] == 5
        assert body["operations"]["total_jobs_completed"] == 2

        ready = client.get("/health/ready")
        assert ready.status_code == 200
        rbody = ready.json()
        assert rbody["checks"]["database"]["available"] is True
        assert rbody["checks"]["database"]["backend"] == "sqlite_wal"


@pytest.mark.asyncio
async def test_worker_graceful_shutdown_requeues_job_and_preserves_input(tmp_path):
    """SIGTERM/runner.stop() must NOT falsely mark in-flight job CANCELLED or purge input."""
    db = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'shutdown.db').as_posix()}")
    repo = SQLJobRepository(db)
    store = ArtifactStore(data_dir=tmp_path / "data", output_dir=tmp_path / "outputs")
    try:
        jid = "00000000-0000-4000-8000-000000000201"
        in_path, sha = store.save_input(jid, _make_wav_bytes(), ".wav")
        job = DubbingJob(
            job_id=jid,
            status=JobStatus.QUEUED,
            config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
            input_path=str(in_path),
            input_sha256=sha,
        )
        await repo.save(job)
        await repo.save_stage(jid, "transcribe", "completed", 30.0)

        async def _slow_pipeline(job, input_path, *, cancellation_token, job_repo):
            for _ in range(40):
                cancellation_token.raise_if_cancelled()
                await asyncio.sleep(0.05)
            return input_path

        mock_pipeline = AsyncMock()
        mock_pipeline.run = AsyncMock(side_effect=_slow_pipeline)

        runner = WorkerRunner(job_repo=repo, pipeline=mock_pipeline, artifact_store=store, worker_id="w-shut")
        task = asyncio.create_task(runner.run_once())
        await asyncio.sleep(0.15)
        runner.stop()
        await asyncio.wait_for(task, timeout=3.0)

        reloaded = await repo.get(jid)
        assert reloaded is not None
        assert reloaded.status == JobStatus.QUEUED
        assert reloaded.cancel_requested is False
        assert reloaded.worker_id is None
        assert in_path.exists()
        stages = await repo.get_stages(jid)
        assert [s["stage_name"] for s in stages] == ["transcribe"]
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_stale_worker_cannot_overwrite_or_purge_new_workers_job(tmp_path):
    """After lease expiry and takeover by Worker B, Worker A must not clobber DB or output."""
    from sqlalchemy import update

    from vaaniflow.db.models import JobRow

    db = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'fencing.db').as_posix()}")
    repo = SQLJobRepository(db)
    store = ArtifactStore(data_dir=tmp_path / "data", output_dir=tmp_path / "outputs")
    try:
        jid = "00000000-0000-4000-8000-000000000202"
        in_path, sha = store.save_input(jid, _make_wav_bytes(), ".wav")
        out_b, _ = store.save_artifact_bytes(jid, "dubbed.wav", _make_wav_bytes())
        await repo.save(
            DubbingJob(
                job_id=jid,
                status=JobStatus.QUEUED,
                config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
                input_path=str(in_path),
                input_sha256=sha,
            )
        )

        started_a = asyncio.Event()
        release_a = asyncio.Event()

        async def _stalled_a(job, input_path, *, cancellation_token, job_repo):
            started_a.set()
            await release_a.wait()
            return out_b

        mock_a = AsyncMock()
        mock_a.run = AsyncMock(side_effect=_stalled_a)
        runner_a = WorkerRunner(job_repo=repo, pipeline=mock_a, artifact_store=store, worker_id="worker-A")
        task_a = asyncio.create_task(runner_a.run_once())
        await started_a.wait()

        # Expire A's lease, recover, and let B claim & complete
        async with db.session() as session:
            async with session.begin():
                await session.execute(
                    update(JobRow)
                    .where(JobRow.job_id == jid)
                    .values(lease_expires_at=datetime.now(timezone.utc) - timedelta(seconds=30))
                )
        await repo.recover_stale_leases()
        claimed_b = await repo.claim_next_job("worker-B", lease_seconds=60)
        assert claimed_b is not None and claimed_b.worker_id == "worker-B"
        assert (
            await repo.mark_completed_if_not_cancelled(
                jid, str(out_b), 100.0, expected_worker_id="worker-B"
            )
            is True
        )

        release_a.set()
        await asyncio.wait_for(task_a, timeout=4.0)

        final = await repo.get(jid)
        assert final is not None
        assert final.status == JobStatus.COMPLETED
        assert final.output_path == str(out_b)
        assert out_b.exists()
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_worker_heartbeat_loss_interrupts_without_user_cancelling(tmp_path):
    """When heartbeat_lease returns False (lease stolen), worker interrupts cleanly without CANCELLED."""
    from sqlalchemy import update

    from vaaniflow.db.models import JobRow

    db = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'hb_lost.db').as_posix()}")
    repo = SQLJobRepository(db)
    store = ArtifactStore(data_dir=tmp_path / "data", output_dir=tmp_path / "outputs")
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        WORKER_HEARTBEAT_SECONDS=1,
        WORKER_LEASE_SECONDS=10,
    )
    try:
        jid = "00000000-0000-4000-8000-000000000203"
        in_path, sha = store.save_input(jid, _make_wav_bytes(), ".wav")
        await repo.save(
            DubbingJob(
                job_id=jid,
                status=JobStatus.QUEUED,
                config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
                input_path=str(in_path),
                input_sha256=sha,
            )
        )

        started_a = asyncio.Event()

        async def _loop_until_cancel(job, input_path, *, cancellation_token, job_repo):
            started_a.set()
            for _ in range(40):
                cancellation_token.raise_if_cancelled()
                await asyncio.sleep(0.05)
            return input_path

        mock_a = AsyncMock()
        mock_a.run = AsyncMock(side_effect=_loop_until_cancel)
        runner_a = WorkerRunner(
            job_repo=repo,
            pipeline=mock_a,
            artifact_store=store,
            app_settings=cfg,
            worker_id="worker-A",
        )
        task_a = asyncio.create_task(runner_a.run_once())
        await started_a.wait()

        # Simulate another worker owning the row
        async with db.session() as session:
            async with session.begin():
                await session.execute(
                    update(JobRow).where(JobRow.job_id == jid).values(worker_id="worker-B")
                )

        await asyncio.wait_for(task_a, timeout=4.0)
        final = await repo.get(jid)
        assert final is not None
        assert final.worker_id == "worker-B"
        assert final.status == JobStatus.TRANSCRIBING
        assert final.cancel_requested is False
        assert in_path.exists()
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_pipeline_resumes_from_completed_transcribe_and_translate_checkpoints(tmp_path):
    """Requeued job with committed transcribe+translate checkpoints skips Whisper and MT calls."""
    from vaaniflow.models import TranslationProvider, TTSProvider
    from vaaniflow.providers.tts.base import TTSSynthesisResponse
    from vaaniflow.qc.models import PipelineQCResult, QCStatus

    db = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'resume.db').as_posix()}")
    repo = SQLJobRepository(db)
    store = ArtifactStore(data_dir=tmp_path / "data", output_dir=tmp_path / "outputs")
    try:
        jid = "00000000-0000-4000-8000-000000000204"
        in_path, sha = store.save_input(jid, _make_wav_bytes(1000), ".wav")
        job = DubbingJob(
            job_id=jid,
            status=JobStatus.QUEUED,
            config=DubbingJobConfig(
                source_language=SupportedLanguage.ENGLISH,
                target_language=SupportedLanguage.HINDI,
                tts_provider=TTSProvider.SARVAM,
                translation_provider=TranslationProvider.SARVAM,
            ),
            input_path=str(in_path),
            input_sha256=sha,
        )
        await repo.save(job)
        await repo.save_stage(
            jid,
            "transcribe",
            "completed",
            30.0,
            {"segments": 1, "source_language": "en", "duration_ms": 1000.0},
        )
        await repo.save_stage(jid, "translate", "completed", 50.0, {"segments": 1, "cache_hits": 0})
        await repo.save_segments(
            jid,
            [
                AudioSegment(
                    index=0,
                    start_ms=0.0,
                    end_ms=1000.0,
                    duration_ms=1000.0,
                    original_text="Hello world",
                    translated_text="नमस्ते दुनिया",
                )
            ],
        )

        whisper = AsyncMock()
        whisper.transcribe = AsyncMock()
        sarvam_mt = AsyncMock()
        sarvam_mt.translate_batch = AsyncMock()
        sarvam_tts = AsyncMock()
        sarvam_tts.provider_name = "sarvam"
        sarvam_tts.synthesize_with_logging = AsyncMock(
            return_value=TTSSynthesisResponse(
                audio_bytes=_make_wav_bytes(1000), duration_ms=1000.0, provider="sarvam"
            )
        )
        extractor = AsyncMock()
        extractor.extract = AsyncMock(return_value=in_path)
        out_wav = tmp_path / "outputs" / f"dubbed_{jid}.wav"
        stitcher = AsyncMock()
        stitcher.stitch = AsyncMock(return_value=out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        out_wav.write_bytes(_make_wav_bytes(1000))

        qc = AsyncMock()
        qc.config = type("C", (), {"auto_retry_on_fail": False})()
        qc.validate_pipeline_output = AsyncMock(
            return_value=PipelineQCResult(
                overall_status=QCStatus.PASS,
                segments=[],
                pass_count=1,
                warn_count=0,
                fail_count=0,
                retry_segments=[],
            )
        )
        emo = AsyncMock()
        from vaaniflow.emotion.detector import EmotionLabel, EmotionResult

        emo.detect = AsyncMock(
            return_value=EmotionResult(
                label=EmotionLabel.NEUTRAL,
                confidence=1.0,
                pitch_mean_hz=0.0,
                energy_rms=0.0,
                tempo_bpm=0.0,
                speaking_rate=1.0,
                pitch_shift=0.0,
                tts_stability=0.7,
            )
        )

        cfg = Settings(
            _env_file=None,  # type: ignore[call-arg]
            OUTPUT_DIR=str(tmp_path / "outputs"),
            DATA_DIR=str(tmp_path / "data"),
            AMBIENT_SEPARATION_ENABLED=False,
            BOUNDARY_OPTIMIZATION_ENABLED=False,
            SUBTITLE_GENERATION_ENABLED=False,
            LIPSYNC_EXPORT_ENABLED=False,
        )
        pipeline = VaaniFlowPipeline(
            deps=PipelineDependencies(
                app_settings=cfg,
                extractor=extractor,
                stitcher=stitcher,
                transcription_provider=whisper,
                transcription_providers={TranscriptionProvider.WHISPER: whisper},
                translation_providers={TranslationProvider.SARVAM: sarvam_mt},
                tts_providers={TTSProvider.SARVAM: sarvam_tts, TTSProvider.GTTS: AsyncMock()},
                qc_controller=qc,
                emotion_preserver=emo,
                artifact_store=store,
                job_repo=repo,
            )
        )

        runner = WorkerRunner(job_repo=repo, pipeline=pipeline, artifact_store=store, app_settings=cfg)
        assert await runner.run_once() is True

        whisper.transcribe.assert_not_awaited()
        sarvam_mt.translate_batch.assert_not_awaited()
        sarvam_tts.synthesize_with_logging.assert_awaited_once()
        assert (await repo.get(jid)).status == JobStatus.COMPLETED
        assert not in_path.exists()
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_artifact_gc_honors_explicit_now_for_expired_workspaces(tmp_path):
    db = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'gc_now.db').as_posix()}")
    repo = SQLJobRepository(db)
    store = ArtifactStore(data_dir=tmp_path / "data", output_dir=tmp_path / "outputs")
    try:
        jid = "00000000-0000-4000-8000-000000000205"
        await repo.save(
            DubbingJob(
                job_id=jid,
                status=JobStatus.COMPLETED,
                config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
            )
        )
        ws = store.workspace_dir(jid)
        (ws / "scratch.wav").write_bytes(b"tmp")
        art_dir = store.artifact_dir(jid)
        (art_dir / "old.wav").write_bytes(b"old")

        gc = ArtifactGC(repo, store, retention_seconds=60)
        future = datetime.now(timezone.utc) + timedelta(seconds=3600)
        summary = await gc.run_once(now=future)
        assert summary["expired_workspaces_deleted"] >= 1
        assert not ws.exists()
        assert not art_dir.exists()
    finally:
        await repo.close()
