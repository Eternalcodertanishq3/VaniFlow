"""
Tests for P1-01: SQLite WAL ACID schema, Alembic migrations, multi-process concurrency,
crash-restart durability, provider-accurate cost tracking, and atomic completion guards.
"""

from __future__ import annotations

import asyncio
import multiprocessing
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config

from vaaniflow.cost import CostTracker
from vaaniflow.db.engine import DatabaseManager
from vaaniflow.models import (
    AudioSegment,
    DubbingJob,
    DubbingJobConfig,
    JobStatus,
    SupportedLanguage,
    TranslationProvider,
)
from vaaniflow.repository.sql_job_repository import SQLJobRepository


def _mp_writer(db_path: str, prefix: str, count: int) -> None:
    """Subprocess worker writing count jobs concurrently into a SQLite WAL database."""

    async def _run() -> None:
        db = DatabaseManager(f"sqlite+aiosqlite:///{Path(db_path).as_posix()}")
        repo = SQLJobRepository(db)
        try:
            for i in range(count):
                job = DubbingJob(
                    job_id=f"{prefix}-{i:04d}",
                    owner_id=prefix,
                    tenant_id="mp_tenant",
                    status=JobStatus.QUEUED,
                    config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
                )
                await repo.save(job)
                await repo.record_cost_event(
                    job_id=job.job_id,
                    tenant_id="mp_tenant",
                    provider="google",
                    operation="translation",
                    units=2,
                )
        finally:
            await repo.close()

    asyncio.run(_run())


@pytest.mark.asyncio
async def test_sqlite_wal_pragmas_enabled(tmp_path):
    db_file = tmp_path / "wal_test.db"
    db = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    try:
        await db.init_schema()
        pragmas = await db.get_sqlite_pragmas()
        assert pragmas["journal_mode"] == "wal"
        assert pragmas["synchronous"] == 1  # NORMAL
        assert pragmas["foreign_keys"] == 1
        assert pragmas["busy_timeout"] == 5000
    finally:
        await db.close()


def test_alembic_upgrade_downgrade_roundtrip(tmp_path):
    db_file = tmp_path / "alembic_test.db"
    sync_url = f"sqlite:///{db_file.as_posix()}"
    repo_root = Path(__file__).resolve().parent.parent.parent
    alembic_cfg = Config(str(repo_root / "alembic.ini"))
    alembic_cfg.set_main_option("sqlalchemy.url", sync_url)

    command.upgrade(alembic_cfg, "head")
    with sqlite3.connect(str(db_file)) as conn:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert {
        "jobs",
        "job_stages",
        "job_segments",
        "artifacts",
        "cost_events",
        "translation_cache",
    }.issubset(tables)

    command.downgrade(alembic_cfg, "base")
    with sqlite3.connect(str(db_file)) as conn:
        tables_after = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert "jobs" not in tables_after
    assert "cost_events" not in tables_after

    command.upgrade(alembic_cfg, "head")
    with sqlite3.connect(str(db_file)) as conn:
        tables_rebuilt = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert "jobs" in tables_rebuilt


@pytest.mark.asyncio
async def test_survives_restart_with_stages_segments_artifacts_and_costs(tmp_path):
    db_url = f"sqlite+aiosqlite:///{(tmp_path / 'durable.db').as_posix()}"
    db1 = DatabaseManager(db_url)
    repo1 = SQLJobRepository(db1)

    job = DubbingJob(
        owner_id="alice",
        tenant_id="acme",
        status=JobStatus.QUEUED,
        config=DubbingJobConfig(
            target_language=SupportedLanguage.HINDI,
            translation_provider=TranslationProvider.GOOGLE,
        ),
        input_path=str(tmp_path / "in.wav"),
        input_sha256="a" * 64,
    )
    await repo1.save(job)
    await repo1.save_stage(job.job_id, "transcribe", "completed", 30.0, {"segments": 1})
    await repo1.save_segments(
        job.job_id,
        [
            AudioSegment(
                index=0,
                start_ms=0,
                end_ms=1500,
                duration_ms=1500,
                original_text="Hello",
                translated_text="नमस्ते",
            )
        ],
        qc_map={0: "pass"},
    )
    art_id = await repo1.register_artifact(
        job_id=job.job_id,
        kind="audio",
        storage_path=str(tmp_path / "out.wav"),
        sha256="b" * 64,
        size_bytes=1234,
    )
    # Google translation costs $0.005/call; Sarvam translation costs $0.002/call
    await repo1.record_cost_event(
        job_id=job.job_id, tenant_id="acme", provider="google", operation="translation", units=2
    )
    await repo1.record_cost_event(
        job_id=job.job_id, tenant_id="acme", provider="sarvam", operation="translation", units=1
    )
    await repo1.record_cost_event(
        job_id=job.job_id,
        tenant_id="acme",
        provider="google",
        operation="translation_cache_hit",
        units=1,
    )
    await repo1.set_cached_translation(
        "k1", "acme", "en", "hi", "नमस्ते", ttl_seconds=3600
    )
    await db1.close()

    # Re-open brand new DatabaseManager + repository (simulates full restart)
    db2 = DatabaseManager(db_url)
    repo2 = SQLJobRepository(db2)
    try:
        loaded = await repo2.get(job.job_id)
        assert loaded is not None
        assert loaded.owner_id == "alice"
        assert loaded.input_sha256 == "a" * 64

        stages = await repo2.get_stages(job.job_id)
        assert len(stages) == 1
        assert stages[0]["stage_name"] == "transcribe"
        assert stages[0]["status"] == "completed"

        segments = await repo2.get_segments(job.job_id)
        assert len(segments) == 1
        assert segments[0]["translated_text"] == "नमस्ते"
        assert segments[0]["qc_status"] == "pass"

        artifacts = await repo2.get_artifacts(job.job_id)
        assert [a["artifact_id"] for a in artifacts] == [art_id]

        snap = await repo2.get_cost_snapshot(tenant_id="acme")
        # 2 * 0.005 + 1 * 0.002 = 0.012
        assert snap["cost_optimization"]["estimated_translation_spent_usd"] == pytest.approx(0.012)
        # 1 * 0.005 = 0.005 (NOT hardcoded 0.003)
        assert snap["cost_optimization"]["estimated_translation_savings_usd"] == pytest.approx(0.005)
        assert snap["cost_optimization"]["translation_api_calls_made"] == 3
        assert snap["cost_optimization"]["translation_api_calls_avoided_via_cache"] == 1

        assert await repo2.get_cached_translation("k1") == "नमस्ते"
        await repo2.set_cached_translation("k_exp", "acme", "en", "hi", "old", ttl_seconds=0)
        # Manually expire k_exp
        async with db2.session() as session:
            async with session.begin():
                from sqlalchemy import update

                from vaaniflow.db.models import TranslationCacheRow

                await session.execute(
                    update(TranslationCacheRow)
                    .where(TranslationCacheRow.cache_key == "k_exp")
                    .values(expires_at=datetime.now(timezone.utc) - timedelta(seconds=10))
                )
        assert await repo2.get_cached_translation("k_exp") is None
    finally:
        await db2.close()


def test_multiprocess_concurrent_sqlite_wal_writes(tmp_path):
    db_file = tmp_path / "mp_wal.db"
    init_db = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    asyncio.run(init_db.init_schema())
    asyncio.run(init_db.close())

    p1 = multiprocessing.Process(target=_mp_writer, args=(str(db_file), "procA", 15))
    p2 = multiprocessing.Process(target=_mp_writer, args=(str(db_file), "procB", 15))
    p1.start()
    p2.start()
    p1.join(timeout=30)
    p2.join(timeout=30)

    assert p1.exitcode == 0
    assert p2.exitcode == 0

    async def _verify() -> None:
        db = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
        repo = SQLJobRepository(db)
        try:
            all_jobs = await repo.list_all()
            assert len(all_jobs) == 30
            snap = await repo.get_cost_snapshot(tenant_id="mp_tenant")
            assert snap["cost_optimization"]["translation_api_calls_made"] == 60
        finally:
            await repo.close()

    asyncio.run(_verify())


@pytest.mark.asyncio
async def test_atomic_claim_only_one_worker_wins(tmp_path):
    db = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'claim.db').as_posix()}")
    repo = SQLJobRepository(db)
    try:
        job = DubbingJob(
            status=JobStatus.QUEUED,
            config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
        )
        await repo.save(job)

        results = await asyncio.gather(
            *[repo.claim_next_job(f"worker-{i}", lease_seconds=60) for i in range(6)]
        )
        winners = [r for r in results if r is not None]
        assert len(winners) == 1
        assert winners[0].job_id == job.job_id
        assert winners[0].attempt_count == 1
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_cancel_guard_prevents_completed_overwrite(tmp_path):
    db = DatabaseManager(f"sqlite+aiosqlite:///{(tmp_path / 'cancel_guard.db').as_posix()}")
    repo = SQLJobRepository(db)
    try:
        job = DubbingJob(
            status=JobStatus.TRANSCRIBING,
            config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
        )
        await repo.save(job)

        updated = await repo.request_cancel(job.job_id)
        assert updated is not None
        assert updated.status == JobStatus.CANCELLING
        assert updated.cancel_requested is True

        # Atomic completion guard must refuse to mark completed
        committed = await repo.mark_completed_if_not_cancelled(job.job_id, "/tmp/out.wav", 100.0)
        assert committed is False

        # Even a stale repo.save(COMPLETED) must not undo cancellation
        stale = job.model_copy(update={"status": JobStatus.COMPLETED, "progress_pct": 100.0})
        await repo.save(stale)
        final = await repo.get(job.job_id)
        assert final is not None
        assert final.status == JobStatus.CANCELLING
        assert final.cancel_requested is True
    finally:
        await repo.close()


def test_cost_tracker_uses_provider_rates_instead_of_hardcoded_estimate():
    t = CostTracker.create_isolated()
    t.record_translation_call("google", 10)  # 10 * 0.005 = 0.05
    t.record_translation_call("sarvam", 10)  # 10 * 0.002 = 0.02
    t.record_cache_hit(4, provider="google")  # 4 * 0.005 = 0.02
    snap = t.get_snapshot()
    assert snap["cost_optimization"]["estimated_translation_spent_usd"] == pytest.approx(0.07)
    assert snap["cost_optimization"]["estimated_translation_savings_usd"] == pytest.approx(0.02)
