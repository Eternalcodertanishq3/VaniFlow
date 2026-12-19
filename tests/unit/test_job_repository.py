"""
Unit tests for DubbingJobRepository.
Tests Redis save/get/list/delete with in-memory fallback.
"""

import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from vaaniflow.config import settings
from vaaniflow.models import DubbingJob, DubbingJobConfig, JobStatus, SupportedLanguage
from vaaniflow.repository.job_repository import DubbingJobRepository


@pytest.fixture
def repo():
    r = DubbingJobRepository()
    r._using_fallback = True  # Force in-memory mode for tests
    return r


@pytest.fixture
def sample_job():
    return DubbingJob(
        config=DubbingJobConfig(
            target_language=SupportedLanguage.HINDI,
        )
    )


@pytest.mark.asyncio
async def test_save_and_get(repo, sample_job):
    """Save a job and retrieve it."""
    await repo.save(sample_job)
    retrieved = await repo.get(sample_job.job_id)
    assert retrieved is not None
    assert retrieved.job_id == sample_job.job_id
    assert retrieved.config.target_language == SupportedLanguage.HINDI


@pytest.mark.asyncio
async def test_get_nonexistent(repo):
    """Getting a non-existent job should return None."""
    result = await repo.get("nonexistent-id")
    assert result is None


@pytest.mark.asyncio
async def test_list_all_empty(repo):
    """Empty repo should return empty list."""
    jobs = await repo.list_all()
    assert jobs == []


@pytest.mark.asyncio
async def test_list_all_with_jobs(repo, sample_job):
    """List should return all saved jobs."""
    await repo.save(sample_job)
    job2 = DubbingJob(
        config=DubbingJobConfig(target_language=SupportedLanguage.BENGALI)
    )
    await repo.save(job2)
    jobs = await repo.list_all()
    assert len(jobs) == 2


@pytest.mark.asyncio
async def test_delete(repo, sample_job):
    """Delete should remove the job."""
    await repo.save(sample_job)
    await repo.delete(sample_job.job_id)
    result = await repo.get(sample_job.job_id)
    assert result is None


@pytest.mark.asyncio
async def test_delete_nonexistent(repo):
    """Deleting a non-existent job should not error."""
    result = await repo.delete("nonexistent-id")
    assert result is True


@pytest.mark.asyncio
async def test_save_updates_existing(repo, sample_job):
    """Saving an existing job should update it."""
    await repo.save(sample_job)
    sample_job.status = JobStatus.COMPLETED
    await repo.save(sample_job)
    retrieved = await repo.get(sample_job.job_id)
    assert retrieved.status == JobStatus.COMPLETED


@pytest.mark.asyncio
async def test_fallback_mode_on_redis_failure():
    """If Redis is unavailable, should use in-memory fallback."""
    repo = DubbingJobRepository()
    repo._using_fallback = True  # Simulating Redis failure
    job = DubbingJob(
        config=DubbingJobConfig(target_language=SupportedLanguage.TAMIL)
    )
    result = await repo.save(job)
    assert result is True
    retrieved = await repo.get(job.job_id)
    assert retrieved is not None


@pytest.mark.asyncio
async def test_unreachable_redis_cooldown_under_5ms_and_reconnect(monkeypatch):
    """Unreachable Redis enters cooldown so subsequent save/get take <5ms, and retries after cooldown."""
    monkeypatch.setattr(settings, "redis_url", "redis://127.0.0.1:6399")
    repo = DubbingJobRepository()
    job = DubbingJob(config=DubbingJobConfig(target_language=SupportedLanguage.HINDI))

    # First call hits unreachable Redis and enters fallback cooldown
    assert await repo.save(job) is True
    assert repo._redis is None
    assert repo._using_fallback is True
    assert repo._next_retry_ts > time.monotonic()

    # Subsequent save/get during cooldown must complete in < 5 ms
    t0 = time.perf_counter()
    await repo.save(job)
    save_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    fetched = await repo.get(job.job_id)
    get_ms = (time.perf_counter() - t1) * 1000.0

    assert fetched is not None
    assert save_ms < 5.0
    assert get_ms < 5.0

    # Expire cooldown -> reconnect must be attempted
    repo._next_retry_ts = time.monotonic() - 1.0
    with patch("redis.asyncio.from_url") as mock_from_url:
        mock_client = MagicMock()
        mock_client.ping = AsyncMock(side_effect=ConnectionError("still down"))
        mock_client.close = AsyncMock()
        mock_from_url.return_value = mock_client

        await repo.get(job.job_id)
        mock_from_url.assert_called_once()
        assert repo._redis is None
        assert repo._next_retry_ts > time.monotonic()


@pytest.mark.asyncio
async def test_fallback_eviction_caps_at_500_items(repo):
    """Fallback OrderedDict evicts oldest items to stay bounded at max_items=500."""
    jobs = []
    for _ in range(505):
        j = DubbingJob(config=DubbingJobConfig(target_language=SupportedLanguage.HINDI))
        jobs.append(j)
        await repo.save(j)

    assert len(repo._fallback) == 500
    assert await repo.get(jobs[0].job_id) is None
    assert await repo.get(jobs[4].job_id) is None
    assert await repo.get(jobs[-1].job_id) is not None


@pytest.mark.asyncio
async def test_repository_close_resets_redis_client():
    """await repo.close() closes the Redis client and sets _redis to None."""
    repo = DubbingJobRepository()
    mock_client = MagicMock()
    mock_client.close = AsyncMock()
    repo._redis = mock_client

    await repo.close()
    mock_client.close.assert_awaited_once()
    assert repo._redis is None

    # Even if close raises, _redis must still be cleared
    failing_client = MagicMock()
    failing_client.close = AsyncMock(side_effect=RuntimeError("close failed"))
    repo._redis = failing_client
    await repo.close()
    assert repo._redis is None


@pytest.mark.asyncio
async def test_list_by_owner_filters_by_owner_and_tenant(repo):
    """list_by_owner returns only jobs matching both owner_id and tenant_id."""
    j1 = DubbingJob(
        owner_id="alice",
        tenant_id="acme",
        config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
    )
    j2 = DubbingJob(
        owner_id="bob",
        tenant_id="acme",
        config=DubbingJobConfig(target_language=SupportedLanguage.TAMIL),
    )
    j3 = DubbingJob(
        owner_id="alice",
        tenant_id="other",
        config=DubbingJobConfig(target_language=SupportedLanguage.BENGALI),
    )
    for j in (j1, j2, j3):
        await repo.save(j)

    alice_acme = await repo.list_by_owner("alice", "acme")
    assert [j.job_id for j in alice_acme] == [j1.job_id]

    bob_acme = await repo.list_by_owner("bob", "acme")
    assert [j.job_id for j in bob_acme] == [j2.job_id]


@pytest.mark.asyncio
async def test_count_active_jobs_counts_only_inflight_statuses(repo):
    """count_active_jobs counts only active statuses globally or per tenant."""
    statuses_t1 = [
        JobStatus.PENDING,
        JobStatus.TRANSCRIBING,
        JobStatus.TRANSLATING,
        JobStatus.COMPLETED,
        JobStatus.FAILED,
    ]
    for st in statuses_t1:
        await repo.save(
            DubbingJob(
                tenant_id="t1",
                status=st,
                config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
            )
        )
    for st in (JobStatus.SYNTHESIZING, JobStatus.STITCHING):
        await repo.save(
            DubbingJob(
                tenant_id="t2",
                status=st,
                config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
            )
        )

    assert await repo.count_active_jobs() == 5
    assert await repo.count_active_jobs(tenant_id="t1") == 3
    assert await repo.count_active_jobs(tenant_id="t2") == 2
    assert await repo.count_active_jobs(tenant_id="t3") == 0


@pytest.mark.asyncio
async def test_repo_redis_tls_kwargs_and_error_redaction(monkeypatch):
    """DubbingJobRepository forwards rediss:// TLS kwargs and redacts Redis URLs/errors."""
    monkeypatch.setattr(settings, "redis_url", "rediss://:repo_secret_pw@redis.local:6380")
    monkeypatch.setattr(settings, "redis_ssl_ca_certs", "/ca/bundle.pem")
    repo = DubbingJobRepository()

    mock_client = MagicMock()
    mock_client.ping = AsyncMock(
        side_effect=ConnectionError("error on rediss://:repo_secret_pw@redis.local:6380")
    )
    mock_client.close = AsyncMock()

    with patch("redis.asyncio.from_url", return_value=mock_client) as mock_from_url, \
         patch("vaaniflow.repository.job_repository.log.warning") as mock_warn:
        client = await repo._get_redis()

    assert client is None
    assert mock_from_url.call_args.kwargs["ssl_ca_certs"] == "/ca/bundle.pem"
    warn_kwargs = mock_warn.call_args.kwargs
    assert "repo_secret_pw" not in warn_kwargs["url"]
    assert "repo_secret_pw" not in warn_kwargs["error"]
