"""
Redis-backed job repository.
Replaces in-memory dict — jobs survive server restarts.
"""

import time
from collections import OrderedDict
from typing import Any, Optional

import structlog

from vaaniflow.config import build_redis_kwargs, settings
from vaaniflow.models import DubbingJob, JobStatus
from vaaniflow.utils.logging import redact_sensitive_text

log = structlog.get_logger(__name__)

JOB_KEY_PREFIX = "vaaniflow:job:"
JOB_TTL_SECONDS = 86400 * 7  # 7 days
ACTIVE_JOB_STATUSES = frozenset(
    {
        JobStatus.PENDING,
        JobStatus.QUEUED,
        JobStatus.TRANSCRIBING,
        JobStatus.TRANSLATING,
        JobStatus.SYNTHESIZING,
        JobStatus.STITCHING,
        JobStatus.CANCELLING,
    }
)


def _redact_redis_url(url: str) -> str:
    """Mask user:password credentials in Redis URLs before logging."""
    return redact_sensitive_text(url)


class DubbingJobRepository:
    """
    Persists DubbingJob state in Redis.
    Falls back to in-memory store if Redis unavailable.
    """

    def __init__(self):
        self._redis: Any = None
        self._fallback: OrderedDict[str, DubbingJob] = OrderedDict()
        self._using_fallback = False
        self._retry_cooldown_seconds: float = 15.0
        self._next_retry_ts: float = 0.0
        self._max_fallback_items: int = 500

    async def _close_client_safely(self, client: Any) -> None:
        if client is not None:
            try:
                await client.close()
            except Exception:
                pass

    def _enter_fallback_cooldown(self) -> None:
        self._redis = None
        self._using_fallback = True
        self._next_retry_ts = time.monotonic() + self._retry_cooldown_seconds

    async def _get_redis(self) -> Any:
        if self._redis is not None:
            return self._redis

        if self._using_fallback:
            if self._next_retry_ts == 0.0 or time.monotonic() < self._next_retry_ts:
                return None

        client = None
        try:
            import redis.asyncio as aioredis

            client = aioredis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=1,
                **build_redis_kwargs(settings.redis_url),
            )
            await client.ping()
            self._redis = client
            self._using_fallback = False
            self._next_retry_ts = 0.0
            return self._redis
        except Exception as e:
            await self._close_client_safely(client)
            self._enter_fallback_cooldown()
            log.warning(
                "job_repo_redis_unavailable",
                url=_redact_redis_url(settings.redis_url),
                error=redact_sensitive_text(str(e)),
            )
            return None

    async def save(self, job: DubbingJob) -> bool:
        redis = await self._get_redis()
        if redis:
            try:
                key = f"{JOB_KEY_PREFIX}{job.job_id}"
                await redis.set(key, job.model_dump_json(), ex=JOB_TTL_SECONDS)
                return True
            except Exception as e:
                log.warning("job_save_failed", job_id=job.job_id, error=redact_sensitive_text(str(e)))
                await self._close_client_safely(redis)
                self._enter_fallback_cooldown()

        if job.job_id in self._fallback:
            self._fallback.move_to_end(job.job_id)
        self._fallback[job.job_id] = job
        while len(self._fallback) > self._max_fallback_items:
            self._fallback.popitem(last=False)
        return True

    async def get(self, job_id: str) -> Optional[DubbingJob]:
        redis = await self._get_redis()
        if redis:
            try:
                raw = await redis.get(f"{JOB_KEY_PREFIX}{job_id}")
                if raw:
                    return DubbingJob.model_validate_json(raw)
            except Exception as e:
                log.warning("job_get_failed", job_id=job_id, error=redact_sensitive_text(str(e)))
                await self._close_client_safely(redis)
                self._enter_fallback_cooldown()
        return self._fallback.get(job_id)

    async def list_all(self) -> list[DubbingJob]:
        redis = await self._get_redis()
        if redis:
            try:
                keys = [k async for k in redis.scan_iter(f"{JOB_KEY_PREFIX}*")]
                if not keys:
                    return []
                values = await redis.mget(*keys)
                return [DubbingJob.model_validate_json(v) for v in values if v is not None]
            except Exception as e:
                log.warning("job_list_failed", error=redact_sensitive_text(str(e)))
                await self._close_client_safely(redis)
                self._enter_fallback_cooldown()
        return list(self._fallback.values())

    async def list_by_owner(self, owner_id: str, tenant_id: str) -> list[DubbingJob]:
        """List jobs belonging to a specific owner and tenant."""
        all_jobs = await self.list_all()
        return [
            job
            for job in all_jobs
            if job.owner_id == owner_id and job.tenant_id == tenant_id
        ]

    async def count_active_jobs(self, tenant_id: str | None = None) -> int:
        """Count currently active (in-flight) jobs, optionally scoped to a tenant."""
        all_jobs = await self.list_all()
        return sum(
            1
            for job in all_jobs
            if job.status in ACTIVE_JOB_STATUSES
            and (tenant_id is None or job.tenant_id == tenant_id)
        )

    async def delete(self, job_id: str) -> bool:
        redis = await self._get_redis()
        if redis:
            try:
                await redis.delete(f"{JOB_KEY_PREFIX}{job_id}")
            except Exception as e:
                log.warning("job_delete_failed", job_id=job_id, error=redact_sensitive_text(str(e)))
                await self._close_client_safely(redis)
                self._enter_fallback_cooldown()
        self._fallback.pop(job_id, None)
        return True

    async def close(self) -> None:
        """Close Redis connection cleanly."""
        if self._redis is not None:
            try:
                await self._redis.close()
            except Exception as e:
                log.warning("job_repo_close_failed", error=redact_sensitive_text(str(e)))
            finally:
                self._redis = None
