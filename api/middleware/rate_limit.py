"""
Sliding-window in-memory rate limiter for job submissions and auth failures.
"""

import math
import threading
import time
from collections import deque


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window rate limiter keyed by caller/tenant identifier."""

    def __init__(self, max_keys: int = 10_000) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}
        self._max_keys = max_keys

    def check_and_consume(
        self,
        key: str,
        limit: int,
        window_seconds: float = 60.0,
    ) -> tuple[bool, int]:
        """
        Check whether a request for `key` is within `limit` over `window_seconds`.
        Consumes one slot if allowed. Returns `(allowed, retry_after_seconds)`.
        """
        if window_seconds <= 0:
            return True, 0
        if limit <= 0:
            return False, max(1, int(math.ceil(window_seconds)))

        now = time.monotonic()
        cutoff = now - window_seconds

        with self._lock:
            if len(self._buckets) >= self._max_keys and key not in self._buckets:
                self._prune_stale_locked(cutoff)

            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= limit:
                retry_after = max(1, int(math.ceil((bucket[0] + window_seconds) - now)))
                return False, retry_after

            bucket.append(now)
            return True, 0

    def _prune_stale_locked(self, cutoff: float) -> None:
        """Evict expired entries so key storage cannot grow unboundedly."""
        stale_keys: list[str] = []
        for k, bucket in self._buckets.items():
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if not bucket:
                stale_keys.append(k)
        for k in stale_keys:
            del self._buckets[k]

        if len(self._buckets) >= self._max_keys:
            # Drop oldest arbitrary entries if still above capacity
            excess = len(self._buckets) - (self._max_keys // 2)
            for k in list(self._buckets.keys())[:excess]:
                del self._buckets[k]

    def reset(self) -> None:
        """Clear all recorded rate-limit state (primarily for tests)."""
        with self._lock:
            self._buckets.clear()


job_submission_limiter = SlidingWindowRateLimiter()
auth_failure_limiter = SlidingWindowRateLimiter()
