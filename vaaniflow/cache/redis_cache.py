"""
Async Redis cache for translation and TTS results.
Reduces API costs by caching repeated translations.
"""

import hashlib
import hmac
import time
from collections import OrderedDict
from typing import Any, Optional

import structlog

from vaaniflow.config import build_redis_kwargs, settings
from vaaniflow.utils.logging import redact_sensitive_text

log = structlog.get_logger(__name__)


def _redact_redis_url(url: str) -> str:
    """Mask user:password credentials in Redis URLs before logging."""
    return redact_sensitive_text(url)


class TranslationCache:
    """
    Async Redis-backed cache for translation results.
    Falls back to in-memory dict if Redis is unavailable.
    """

    def __init__(self):
        self._redis: Any = None
        self._fallback_cache: OrderedDict[str, str] = OrderedDict()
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

    @staticmethod
    def _get_cache_pepper() -> bytes:
        """Resolve HMAC key for tenant-scoped cache key hashing."""
        if settings.cache_key_pepper.strip():
            return settings.cache_key_pepper.strip().encode("utf-8")
        if settings.api_key.strip():
            return hashlib.sha256(
                f"vaaniflow-cache-pepper:{settings.api_key.strip()}".encode("utf-8")
            ).digest()
        return b"vaaniflow-local-cache"

    def build_key(
        self,
        source_lang: str,
        target_lang: str,
        text: str,
        tenant_id: str = "local",
    ) -> str:
        """Build a tenant-scoped HMAC-SHA256 cache key without plaintext transcript."""
        payload = f"{tenant_id}\x00{source_lang}\x00{target_lang}\x00{text}".encode("utf-8")
        digest = hmac.new(self._get_cache_pepper(), payload, hashlib.sha256).hexdigest()
        return f"{source_lang}:{target_lang}:{digest}"

    async def _get_redis(self) -> Any:
        """Lazy-initialize Redis connection with failure cooldown."""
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
            # Test connection
            await client.ping()
            self._redis = client
            self._using_fallback = False
            self._next_retry_ts = 0.0
            log.info("redis_connected", url=_redact_redis_url(settings.redis_url))
            return self._redis
        except Exception as e:
            await self._close_client_safely(client)
            self._enter_fallback_cooldown()
            log.warning(
                "redis_unavailable_using_fallback",
                url=_redact_redis_url(settings.redis_url),
                error=redact_sensitive_text(str(e)),
                fallback="in_memory_dict",
            )
            return None

    async def get(self, key: str) -> Optional[str]:
        """
        Get a cached translation result.

        Args:
            key: Cache key (format: "source_lang:target_lang:text")

        Returns:
            Cached translation string or None on miss.
        """
        redis = await self._get_redis()

        if redis:
            try:
                result = await redis.get(f"vaaniflow:translation:{key}")
                if result:
                    log.debug("cache_hit", key=key[:50])
                return result
            except Exception as e:
                log.warning("cache_get_error", error=redact_sensitive_text(str(e)))
                await self._close_client_safely(redis)
                self._enter_fallback_cooldown()

        return self._fallback_cache.get(key)

    async def set(self, key: str, value: str, ttl: Optional[int] = None) -> bool:
        """
        Cache a translation result.

        Args:
            key: Cache key (format: "source_lang:target_lang:text")
            value: Translation result to cache.
            ttl: Time-to-live in seconds. Defaults to config value.

        Returns:
            True if successfully cached.
        """
        ttl = ttl or settings.cache_ttl_seconds
        redis = await self._get_redis()

        if redis:
            try:
                await redis.set(
                    f"vaaniflow:translation:{key}",
                    value,
                    ex=ttl,
                )
                log.debug("cache_set", key=key[:50], ttl=ttl)
                return True
            except Exception as e:
                log.warning("cache_set_error", error=redact_sensitive_text(str(e)))
                await self._close_client_safely(redis)
                self._enter_fallback_cooldown()

        if key in self._fallback_cache:
            self._fallback_cache.move_to_end(key)
        self._fallback_cache[key] = value
        while len(self._fallback_cache) > self._max_fallback_items:
            self._fallback_cache.popitem(last=False)
        return True

    async def invalidate(self, key: str) -> bool:
        """Delete a cached entry."""
        redis = await self._get_redis()

        if redis:
            try:
                await redis.delete(f"vaaniflow:translation:{key}")
                return True
            except Exception as e:
                log.warning("cache_invalidate_error", error=redact_sensitive_text(str(e)))
                await self._close_client_safely(redis)
                self._enter_fallback_cooldown()

        self._fallback_cache.pop(key, None)
        return True

    async def clear_all(self) -> bool:
        """Clear all VaaniFlow cache entries."""
        redis = await self._get_redis()

        if redis:
            try:
                keys = []
                async for key in redis.scan_iter(match="vaaniflow:*"):
                    keys.append(key)
                if keys:
                    await redis.delete(*keys)
                log.info("cache_cleared", keys_removed=len(keys))
                return True
            except Exception as e:
                log.warning("cache_clear_error", error=redact_sensitive_text(str(e)))
                await self._close_client_safely(redis)
                self._enter_fallback_cooldown()

        self._fallback_cache.clear()
        return True

    async def close(self) -> None:
        """Close the Redis connection."""
        if self._redis is not None:
            try:
                await self._redis.close()
            except Exception as e:
                log.warning("redis_close_error", error=redact_sensitive_text(str(e)))
            finally:
                self._redis = None
            log.info("redis_connection_closed")
