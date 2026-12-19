"""
Unit tests for the Redis translation cache.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from vaaniflow.cache.redis_cache import TranslationCache, _redact_redis_url
from vaaniflow.config import settings


@pytest.mark.asyncio
async def test_cache_miss_returns_none():
    """Cache miss should return None."""
    cache = TranslationCache()
    cache._using_fallback = True  # Force in-memory mode

    result = await cache.get("nonexistent_key")
    assert result is None


@pytest.mark.asyncio
async def test_cache_set_and_get():
    """Cache set followed by get should return the value."""
    cache = TranslationCache()
    cache._using_fallback = True  # Force in-memory mode

    key = "en:hi:Hello world"
    value = "नमस्ते दुनिया"

    await cache.set(key, value)
    result = await cache.get(key)

    assert result == value


@pytest.mark.asyncio
async def test_cache_invalidate():
    """Invalidated keys should return None on get."""
    cache = TranslationCache()
    cache._using_fallback = True

    key = "en:hi:Test"
    await cache.set(key, "परीक्षा")
    await cache.invalidate(key)

    result = await cache.get(key)
    assert result is None


@pytest.mark.asyncio
async def test_cache_clear_all():
    """Clear all should remove all cached entries."""
    cache = TranslationCache()
    cache._using_fallback = True

    await cache.set("key1", "value1")
    await cache.set("key2", "value2")
    await cache.clear_all()

    assert await cache.get("key1") is None
    assert await cache.get("key2") is None


@pytest.mark.asyncio
async def test_cache_falls_back_to_memory_on_redis_failure():
    """When Redis is unavailable, cache should use in-memory fallback."""
    cache = TranslationCache()
    # Don't connect to Redis — should fall back to in-memory
    cache._using_fallback = True

    key = "en:ta:Good morning"
    value = "காலை வணக்கம்"

    success = await cache.set(key, value)
    assert success is True

    result = await cache.get(key)
    assert result == value


@pytest.mark.asyncio
async def test_cache_set_returns_true():
    """Cache set should return True on success."""
    cache = TranslationCache()
    cache._using_fallback = True

    result = await cache.set("key", "value")
    assert result is True


@pytest.mark.asyncio
async def test_cache_multiple_keys():
    """Multiple different keys should be stored independently."""
    cache = TranslationCache()
    cache._using_fallback = True

    await cache.set("en:hi:hello", "नमस्ते")
    await cache.set("en:hi:world", "दुनिया")
    await cache.set("en:ta:hello", "வணக்கம்")

    assert await cache.get("en:hi:hello") == "नमस्ते"
    assert await cache.get("en:hi:world") == "दुनिया"
    assert await cache.get("en:ta:hello") == "வணக்கம்"


def test_build_key_is_tenant_scoped_hmac_without_plaintext(monkeypatch):
    """build_key produces tenant-scoped HMAC-SHA256 hex digest with zero plaintext transcript."""
    monkeypatch.setattr(settings, "cache_key_pepper", "super-secret-pepper")
    cache = TranslationCache()

    secret_phrase = "My bank PIN is 9876"
    k_t1 = cache.build_key("en", "hi", secret_phrase, tenant_id="tenant_a")
    k_t2 = cache.build_key("en", "hi", secret_phrase, tenant_id="tenant_b")

    assert k_t1.startswith("en:hi:")
    assert k_t2.startswith("en:hi:")
    assert k_t1 != k_t2
    assert secret_phrase not in k_t1
    assert "9876" not in k_t1
    digest = k_t1.split(":", 2)[2]
    assert len(digest) == 64
    assert all(c in "0123456789abcdef" for c in digest)

    # Same inputs produce deterministic digest
    assert cache.build_key("en", "hi", secret_phrase, tenant_id="tenant_a") == k_t1

    # Fallback derivation when pepper is empty uses api_key or local domain separator
    monkeypatch.setattr(settings, "cache_key_pepper", "")
    monkeypatch.setattr(settings, "api_key", "api-key-123456")
    k_api = cache.build_key("en", "hi", secret_phrase, tenant_id="tenant_a")
    assert k_api != k_t1

    monkeypatch.setattr(settings, "api_key", "")
    k_local = cache.build_key("en", "hi", secret_phrase, tenant_id="tenant_a")
    assert k_local != k_api


def test_redact_redis_url_masks_credentials():
    """Redis URL helper masks embedded passwords."""
    assert _redact_redis_url("redis://:supersecret@redis:6379/0") == "redis://***:***@redis:6379/0"
    assert _redact_redis_url("rediss://vaaniflow:pw123@redis:6380") == "rediss://***:***@redis:6380"


@pytest.mark.asyncio
async def test_redis_tls_kwargs_and_error_redaction(monkeypatch):
    """TranslationCache passes TLS kwargs for rediss:// and redacts credentials in error logs."""
    monkeypatch.setattr(settings, "redis_url", "rediss://vaaniflow:mysecretpw@redis.local:6380/0")
    monkeypatch.setattr(settings, "redis_ssl_ca_certs", "/etc/ssl/ca.pem")
    cache = TranslationCache()

    mock_client = MagicMock()
    mock_client.ping = AsyncMock(
        side_effect=ConnectionError("failed rediss://vaaniflow:mysecretpw@redis.local:6380/0")
    )
    mock_client.close = AsyncMock()

    with patch("redis.asyncio.from_url", return_value=mock_client) as mock_from_url, \
         patch("vaaniflow.cache.redis_cache.log.warning") as mock_warn:
        res = await cache._get_redis()

    assert res is None
    assert mock_from_url.call_args.kwargs["ssl_ca_certs"] == "/etc/ssl/ca.pem"
    warn_kwargs = mock_warn.call_args.kwargs
    assert "mysecretpw" not in warn_kwargs["url"]
    assert "mysecretpw" not in warn_kwargs["error"]
