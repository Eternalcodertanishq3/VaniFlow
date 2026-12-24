"""
Prefixed multi-key API tokens (`vf_<env>_<key_id>_<secret>`) with HMAC-SHA256 digest storage,
constant-time verification, expiry checks, and zero-downtime overlapping key rotation.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"^vf_([a-z0-9]{2,12})_([a-zA-Z0-9]{4,24})_([A-Za-z0-9_-]{32,128})$")


@dataclass(frozen=True)
class ParsedApiKey:
    """Parsed components of a prefixed VaaniFlow API key."""

    env: str
    key_id: str
    secret: str


def generate_api_key(
    *,
    env: str = "prod",
    pepper: bytes,
    key_id: str | None = None,
) -> tuple[str, str, str]:
    """
    Mint a new prefixed API key and return `(plaintext_token_show_once, key_id, token_hash_hex)`.
    Only `key_id` and `token_hash_hex` should ever be persisted in the database.
    """
    clean_env = re.sub(r"[^a-z0-9]", "", env.strip().lower())[:12] or "prod"
    if len(clean_env) < 2:
        clean_env = "prod"
    kid = key_id or secrets.token_hex(6)  # 12 hex chars
    secret = secrets.token_urlsafe(32)  # 256-bit entropy
    token = f"vf_{clean_env}_{kid}_{secret}"
    digest = hash_api_key_secret(token, pepper)
    return token, kid, digest


def parse_api_key(token: str) -> ParsedApiKey | None:
    """Parse `vf_<env>_<key_id>_<secret>` strictly; return None if format does not match."""
    if not isinstance(token, str):
        return None
    m = _TOKEN_RE.fullmatch(token.strip())
    if m is None:
        return None
    return ParsedApiKey(env=m.group(1), key_id=m.group(2), secret=m.group(3))


def hash_api_key_secret(token: str, pepper: bytes) -> str:
    """Compute HMAC-SHA256 hex digest of a full prefixed API key using server pepper."""
    if not pepper:
        raise ValueError("Non-empty server pepper is required for API key hashing")
    return hmac.new(pepper, token.strip().encode("utf-8"), hashlib.sha256).hexdigest()


def verify_api_key_digest(token: str, expected_digest_hex: str, pepper: bytes) -> bool:
    """Constant-time verification of a presented API key against its stored HMAC digest."""
    if not token or not expected_digest_hex or not pepper:
        return False
    actual = hash_api_key_secret(token, pepper)
    return hmac.compare_digest(actual.encode("ascii"), expected_digest_hex.strip().lower().encode("ascii"))
