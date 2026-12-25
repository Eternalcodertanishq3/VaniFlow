"""
TLS 1.3 (RFC 8446) and mTLS SSLContext builders for outbound provider HTTP clients
and `rediss://` cache/repository connections.
"""

from __future__ import annotations

import ssl
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vaaniflow.config import Settings


def build_tls13_ssl_context(
    *,
    enforce_tls13: bool = True,
    ca_certs: str | None = None,
    client_cert: str | None = None,
    client_key: str | None = None,
) -> ssl.SSLContext:
    """
    Create a verified client SSLContext enforcing TLS 1.3 by default (RFC 8446)
    with optional CA bundle and mTLS client certificate pair.
    """
    cafile = ca_certs.strip() if ca_certs and ca_certs.strip() else None
    ctx = ssl.create_default_context(purpose=ssl.Purpose.SERVER_AUTH, cafile=cafile)
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    if enforce_tls13:
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    else:
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2

    cert_path = client_cert.strip() if client_cert and client_cert.strip() else None
    key_path = client_key.strip() if client_key and client_key.strip() else None
    if cert_path:
        ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)
    return ctx


def build_outbound_ssl_context(cfg: Settings) -> ssl.SSLContext | None:
    """
    Return a strict TLS 1.3 SSLContext when `ENFORCE_TLS13_OUTBOUND=true` (or custom
    CA/mTLS certs are configured), otherwise `None` to use aiohttp defaults.
    """
    enforce = bool(getattr(cfg, "enforce_tls13_outbound", False))
    ca_certs = str(getattr(cfg, "outbound_tls_ca_certs", "") or "").strip()
    if not enforce and not ca_certs:
        return None
    return build_tls13_ssl_context(enforce_tls13=enforce, ca_certs=ca_certs or None)
