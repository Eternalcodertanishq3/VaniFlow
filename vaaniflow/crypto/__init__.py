"""
Phase 9 cryptographic primitives (standard library + `cryptography` only — zero custom crypto):
- TLS 1.3 / mTLS transport helpers (`tls`)
- Streaming chunked AES-256-GCM envelope encryption with `kid` rotation (`envelope`)
- Prefixed hashed `vf_` multi-key API tokens (`api_keys`)
"""

from vaaniflow.crypto.api_keys import (
    ParsedApiKey,
    generate_api_key,
    hash_api_key_secret,
    parse_api_key,
    verify_api_key_digest,
)
from vaaniflow.crypto.envelope import (
    EnvelopeCryptoProvider,
    EnvelopeHeader,
    KeyWrappingProvider,
    LocalMasterKeyWrapper,
)
from vaaniflow.crypto.tls import build_outbound_ssl_context, build_tls13_ssl_context

__all__ = [
    "EnvelopeCryptoProvider",
    "EnvelopeHeader",
    "KeyWrappingProvider",
    "LocalMasterKeyWrapper",
    "ParsedApiKey",
    "build_outbound_ssl_context",
    "build_tls13_ssl_context",
    "generate_api_key",
    "hash_api_key_secret",
    "parse_api_key",
    "verify_api_key_digest",
]
