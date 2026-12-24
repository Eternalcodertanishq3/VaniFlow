"""
Streaming chunked AES-256-GCM envelope encryption with agile key-rotation headers.

Uses `cryptography.hazmat.primitives.ciphers.aead.AESGCM` exclusively (zero custom crypto).
Each chunk carries a unique 96-bit nonce (`nonce_prefix[4] || chunk_idx[8]`) and authenticates
`tenant_id`, `job_id`, `artifact_id`, `chunk_index`, and `is_final` as AAD to prevent tampering,
chunk reordering, truncation, and cross-tenant blob swapping while keeping RAM < 2 MB on 2 GB media.
"""

from __future__ import annotations

import base64
import json
import secrets
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO, Protocol

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ENVELOPE_MAGIC = b"VFE1"
DEFAULT_CHUNK_BYTES = 65_536  # 64 KiB
_DEK_BYTES = 32  # AES-256
_NONCE_PREFIX_BYTES = 4
_HEADER_LEN_STRUCT = struct.Struct(">I")
_CHUNK_LEN_STRUCT = struct.Struct(">I")
_NONCE_IDX_STRUCT = struct.Struct(">Q")


@dataclass(frozen=True)
class EnvelopeHeader:
    """Agile cryptographic envelope metadata prepended to encrypted payloads."""

    v: int
    kem: str
    sym: str
    kid: str
    chunk_bytes: int
    wrapped_dek: str
    nonce_prefix: str

    def to_bytes(self) -> bytes:
        return json.dumps(asdict(self), separators=(",", ":"), sort_keys=True).encode("utf-8")

    @classmethod
    def from_bytes(cls, raw: bytes) -> "EnvelopeHeader":
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict) or data.get("v") != 1 or data.get("sym") != "AES-256-GCM":
            raise ValueError("Unsupported or malformed cryptographic envelope header")
        return cls(
            v=int(data["v"]),
            kem=str(data["kem"]),
            sym=str(data["sym"]),
            kid=str(data["kid"]),
            chunk_bytes=int(data["chunk_bytes"]),
            wrapped_dek=str(data["wrapped_dek"]),
            nonce_prefix=str(data["nonce_prefix"]),
        )


class KeyWrappingProvider(Protocol):
    """Pluggable KEK wrapper protocol (local AES-256-GCM keyring or KMS/Vault Transit)."""

    kem_name: str

    @property
    def active_kid(self) -> str: ...

    def wrap_dek(self, dek: bytes) -> tuple[str, str]:
        """Return `(kid, base64_wrapped_dek)`."""
        ...

    def unwrap_dek(self, kid: str, wrapped_dek_b64: str) -> bytes:
        """Unwrap and return the raw 32-byte DEK using key `kid`."""
        ...


class LocalMasterKeyWrapper:
    """
    Multi-`kid` local master-key wrapper supporting zero-downtime 90-day key rotation.
    KEK wraps per-job DEKs via AES-256-GCM with `kid` bound as AAD.
    """

    kem_name = "local-aes256gcm-kw"

    def __init__(self, keys: dict[str, bytes], active_kid: str) -> None:
        if not keys:
            raise ValueError("At least one 32-byte master key is required")
        if active_kid not in keys:
            raise ValueError(f"active_kid '{active_kid}' not present in keyring")
        for kid, raw in keys.items():
            if len(raw) != _DEK_BYTES:
                raise ValueError(f"Master key '{kid}' must be exactly {_DEK_BYTES} bytes (got {len(raw)})")
        self._keys = dict(keys)
        self._active_kid = active_kid

    @property
    def active_kid(self) -> str:
        return self._active_kid

    @classmethod
    def from_json(cls, raw_json: str, active_kid: str | None = None) -> "LocalMasterKeyWrapper":
        parsed = json.loads(raw_json)
        if not isinstance(parsed, dict) or not parsed:
            raise ValueError("VAANIFLOW_MASTER_KEYS must be a non-empty JSON object of kid->base64(32B)")
        keys: dict[str, bytes] = {}
        for kid, b64_key in parsed.items():
            if not isinstance(kid, str) or not isinstance(b64_key, str) or not kid.strip():
                raise ValueError("Invalid entry in VAANIFLOW_MASTER_KEYS")
            keys[kid.strip()] = base64.b64decode(b64_key.strip(), validate=True)
        chosen = (active_kid or "").strip() or next(iter(keys))
        return cls(keys=keys, active_kid=chosen)

    def wrap_dek(self, dek: bytes) -> tuple[str, str]:
        kid = self._active_kid
        kek = self._keys[kid]
        nonce = secrets.token_bytes(12)
        aad = f"vf-kw-v1|{kid}".encode("utf-8")
        ct = AESGCM(kek).encrypt(nonce, dek, aad)
        return kid, base64.b64encode(nonce + ct).decode("ascii")

    def unwrap_dek(self, kid: str, wrapped_dek_b64: str) -> bytes:
        kek = self._keys.get(kid)
        if kek is None:
            raise KeyError(f"Unknown master key id '{kid}'")
        blob = base64.b64decode(wrapped_dek_b64.encode("ascii"), validate=True)
        if len(blob) < 12 + 16 + _DEK_BYTES:
            raise InvalidTag("Wrapped DEK payload is truncated")
        nonce, ct = blob[:12], blob[12:]
        aad = f"vf-kw-v1|{kid}".encode("utf-8")
        dek = AESGCM(kek).decrypt(nonce, ct, aad)
        if len(dek) != _DEK_BYTES:
            raise InvalidTag("Unwrapped DEK has unexpected length")
        return dek


def _build_chunk_aad(
    *,
    tenant_id: str,
    job_id: str,
    artifact_id: str,
    chunk_index: int,
    is_final: bool,
) -> bytes:
    payload: dict[str, Any] = {
        "a": artifact_id,
        "c": chunk_index,
        "f": 1 if is_final else 0,
        "j": job_id,
        "t": tenant_id,
    }
    return b"vf-env-v1|" + json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _chunk_nonce(nonce_prefix: bytes, chunk_index: int) -> bytes:
    return nonce_prefix + _NONCE_IDX_STRUCT.pack(chunk_index)


class EnvelopeCryptoProvider:
    """Per-job/artifact streaming AES-256-GCM envelope encryptor/decryptor."""

    def __init__(self, wrapper: KeyWrappingProvider, *, chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> None:
        if chunk_bytes < 1024:
            raise ValueError("chunk_bytes must be >= 1024")
        self._wrapper = wrapper
        self._chunk_bytes = chunk_bytes

    def generate_job_dek(self) -> tuple[bytes, str, str]:
        """Generate a fresh 256-bit DEK and wrap it with the active KEK."""
        dek = secrets.token_bytes(_DEK_BYTES)
        kid, wrapped_b64 = self._wrapper.wrap_dek(dek)
        return dek, kid, wrapped_b64

    def unwrap_job_dek(self, kid: str, wrapped_dek_b64: str) -> bytes:
        return self._wrapper.unwrap_dek(kid, wrapped_dek_b64)

    def encrypt_stream(
        self,
        src: BinaryIO,
        dst: BinaryIO,
        *,
        tenant_id: str,
        job_id: str,
        artifact_id: str,
        dek: bytes | None = None,
        kid: str | None = None,
        wrapped_dek: str | None = None,
    ) -> EnvelopeHeader:
        """Encrypt `src` stream into `dst` in authenticated fixed-size chunks."""
        if dek is None:
            active_dek, active_kid, active_wrapped = self.generate_job_dek()
        else:
            if len(dek) != _DEK_BYTES:
                raise ValueError(f"DEK must be {_DEK_BYTES} bytes")
            if kid is not None and wrapped_dek is not None:
                active_dek, active_kid, active_wrapped = dek, kid, wrapped_dek
            else:
                active_kid, active_wrapped = self._wrapper.wrap_dek(dek)
                active_dek = dek

        nonce_prefix = secrets.token_bytes(_NONCE_PREFIX_BYTES)
        header = EnvelopeHeader(
            v=1,
            kem=self._wrapper.kem_name,
            sym="AES-256-GCM",
            kid=active_kid,
            chunk_bytes=self._chunk_bytes,
            wrapped_dek=active_wrapped,
            nonce_prefix=base64.b64encode(nonce_prefix).decode("ascii"),
        )
        header_raw = header.to_bytes()
        dst.write(ENVELOPE_MAGIC)
        dst.write(_HEADER_LEN_STRUCT.pack(len(header_raw)))
        dst.write(header_raw)

        aead = AESGCM(active_dek)
        chunk_index = 0
        pending = src.read(self._chunk_bytes)
        while True:
            nxt = src.read(self._chunk_bytes)
            is_final = len(nxt) == 0
            aad = _build_chunk_aad(
                tenant_id=tenant_id,
                job_id=job_id,
                artifact_id=artifact_id,
                chunk_index=chunk_index,
                is_final=is_final,
            )
            ct = aead.encrypt(_chunk_nonce(nonce_prefix, chunk_index), pending, aad)
            dst.write(_CHUNK_LEN_STRUCT.pack(len(ct)))
            dst.write(ct)
            if is_final:
                break
            pending = nxt
            chunk_index += 1
        return header

    def decrypt_stream(
        self,
        src: BinaryIO,
        dst: BinaryIO,
        *,
        tenant_id: str,
        job_id: str,
        artifact_id: str,
        override_dek: bytes | None = None,
    ) -> EnvelopeHeader:
        """Decrypt and authenticate all chunks from `src` into `dst`."""
        magic = src.read(len(ENVELOPE_MAGIC))
        if magic != ENVELOPE_MAGIC:
            raise ValueError("Invalid encrypted envelope magic bytes")
        raw_hlen = src.read(_HEADER_LEN_STRUCT.size)
        if len(raw_hlen) != _HEADER_LEN_STRUCT.size:
            raise ValueError("Truncated envelope header length")
        (header_len,) = _HEADER_LEN_STRUCT.unpack(raw_hlen)
        if header_len <= 0 or header_len > 65_536:
            raise ValueError("Invalid envelope header size")
        header_bytes = src.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError("Truncated envelope header body")

        header = EnvelopeHeader.from_bytes(header_bytes)
        nonce_prefix = base64.b64decode(header.nonce_prefix.encode("ascii"), validate=True)
        if len(nonce_prefix) != _NONCE_PREFIX_BYTES:
            raise ValueError("Invalid nonce prefix length")

        dek = override_dek if override_dek is not None else self._wrapper.unwrap_dek(header.kid, header.wrapped_dek)
        aead = AESGCM(dek)

        chunk_index = 0
        saw_final = False
        while True:
            raw_clen = src.read(_CHUNK_LEN_STRUCT.size)
            if not raw_clen:
                break
            if len(raw_clen) != _CHUNK_LEN_STRUCT.size:
                raise InvalidTag("Truncated ciphertext chunk length")
            (clen,) = _CHUNK_LEN_STRUCT.unpack(raw_clen)
            ct = src.read(clen)
            if len(ct) != clen:
                raise InvalidTag("Truncated ciphertext chunk body")

            # Peek whether another chunk follows so we know whether this chunk must carry is_final=1
            peek = src.read(1)
            is_final = len(peek) == 0
            if peek:
                src.seek(-1, 1)

            aad = _build_chunk_aad(
                tenant_id=tenant_id,
                job_id=job_id,
                artifact_id=artifact_id,
                chunk_index=chunk_index,
                is_final=is_final,
            )
            pt = aead.decrypt(_chunk_nonce(nonce_prefix, chunk_index), ct, aad)
            dst.write(pt)
            if is_final:
                saw_final = True
                break
            chunk_index += 1

        if not saw_final:
            raise InvalidTag("Encrypted stream missing authenticated final chunk")
        return header

    def encrypt_bytes(
        self,
        data: bytes,
        *,
        tenant_id: str,
        job_id: str,
        artifact_id: str,
        dek: bytes | None = None,
        kid: str | None = None,
        wrapped_dek: str | None = None,
    ) -> tuple[bytes, EnvelopeHeader]:
        import io

        buf_in = io.BytesIO(data)
        buf_out = io.BytesIO()
        header = self.encrypt_stream(
            buf_in,
            buf_out,
            tenant_id=tenant_id,
            job_id=job_id,
            artifact_id=artifact_id,
            dek=dek,
            kid=kid,
            wrapped_dek=wrapped_dek,
        )
        return buf_out.getvalue(), header

    def decrypt_bytes(
        self,
        blob: bytes,
        *,
        tenant_id: str,
        job_id: str,
        artifact_id: str,
        override_dek: bytes | None = None,
    ) -> bytes:
        import io

        buf_in = io.BytesIO(blob)
        buf_out = io.BytesIO()
        self.decrypt_stream(
            buf_in,
            buf_out,
            tenant_id=tenant_id,
            job_id=job_id,
            artifact_id=artifact_id,
            override_dek=override_dek,
        )
        return buf_out.getvalue()

    def encrypt_file_streaming(
        self,
        src_path: Path,
        dst_path: Path,
        *,
        tenant_id: str,
        job_id: str,
        artifact_id: str,
        dek: bytes | None = None,
        kid: str | None = None,
        wrapped_dek: str | None = None,
    ) -> EnvelopeHeader:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with open(src_path, "rb") as fin, open(dst_path, "wb") as fout:
            return self.encrypt_stream(
                fin,
                fout,
                tenant_id=tenant_id,
                job_id=job_id,
                artifact_id=artifact_id,
                dek=dek,
                kid=kid,
                wrapped_dek=wrapped_dek,
            )

    def decrypt_file_streaming(
        self,
        src_path: Path,
        dst_path: Path,
        *,
        tenant_id: str,
        job_id: str,
        artifact_id: str,
        override_dek: bytes | None = None,
    ) -> EnvelopeHeader:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with open(src_path, "rb") as fin, open(dst_path, "wb") as fout:
            return self.decrypt_stream(
                fin,
                fout,
                tenant_id=tenant_id,
                job_id=job_id,
                artifact_id=artifact_id,
                override_dek=override_dek,
            )
