"""
Agile cryptographic signing envelope supporting classical (`ecdsa-p256`, `ed25519`)
via `cryptography` and optional NIST FIPS 204/205 PQC (`ml-dsa-65`, `slh-dsa-sha2-128s`)
when `liboqs-python` (`oqs`) is installed — zero custom cryptography.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519

SUPPORTED_CLASSICAL_ALGS: frozenset[str] = frozenset({"ecdsa-p256", "ed25519"})
SUPPORTED_PQC_ALGS: frozenset[str] = frozenset({"ml-dsa-65", "slh-dsa-sha2-128s"})
_OQS_ALG_MAP = {
    "ml-dsa-65": "ML-DSA-65",
    "slh-dsa-sha2-128s": "SLH-DSA-SHA2-128s",
}


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    """Deterministic UTF-8 canonical JSON serialization for signing & verification."""
    return json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode("utf-8")


@dataclass(frozen=True)
class SignatureEnvelope:
    """Algorithm-agile detached signature envelope (`NIST IR 8547` ready)."""

    v: int
    sig_alg: str
    kid: str
    payload_sha256: str
    signature_b64: str
    public_key_b64: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SignatureEnvelope":
        if not isinstance(data, dict) or data.get("v") != 1:
            raise ValueError("Unsupported signature envelope version")
        return cls(
            v=int(data["v"]),
            sig_alg=str(data["sig_alg"]),
            kid=str(data["kid"]),
            payload_sha256=str(data["payload_sha256"]),
            signature_b64=str(data["signature_b64"]),
            public_key_b64=str(data["public_key_b64"]),
        )


class ManifestSigner(Protocol):
    sig_alg: str
    kid: str

    def sign(self, payload: bytes) -> SignatureEnvelope: ...


class _EcdsaP256Signer:
    sig_alg = "ecdsa-p256"

    def __init__(self, *, private_key: ec.EllipticCurvePrivateKey | None = None, kid: str | None = None) -> None:
        self._sk = private_key if private_key is not None else ec.generate_private_key(ec.SECP256R1())
        self._pk_der = self._sk.public_key().public_bytes(
            encoding=serialization.Encoding.DER,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        self.kid = kid or hashlib.sha256(self._pk_der).hexdigest()[:16]

    def sign(self, payload: bytes) -> SignatureEnvelope:
        sig = self._sk.sign(payload, ec.ECDSA(hashes.SHA256()))
        return SignatureEnvelope(
            v=1,
            sig_alg=self.sig_alg,
            kid=self.kid,
            payload_sha256=hashlib.sha256(payload).hexdigest(),
            signature_b64=base64.b64encode(sig).decode("ascii"),
            public_key_b64=base64.b64encode(self._pk_der).decode("ascii"),
        )


class _Ed25519Signer:
    sig_alg = "ed25519"

    def __init__(self, *, private_key: ed25519.Ed25519PrivateKey | None = None, kid: str | None = None) -> None:
        self._sk = private_key if private_key is not None else ed25519.Ed25519PrivateKey.generate()
        self._pk_raw = self._sk.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        self.kid = kid or hashlib.sha256(self._pk_raw).hexdigest()[:16]

    def sign(self, payload: bytes) -> SignatureEnvelope:
        sig = self._sk.sign(payload)
        return SignatureEnvelope(
            v=1,
            sig_alg=self.sig_alg,
            kid=self.kid,
            payload_sha256=hashlib.sha256(payload).hexdigest(),
            signature_b64=base64.b64encode(sig).decode("ascii"),
            public_key_b64=base64.b64encode(self._pk_raw).decode("ascii"),
        )


class _OqsPqcSigner:
    """Optional FIPS 204/205 signer via `liboqs-python` (`oqs`) when installed."""

    def __init__(self, sig_alg: str, *, kid: str | None = None) -> None:
        import oqs  # type: ignore[import-not-found]

        if sig_alg not in _OQS_ALG_MAP:
            raise ValueError(f"Unsupported PQC algorithm: {sig_alg}")
        self.sig_alg = sig_alg
        self._oqs_name = _OQS_ALG_MAP[sig_alg]
        self._signer = oqs.Signature(self._oqs_name)
        self._pk_bytes = bytes(self._signer.generate_keypair())
        self.kid = kid or hashlib.sha256(self._pk_bytes).hexdigest()[:16]

    def sign(self, payload: bytes) -> SignatureEnvelope:
        sig = bytes(self._signer.sign(payload))
        return SignatureEnvelope(
            v=1,
            sig_alg=self.sig_alg,
            kid=self.kid,
            payload_sha256=hashlib.sha256(payload).hexdigest(),
            signature_b64=base64.b64encode(sig).decode("ascii"),
            public_key_b64=base64.b64encode(self._pk_bytes).decode("ascii"),
        )


def create_signer(sig_alg: str = "ecdsa-p256", *, kid: str | None = None) -> ManifestSigner:
    """Instantiate a signer for the requested algorithm (classical or optional PQC)."""
    alg = sig_alg.strip().lower()
    if alg == "ecdsa-p256":
        return _EcdsaP256Signer(kid=kid)
    if alg == "ed25519":
        return _Ed25519Signer(kid=kid)
    if alg in SUPPORTED_PQC_ALGS:
        return _OqsPqcSigner(alg, kid=kid)
    raise ValueError(
        f"Unsupported signing algorithm '{sig_alg}'. Supported: {sorted(SUPPORTED_CLASSICAL_ALGS | SUPPORTED_PQC_ALGS)}"
    )


def verify_signature_envelope(payload: bytes, envelope: SignatureEnvelope) -> bool:
    """Verify payload SHA-256 and cryptographic signature under the envelope's declared algorithm."""
    if hashlib.sha256(payload).hexdigest() != envelope.payload_sha256:
        return False
    try:
        sig = base64.b64decode(envelope.signature_b64.encode("ascii"), validate=True)
        pk_bytes = base64.b64decode(envelope.public_key_b64.encode("ascii"), validate=True)
        alg = envelope.sig_alg.strip().lower()
        if alg == "ecdsa-p256":
            pk_ec = serialization.load_der_public_key(pk_bytes)
            if not isinstance(pk_ec, ec.EllipticCurvePublicKey):
                return False
            pk_ec.verify(sig, payload, ec.ECDSA(hashes.SHA256()))
            return True
        if alg == "ed25519":
            pk_ed = ed25519.Ed25519PublicKey.from_public_bytes(pk_bytes)
            pk_ed.verify(sig, payload)
            return True
        if alg in _OQS_ALG_MAP:
            import oqs  # type: ignore[import-not-found]

            with oqs.Signature(_OQS_ALG_MAP[alg]) as verifier:
                return bool(verifier.verify(payload, sig, pk_bytes))
        return False
    except (InvalidSignature, ValueError, TypeError, ImportError):
        return False
