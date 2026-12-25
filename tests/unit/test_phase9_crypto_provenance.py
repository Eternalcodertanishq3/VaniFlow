"""
Unit tests for Phase 9 cryptographic primitives, transport security, C2PA v2.2 provenance,
agile signing envelopes, and imperceptible spread-spectrum audio watermarking.
"""

from __future__ import annotations

import base64
import io
import json
import secrets
import ssl
import wave
from pathlib import Path

import numpy as np
import pytest
from cryptography.exceptions import InvalidTag

from vaaniflow.compliance.erasure import enforce_zero_retention_policy
from vaaniflow.config import Settings
from vaaniflow.crypto.api_keys import (
    generate_api_key,
    hash_api_key_secret,
    parse_api_key,
    verify_api_key_digest,
)
from vaaniflow.crypto.envelope import (
    EnvelopeCryptoProvider,
    LocalMasterKeyWrapper,
)
from vaaniflow.crypto.tls import build_outbound_ssl_context, build_tls13_ssl_context
from vaaniflow.provenance.c2pa_signer import (
    build_c2pa_manifest,
    sign_and_write_provenance_sidecar,
    verify_provenance_sidecar,
)
from vaaniflow.provenance.pqc_sign import (
    canonical_json_bytes,
    create_signer,
    verify_signature_envelope,
)
from vaaniflow.provenance.watermark import detect_audio_watermark, embed_audio_watermark


def _make_wav_bytes(duration_s: float = 0.5, sr: int = 16000) -> bytes:
    n = int(sr * duration_s)
    t = np.linspace(0.0, duration_s, n, endpoint=False)
    samples = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def test_tls13_ssl_context_enforces_minimum_version():
    ctx_strict = build_tls13_ssl_context(enforce_tls13=True)
    assert ctx_strict.minimum_version == ssl.TLSVersion.TLSv1_3
    assert ctx_strict.check_hostname is True
    assert ctx_strict.verify_mode == ssl.CERT_REQUIRED

    cfg_default = Settings(_env_file=None, ENFORCE_TLS13_OUTBOUND=False)  # type: ignore[call-arg]
    assert build_outbound_ssl_context(cfg_default) is None

    cfg_strict = Settings(_env_file=None, ENFORCE_TLS13_OUTBOUND=True)  # type: ignore[call-arg]
    ctx_out = build_outbound_ssl_context(cfg_strict)
    assert ctx_out is not None and ctx_out.minimum_version == ssl.TLSVersion.TLSv1_3


def test_envelope_crypto_chunked_roundtrip_tamper_aad_and_key_rotation(tmp_path: Path):
    k1 = secrets.token_bytes(32)
    k2 = secrets.token_bytes(32)
    wrapper_v1 = LocalMasterKeyWrapper(keys={"k1": k1}, active_kid="k1")
    provider_v1 = EnvelopeCryptoProvider(wrapper_v1, chunk_bytes=1024)

    payload = b"VaaniFlow secret pre-release film audio! " * 120  # Multi-chunk (> 4 KiB)
    ct_blob, header = provider_v1.encrypt_bytes(
        payload,
        tenant_id="studio_a",
        job_id="job-123",
        artifact_id="art-1",
    )
    assert header.kid == "k1"
    assert header.sym == "AES-256-GCM"
    assert payload not in ct_blob

    # Exact roundtrip succeeds
    pt = provider_v1.decrypt_bytes(ct_blob, tenant_id="studio_a", job_id="job-123", artifact_id="art-1")
    assert pt == payload

    # 1-byte tamper fails GCM authentication
    tampered = bytearray(ct_blob)
    tampered[-5] ^= 0x01
    with pytest.raises(InvalidTag):
        provider_v1.decrypt_bytes(bytes(tampered), tenant_id="studio_a", job_id="job-123", artifact_id="art-1")

    # Cross-job / cross-tenant AAD swap fails GCM authentication
    with pytest.raises(InvalidTag):
        provider_v1.decrypt_bytes(ct_blob, tenant_id="studio_b", job_id="job-123", artifact_id="art-1")
    with pytest.raises(InvalidTag):
        provider_v1.decrypt_bytes(ct_blob, tenant_id="studio_a", job_id="job-999", artifact_id="art-1")

    # 90-day key rotation: k1 stays decryptable while new payloads encrypt under k2
    keyring_json = json.dumps(
        {
            "k1": base64.b64encode(k1).decode("ascii"),
            "k2": base64.b64encode(k2).decode("ascii"),
        }
    )
    wrapper_v2 = LocalMasterKeyWrapper.from_json(keyring_json, active_kid="k2")
    provider_v2 = EnvelopeCryptoProvider(wrapper_v2, chunk_bytes=1024)
    assert provider_v2.decrypt_bytes(ct_blob, tenant_id="studio_a", job_id="job-123", artifact_id="art-1") == payload

    src_file = tmp_path / "source.wav"
    enc_file = tmp_path / "source.wav.enc"
    dec_file = tmp_path / "restored.wav"
    src_file.write_bytes(payload)
    hdr2 = provider_v2.encrypt_file_streaming(
        src_file,
        enc_file,
        tenant_id="studio_a",
        job_id="job-456",
        artifact_id="art-2",
    )
    assert hdr2.kid == "k2"
    provider_v2.decrypt_file_streaming(
        enc_file,
        dec_file,
        tenant_id="studio_a",
        job_id="job-456",
        artifact_id="art-2",
    )
    assert dec_file.read_bytes() == payload


def test_prefixed_api_key_generation_hashing_and_constant_time_verify():
    pepper = b"test-pepper-32-bytes-minimum-xyz"
    token, kid, digest = generate_api_key(env="prod", pepper=pepper)
    assert token.startswith(f"vf_prod_{kid}_")
    parsed = parse_api_key(token)
    assert parsed is not None
    assert parsed.env == "prod"
    assert parsed.key_id == kid
    assert verify_api_key_digest(token, digest, pepper) is True
    assert verify_api_key_digest(token + "x", digest, pepper) is False
    assert verify_api_key_digest(token, digest, b"wrong-pepper") is False
    assert digest == hash_api_key_secret(token, pepper)
    assert parse_api_key("not-a-valid-key") is None


def test_zero_retention_policy_blocks_cloud_and_allows_local():
    enforce_zero_retention_policy(
        enterprise_zero_retention=True,
        tts_provider="indic_parler",
        translation_provider="indictrans2",
        transcription_provider="whisper",
    )
    with pytest.raises(ValueError, match="ENTERPRISE_ZERO_RETENTION"):
        enforce_zero_retention_policy(
            enterprise_zero_retention=True,
            tts_provider="elevenlabs",
        )
    with pytest.raises(ValueError, match="ENTERPRISE_ZERO_RETENTION"):
        enforce_zero_retention_policy(
            enterprise_zero_retention=True,
            transcription_provider="assemblyai",
        )
    # Disabled policy allows cloud providers
    enforce_zero_retention_policy(
        enterprise_zero_retention=False,
        tts_provider="sarvam",
        translation_provider="google",
    )


@pytest.mark.parametrize("alg", ["ecdsa-p256", "ed25519"])
def test_agile_signature_envelope_roundtrip_and_tamper(alg: str):
    signer = create_signer(alg)
    payload = canonical_json_bytes({"job": "abc", "action": "c2pa.dubbed"})
    env = signer.sign(payload)
    assert env.sig_alg == alg
    assert verify_signature_envelope(payload, env) is True
    assert verify_signature_envelope(payload + b"!", env) is False


def test_c2pa_v22_manifest_sidecar_sign_verify_and_tamper(tmp_path: Path):
    asset = tmp_path / "dubbed.wav"
    asset.write_bytes(_make_wav_bytes())

    manifest = build_c2pa_manifest(
        job_id="00000000-0000-4000-8000-000000000001",
        output_sha256="a" * 64,
        source_language="en",
        target_language="hi",
        tts_provider="indic_parler",
        translation_provider="indictrans2",
        offline_mode=True,
        voice_cloning_used=True,
        lipsync_used=True,
        consent_id="consent-1",
        watermark_present=True,
    )
    assert manifest["c2pa_version"] == "2.2"
    action_names = {a["action"] for a in manifest["assertions"][0]["data"]["actions"]}
    assert {"c2pa.translated", "c2pa.dubbed", "c2pa.ai_generated_audio", "c2pa.facial_manipulation"} <= action_names

    sidecar, _doc = sign_and_write_provenance_sidecar(
        asset,
        job_id="00000000-0000-4000-8000-000000000001",
        source_language="en",
        target_language="hi",
        tts_provider="indic_parler",
        translation_provider="indictrans2",
        offline_mode=True,
        sig_alg="ed25519",
    )
    ok, details = verify_provenance_sidecar(sidecar, asset_path=asset)
    assert ok is True
    assert details["signature_valid"] is True
    assert details["asset_hash_valid"] is True
    assert details["sig_alg"] == "ed25519"

    # Tampering the dubbed media invalidates asset hash verification
    asset.write_bytes(asset.read_bytes() + b"\x00\x01")
    ok_bad, details_bad = verify_provenance_sidecar(sidecar, asset_path=asset)
    assert ok_bad is False
    assert details_bad["reason"] == "asset_hash_mismatch"


def test_audio_watermark_embed_high_snr_and_detect():
    wav = _make_wav_bytes(duration_s=1.0, sr=16000)
    watermarked, emb = embed_audio_watermark(wav, "job-wm-42", strength=0.002)
    assert emb.applied is True
    assert emb.snr_db is not None and emb.snr_db > 35.0

    hit = detect_audio_watermark(watermarked, "job-wm-42", threshold=0.04)
    miss = detect_audio_watermark(watermarked, "different-id", threshold=0.04)
    assert hit.detected is True
    assert hit.correlation > 0.25
    assert miss.detected is False
