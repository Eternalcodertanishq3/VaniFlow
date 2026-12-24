"""
C2PA v2.2 Content Credentials manifest builder, signer, and verifier.

Records `c2pa.actions` (`c2pa.dubbed`, `c2pa.translated`, `c2pa.ai_generated_audio`,
and optional `c2pa.facial_manipulation`), `c2pa.training-mining: notAllowed`,
EU AI Act Art. 50 AI-disclosure metadata, and output SHA-256 digest.

When `c2pa-python` is not installed, writes and cryptographically signs a detached
`<output>.c2pa.json` provenance sidecar verified by `verify_provenance_sidecar()`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vaaniflow.provenance.pqc_sign import (
    ManifestSigner,
    SignatureEnvelope,
    canonical_json_bytes,
    create_signer,
    verify_signature_envelope,
)
from vaaniflow.storage.artifact_store import compute_file_sha256, write_text_atomic

C2PA_SPEC_VERSION = "2.2"


def build_c2pa_manifest(
    *,
    job_id: str,
    output_sha256: str,
    source_language: str,
    target_language: str,
    tts_provider: str,
    translation_provider: str,
    offline_mode: bool = False,
    voice_cloning_used: bool = False,
    lipsync_used: bool = False,
    consent_id: str | None = None,
    watermark_present: bool = False,
    claim_generator: str = "VaaniFlow/2.0.0",
) -> dict[str, Any]:
    """Construct a C2PA v2.2-compatible Content Credentials manifest dictionary."""
    actions: list[dict[str, Any]] = [
        {
            "action": "c2pa.translated",
            "parameters": {
                "source_language": source_language,
                "target_language": target_language,
                "engine": translation_provider,
                "offline_mode": bool(offline_mode),
            },
        },
        {
            "action": "c2pa.dubbed",
            "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
            "parameters": {
                "target_language": target_language,
                "tts_provider": tts_provider,
                "voice_cloning_used": bool(voice_cloning_used),
            },
        },
        {
            "action": "c2pa.ai_generated_audio",
            "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
        },
    ]
    if lipsync_used:
        actions.append(
            {
                "action": "c2pa.facial_manipulation",
                "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
            }
        )

    assertions: list[dict[str, Any]] = [
        {"label": "c2pa.actions.v2", "data": {"actions": actions}},
        {
            "label": "c2pa.training-mining",
            "data": {
                "entries": {
                    "c2pa.ai_generative_training": {"use": "notAllowed"},
                    "c2pa.ai_training": {"use": "notAllowed"},
                    "c2pa.data_mining": {"use": "notAllowed"},
                }
            },
        },
        {
            "label": "org.vaaniflow.ai_disclosure",
            "data": {
                "regulation": "EU-AI-Act-Art-50",
                "ai_generated_or_modified": True,
                "disclosure_text": (
                    f"Audio dubbed from '{source_language}' to '{target_language}' using AI synthesis ({tts_provider})."
                ),
                "voice_cloning_used": bool(voice_cloning_used),
                "consent_ledger_id": consent_id,
                "soft_binding_watermark": bool(watermark_present),
            },
        },
    ]

    return {
        "c2pa_version": C2PA_SPEC_VERSION,
        "claim_generator": claim_generator,
        "instance_id": f"urn:uuid:{job_id}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "asset_hash": {"alg": "sha256", "value": output_sha256},
        "assertions": assertions,
    }


def sign_and_write_provenance_sidecar(
    output_path: Path,
    *,
    job_id: str,
    source_language: str,
    target_language: str,
    tts_provider: str,
    translation_provider: str,
    offline_mode: bool = False,
    voice_cloning_used: bool = False,
    lipsync_used: bool = False,
    consent_id: str | None = None,
    watermark_present: bool = False,
    signer: ManifestSigner | None = None,
    sig_alg: str = "ecdsa-p256",
    sidecar_path: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """
    Hash `output_path`, build a C2PA v2.2 manifest, sign it with an agile signer
    (`ecdsa-p256`, `ed25519`, or optional PQC `ml-dsa-65`/`slh-dsa-sha2-128s`),
    and atomically write `<output>.c2pa.json`.
    """
    asset_sha = compute_file_sha256(output_path)
    manifest = build_c2pa_manifest(
        job_id=job_id,
        output_sha256=asset_sha,
        source_language=source_language,
        target_language=target_language,
        tts_provider=tts_provider,
        translation_provider=translation_provider,
        offline_mode=offline_mode,
        voice_cloning_used=voice_cloning_used,
        lipsync_used=lipsync_used,
        consent_id=consent_id,
        watermark_present=watermark_present,
    )
    active_signer = signer if signer is not None else create_signer(sig_alg=sig_alg)
    sig_env = active_signer.sign(canonical_json_bytes(manifest))
    signed_doc: dict[str, Any] = {
        "manifest": manifest,
        "signature": sig_env.to_dict(),
    }
    target = sidecar_path if sidecar_path is not None else output_path.with_suffix(f"{output_path.suffix}.c2pa.json")
    write_text_atomic(target, json.dumps(signed_doc, indent=2, ensure_ascii=False))
    return target, signed_doc


def verify_provenance_sidecar(sidecar_path: Path, asset_path: Path | None = None) -> tuple[bool, dict[str, Any]]:
    """
    Verify the detached C2PA v2.2 provenance signature and (when `asset_path` is provided)
    verify that the media file's SHA-256 still matches the signed manifest.
    """
    if not sidecar_path.is_file():
        return False, {"reason": "sidecar_missing"}
    try:
        doc = json.loads(sidecar_path.read_text(encoding="utf-8"))
        manifest = doc["manifest"]
        sig_env = SignatureEnvelope.from_dict(doc["signature"])
    except Exception as exc:
        return False, {"reason": f"malformed_sidecar: {exc}"}

    sig_valid = verify_signature_envelope(canonical_json_bytes(manifest), sig_env)
    if not sig_valid:
        return False, {"reason": "invalid_signature", "sig_alg": sig_env.sig_alg}

    asset_valid: bool | None = None
    if asset_path is not None:
        if not asset_path.is_file():
            return False, {"reason": "asset_missing"}
        expected_sha = str(manifest.get("asset_hash", {}).get("value", ""))
        actual_sha = compute_file_sha256(asset_path)
        asset_valid = expected_sha == actual_sha
        if not asset_valid:
            return False, {"reason": "asset_hash_mismatch", "expected": expected_sha, "actual": actual_sha}

    return True, {
        "c2pa_version": manifest.get("c2pa_version"),
        "sig_alg": sig_env.sig_alg,
        "kid": sig_env.kid,
        "signature_valid": True,
        "asset_hash_valid": asset_valid,
    }
