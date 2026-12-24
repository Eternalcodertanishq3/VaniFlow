"""
Phase 9 enterprise compliance, consent ledger, API key rotation, erasure, and provenance routes.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import UUID4, BaseModel, Field
from sqlalchemy import select

from api.dependencies import (
    get_artifact_store,
    get_cache,
    get_current_principal,
    get_db_manager,
    get_job_repo,
    get_settings,
)
from api.middleware.auth_middleware import AuthPrincipal
from vaaniflow.cache.redis_cache import TranslationCache
from vaaniflow.compliance.consent import ConsentLedgerService
from vaaniflow.compliance.erasure import ErasureService
from vaaniflow.config import Settings
from vaaniflow.crypto.api_keys import generate_api_key
from vaaniflow.db.engine import DatabaseManager
from vaaniflow.db.models import ApiKeyRow
from vaaniflow.provenance.c2pa_signer import (
    sign_and_write_provenance_sidecar,
    verify_provenance_sidecar,
)
from vaaniflow.repository.sql_job_repository import SQLJobRepository
from vaaniflow.storage.artifact_store import ArtifactStore

router = APIRouter()


def _resolve_api_key_pepper(cfg: Settings) -> bytes:
    if cfg.api_key_pepper.strip():
        return cfg.api_key_pepper.strip().encode("utf-8")
    if cfg.api_key.strip():
        return hashlib.sha256(f"vaaniflow-apikey-pepper:{cfg.api_key.strip()}".encode("utf-8")).digest()
    return b"vaaniflow-dev-apikey-pepper"


class CreateConsentRequest(BaseModel):
    subject_ref: str = Field(..., min_length=1, max_length=256)
    purpose: Literal["dubbing", "voice_cloning", "lipsync"]
    dpdp_notice_version: str = Field(default="2023-v1", max_length=32)


class CreateApiKeyRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    tenant_id: str = Field(..., min_length=1, max_length=128)
    env: str = Field(default="prod", min_length=2, max_length=12, pattern=r"^[a-z0-9]+$")
    is_admin: bool = False
    expires_in_days: int = Field(default=90, ge=1, le=365)


@router.post("/compliance/consents", status_code=201)
async def create_consent(
    payload: CreateConsentRequest,
    principal: AuthPrincipal = Depends(get_current_principal),
    db_manager: DatabaseManager = Depends(get_db_manager),
):
    """Record a pseudonymized DPDP Act 2023 / GDPR Art. 9 consent receipt."""
    svc = ConsentLedgerService(db_manager)
    record = await svc.record_consent(
        tenant_id=principal.tenant_id,
        subject_ref=payload.subject_ref,
        purpose=payload.purpose,
        attested_by=principal.user_id,
        dpdp_notice_version=payload.dpdp_notice_version,
    )
    return asdict(record)


@router.get("/compliance/consents")
async def list_consents(
    limit: int = 100,
    principal: AuthPrincipal = Depends(get_current_principal),
    db_manager: DatabaseManager = Depends(get_db_manager),
):
    """List tenant-scoped consent receipts (never contains raw subject PII)."""
    svc = ConsentLedgerService(db_manager)
    records = await svc.list_consents(tenant_id=principal.tenant_id, limit=limit)
    return [asdict(r) for r in records]


@router.post("/compliance/consents/{consent_id}/revoke")
async def revoke_consent(
    consent_id: UUID4,
    principal: AuthPrincipal = Depends(get_current_principal),
    db_manager: DatabaseManager = Depends(get_db_manager),
):
    """Revoke an existing consent receipt (blocks subsequent cloning/lip-sync jobs referencing it)."""
    svc = ConsentLedgerService(db_manager)
    record = await svc.revoke_consent(str(consent_id), tenant_id=principal.tenant_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Consent record not found")
    return asdict(record)


@router.post("/compliance/keys", status_code=201)
async def mint_api_key(
    payload: CreateApiKeyRequest,
    principal: AuthPrincipal = Depends(get_current_principal),
    db_manager: DatabaseManager = Depends(get_db_manager),
    app_settings: Settings = Depends(get_settings),
):
    """Admin-only: mint a prefixed `vf_` API key (plaintext returned once; only HMAC digest persisted)."""
    if not principal.is_admin:
        raise HTTPException(status_code=403, detail="Admin privileges required to mint API keys")
    pepper = _resolve_api_key_pepper(app_settings)
    plaintext, kid, token_hash = generate_api_key(env=payload.env, pepper=pepper)
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(days=payload.expires_in_days)
    row = ApiKeyRow(
        key_id=kid,
        env=payload.env,
        token_hash=token_hash,
        tenant_id=payload.tenant_id.strip(),
        user_id=payload.user_id.strip(),
        is_admin=bool(payload.is_admin),
        created_at=now,
        expires_at=expires_at,
        revoked_at=None,
    )
    async with db_manager.session_factory() as session:
        session.add(row)
        await session.commit()
    return {
        "key_id": kid,
        "api_key": plaintext,
        "env": payload.env,
        "tenant_id": row.tenant_id,
        "user_id": row.user_id,
        "is_admin": row.is_admin,
        "created_at": now.isoformat(),
        "expires_at": expires_at.isoformat(),
        "warning": "Store this API key now — it will never be shown again.",
    }


@router.get("/compliance/keys")
async def list_api_keys(
    principal: AuthPrincipal = Depends(get_current_principal),
    db_manager: DatabaseManager = Depends(get_db_manager),
):
    """Admin-only: list API key metadata (never returns plaintext tokens or digests)."""
    if not principal.is_admin:
        raise HTTPException(status_code=403, detail="Admin privileges required")
    async with db_manager.session_factory() as session:
        rows = (await session.execute(select(ApiKeyRow).order_by(ApiKeyRow.created_at.desc()))).scalars().all()
    return [
        {
            "key_id": r.key_id,
            "env": r.env,
            "tenant_id": r.tenant_id,
            "user_id": r.user_id,
            "is_admin": r.is_admin,
            "created_at": r.created_at.isoformat() if r.created_at else None,
            "expires_at": r.expires_at.isoformat() if r.expires_at else None,
            "revoked_at": r.revoked_at.isoformat() if r.revoked_at else None,
        }
        for r in rows
    ]


@router.post("/compliance/keys/{key_id}/revoke")
async def revoke_api_key(
    key_id: str,
    principal: AuthPrincipal = Depends(get_current_principal),
    db_manager: DatabaseManager = Depends(get_db_manager),
):
    """Admin-only: revoke a hashed `vf_` API key immediately."""
    if not principal.is_admin:
        raise HTTPException(status_code=403, detail="Admin privileges required")
    async with db_manager.session_factory() as session:
        row = (await session.execute(select(ApiKeyRow).where(ApiKeyRow.key_id == key_id))).scalar_one_or_none()
        if row is None:
            raise HTTPException(status_code=404, detail="API key not found")
        if row.revoked_at is None:
            row.revoked_at = datetime.now(timezone.utc)
            await session.commit()
        return {"key_id": row.key_id, "revoked_at": row.revoked_at.isoformat()}


@router.delete("/jobs/{job_id}/erase")
async def erase_job_right_to_erasure(
    job_id: UUID4,
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
    artifact_store: ArtifactStore = Depends(get_artifact_store),
    db_manager: DatabaseManager = Depends(get_db_manager),
    cache: TranslationCache = Depends(get_cache),
):
    """DPDP Act 2023 / GDPR Art. 17 right-to-erasure: crypto-shred DEK, purge files/DB artifacts, clear cache."""
    job_id_str = str(job_id)
    job = await job_repo.get(job_id_str)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.tenant_id != principal.tenant_id or job.owner_id != principal.user_id:
        raise HTTPException(status_code=403, detail="Access denied")

    svc = ErasureService(db_manager, artifact_store, job_repo, cache=cache)
    receipt = await svc.erase_job(job_id_str, tenant_id=principal.tenant_id, delete_job_row=False)
    return asdict(receipt)


@router.get("/jobs/{job_id}/provenance")
async def get_job_provenance(
    job_id: UUID4,
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
    artifact_store: ArtifactStore = Depends(get_artifact_store),
    app_settings: Settings = Depends(get_settings),
):
    """Return and verify the C2PA v2.2 Content Credentials manifest for a completed job."""
    job_id_str = str(job_id)
    job = await job_repo.get(job_id_str)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.tenant_id != principal.tenant_id or job.owner_id != principal.user_id:
        raise HTTPException(status_code=403, detail="Access denied")
    if not job.output_path:
        raise HTTPException(status_code=404, detail="Job has no completed output yet")

    output_path = Path(job.output_path).resolve()
    if not artifact_store.is_contained_path(output_path) or not output_path.is_file():
        raise HTTPException(status_code=404, detail="Output file not found")

    sidecar_path = output_path.with_suffix(f"{output_path.suffix}.c2pa.json")
    if not sidecar_path.is_file() and app_settings.c2pa_signing_enabled:
        sidecar_path, _doc = sign_and_write_provenance_sidecar(
            output_path,
            job_id=job_id_str,
            source_language=job.config.source_language.value,
            target_language=job.config.target_language.value,
            tts_provider=job.config.tts_provider.value,
            translation_provider=job.config.translation_provider.value,
            offline_mode=bool(app_settings.offline_mode),
            voice_cloning_used=bool(job.config.enable_voice_cloning),
            lipsync_used=bool(app_settings.lipsync_export_enabled),
            watermark_present=bool(app_settings.audio_watermark_enabled),
            sig_alg=app_settings.c2pa_signing_alg,
        )

    valid, details = verify_provenance_sidecar(sidecar_path, asset_path=output_path)
    return {
        "job_id": job_id_str,
        "verified": valid,
        "verification": details,
        "sidecar_available": sidecar_path.is_file(),
    }
