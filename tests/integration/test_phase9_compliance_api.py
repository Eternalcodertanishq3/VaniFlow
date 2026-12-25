"""
Integration tests for Phase 9 compliance API endpoints:
- DPDP Act 2023 / GDPR Art. 9 consent ledger CRUD & revocation
- Prefixed hashed `vf_` multi-key API token minting, auth, & revocation
- DPDP/GDPR right-to-erasure (`DELETE /jobs/{id}/erase`) with DEK crypto-shredding
- C2PA v2.2 provenance manifest endpoint (`GET /jobs/{id}/provenance`)
- Alembic 0003 migration upgrade/downgrade roundtrip
"""

from __future__ import annotations

import io
import wave
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from api.main import create_app
from vaaniflow.config import Settings
from vaaniflow.db.models import JobKeyEnvelopeRow
from vaaniflow.models import DubbingJob, DubbingJobConfig, JobStatus, SupportedLanguage, TTSProvider


def _make_wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)
    return buf.getvalue()


def test_alembic_0003_upgrade_downgrade_roundtrip(tmp_path: Path):
    db_file = tmp_path / "mig_p9.db"
    alembic_cfg = Config("alembic.ini")
    alembic_cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_file.as_posix()}")
    command.upgrade(alembic_cfg, "head")
    command.downgrade(alembic_cfg, "0002_speaker_profiles")
    command.upgrade(alembic_cfg, "head")


@pytest.mark.asyncio
async def test_phase9_consent_keys_erasure_and_provenance_api(tmp_path: Path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    data_dir.mkdir()
    out_dir.mkdir()
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        ENVIRONMENT="development",
        VAANIFLOW_API_KEY="phase9-admin-key",
        API_KEY_PEPPER="phase9-pepper-secret-0123456789",
        DATA_DIR=str(data_dir),
        OUTPUT_DIR=str(out_dir),
        DATABASE_URL=f"sqlite+aiosqlite:///{(data_dir / 'p9.db').as_posix()}",
        ENTERPRISE_ZERO_RETENTION=False,
        C2PA_SIGNING_ENABLED=True,
        C2PA_SIGNING_ALG="ecdsa-p256",
    )
    app = create_app(cfg)
    with TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-API-Key": "phase9-admin-key"}) as client:
        # 1. Consent ledger: create, list, revoke
        c_resp = client.post(
            "/compliance/consents",
            json={"subject_ref": "actor-jane-doe", "purpose": "voice_cloning"},
        )
        assert c_resp.status_code == 201
        consent = c_resp.json()
        assert "actor-jane-doe" not in str(consent)  # Pseudonymized only
        consent_id = consent["consent_id"]

        listed = client.get("/compliance/consents")
        assert listed.status_code == 200
        assert any(r["consent_id"] == consent_id for r in listed.json())

        rev = client.post(f"/compliance/consents/{consent_id}/revoke")
        assert rev.status_code == 200 and rev.json()["revoked_at"] is not None

        # 2. Hashed prefixed vf_ API keys: mint, authenticate, revoke
        k_resp = client.post(
            "/compliance/keys",
            json={"user_id": "editor_1", "tenant_id": "studio_x", "env": "prod", "is_admin": False},
        )
        assert k_resp.status_code == 201
        minted = k_resp.json()
        vf_token = minted["api_key"]
        key_id = minted["key_id"]
        assert vf_token.startswith(f"vf_prod_{key_id}_")

        # Token authenticates cleanly and cannot access admin routes
        keys_list = client.get("/compliance/keys", headers={"X-API-Key": vf_token})
        assert keys_list.status_code == 403
        consents_ok = client.get("/compliance/consents", headers={"X-API-Key": vf_token})
        assert consents_ok.status_code == 200

        # Metadata listing never leaks token or hash
        admin_keys = client.get("/compliance/keys")
        assert admin_keys.status_code == 200
        assert vf_token not in admin_keys.text
        assert "token_hash" not in admin_keys.text

        # Revoke key immediately blocks access
        rk = client.post(f"/compliance/keys/{key_id}/revoke")
        assert rk.status_code == 200
        assert client.get("/compliance/consents", headers={"X-API-Key": vf_token}).status_code == 401

        # 3. Provenance sidecar signing + verification and DPDP/GDPR crypto-shredding erasure
        container = app.state.container
        job = DubbingJob(
            owner_id="local_admin",
            tenant_id="local",
            status=JobStatus.COMPLETED,
            config=DubbingJobConfig(
                source_language=SupportedLanguage.ENGLISH,
                target_language=SupportedLanguage.HINDI,
                tts_provider=TTSProvider.INDIC_PARLER,
            ),
        )
        out_path, _sha = container.artifact_store.save_artifact_bytes(
            job.job_id,
            f"dubbed_{job.job_id}.wav",
            _make_wav_bytes(),
        )
        job.output_path = str(out_path)
        await container.job_repo.save(job)
        async with container.db_manager.session_factory() as session:
            session.add(
                JobKeyEnvelopeRow(
                    job_id=job.job_id,
                    tenant_id="local",
                    kid="k1",
                    wrapped_dek="wrapped-dummy-b64",
                )
            )
            await session.commit()

        prov_resp = client.get(f"/jobs/{job.job_id}/provenance")
        assert prov_resp.status_code == 200
        prov_data = prov_resp.json()
        assert prov_data["verified"] is True
        assert prov_data["verification"]["c2pa_version"] == "2.2"

        erase_resp = client.delete(f"/jobs/{job.job_id}/erase")
        assert erase_resp.status_code == 200
        receipt = erase_resp.json()
        assert receipt["dek_shredded"] is True
        assert receipt["files_removed"] >= 1
        assert not out_path.exists()
