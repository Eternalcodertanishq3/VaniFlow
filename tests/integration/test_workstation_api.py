"""
Integration tests for Phase 7 workstation & operational API endpoints (P2-14 / P2-15):
- GET /config (truthful limits, 10 Indic languages + English, privacy flags)
- GET /models/status & POST /models/pull (admin-only, offline block, manifest allowlist)
- GET /jobs/ pagination & status filtering
- GET /jobs/{id}/stages
- GET/PATCH /jobs/{id}/segments/{idx} (BOLA, bounds, persistence)
- POST /jobs/{id}/segments/{idx}/resynthesize (stubbed TTS, privacy/offline guards)
- POST /jobs/{id}/subtitles/export (SRT/VTT generation from edited segments)
- GET /jobs/{id}/artifacts & /{artifact_id}/download (BOLA, containment)
- GET /jobs/{id}/events (SSE stream termination on terminal job)
- Serving built frontend/dist/index.html with zero external CDN URLs
"""

from __future__ import annotations

import struct
from pathlib import Path
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from api.dependencies import get_or_create_container
from api.main import create_app
from vaaniflow.config import Settings
from vaaniflow.models import (
    AudioSegment,
    DubbingJob,
    DubbingJobConfig,
    JobStatus,
    SupportedLanguage,
    TTSProvider,
)
from vaaniflow.providers.tts.base import TTSSynthesisResponse


def _make_wav_bytes(samples: int = 800) -> bytes:
    pcm = b"\x01\x00" * samples
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, 16000, 32000, 2, 16)
    data = struct.pack("<4sI", b"data", len(pcm)) + pcm
    return struct.pack("<4sI4s", b"RIFF", 4 + len(fmt) + len(data), b"WAVE") + fmt + data


def _make_app_settings(tmp_path: Path, **overrides) -> Settings:
    defaults = {
        "environment": "development",
        "api_key": "admin-key-phase7",
        "api_keys": "userb:tenantb:userb-key-phase7",
        "data_dir": str(tmp_path / "data"),
        "output_dir": str(tmp_path / "outputs"),
        "models_dir": str(tmp_path / "models"),
        "model_manifest_path": "models/manifest.json",
        "offline_mode": False,
        "strict_privacy_mode": True,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_config_endpoint_returns_truthful_limits_and_languages(tmp_path: Path):
    cfg = _make_app_settings(tmp_path, max_upload_size_mb=1536, offline_mode=True)
    app = create_app(app_settings=cfg)
    with TestClient(app, base_url="http://localhost") as client:
        unauth = client.get("/config")
        assert unauth.status_code == 401

        resp = client.get("/config", headers={"X-API-Key": "admin-key-phase7"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["max_upload_size_mb"] == 1536
        assert body["offline_mode"] is True
        assert body["strict_privacy_mode"] is True
        assert body["indic_language_count"] == 10
        codes = {lang["code"] for lang in body["supported_languages"]}
        assert {"auto", "en", "hi", "bn", "te", "mr", "ta", "gu", "kn", "ml", "pa", "or"}.issubset(
            codes
        )
        assert body["is_admin"] is True


def test_models_status_and_pull_guards(tmp_path: Path):
    cfg = _make_app_settings(tmp_path, offline_mode=True)
    app = create_app(app_settings=cfg)
    with TestClient(app, base_url="http://localhost") as client:
        status_resp = client.get("/models/status", headers={"X-API-Key": "admin-key-phase7"})
        assert status_resp.status_code == 200
        status = status_resp.json()
        assert status["available"] is True
        assert status["offline_mode"] is True
        assert status["total_models"] > 0
        assert "hardware" in status and status["hardware"]["tier"] in {"tier1", "tier2", "tier3"}

        # Non-admin denied
        non_admin = client.post(
            "/models/pull",
            headers={"X-API-Key": "userb-key-phase7"},
            json={"tier": "tier1"},
        )
        assert non_admin.status_code == 403

        # Offline mode blocks pull
        offline_pull = client.post(
            "/models/pull",
            headers={"X-API-Key": "admin-key-phase7"},
            json={"tier": "tier1"},
        )
        assert offline_pull.status_code == 400
        assert "OFFLINE_MODE" in offline_pull.json()["detail"]

    # Online mode rejects unknown model IDs cleanly
    cfg_online = _make_app_settings(tmp_path / "online", offline_mode=False)
    app_online = create_app(app_settings=cfg_online)
    with TestClient(app_online, base_url="http://localhost") as client:
        unknown = client.post(
            "/models/pull",
            headers={"X-API-Key": "admin-key-phase7"},
            json={"model_ids": ["not-in-manifest"]},
        )
        assert unknown.status_code == 404


async def test_segments_edit_resynth_subtitles_artifacts_and_bola(tmp_path: Path):
    cfg = _make_app_settings(tmp_path)
    app = create_app(app_settings=cfg)

    with TestClient(app, base_url="http://localhost") as client:
        container = get_or_create_container(app)
        repo = container.job_repo
        store = container.artifact_store

        out_wav = Path(cfg.output_dir) / "initial_master.wav"
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        out_wav.write_bytes(_make_wav_bytes(1024))

        job = DubbingJob(
            owner_id="local_admin",
            tenant_id="local",
            status=JobStatus.COMPLETED,
            progress_pct=100.0,
            current_stage="completed",
            output_path=str(out_wav),
            config=DubbingJobConfig(
                source_language=SupportedLanguage.ENGLISH,
                target_language=SupportedLanguage.HINDI,
                tts_provider=TTSProvider.SARVAM,
            ),
        )
        await repo.save(job)
        await repo.save_stage(job.job_id, "transcribing", "completed", 25.0)
        await repo.save_segments(
            job.job_id,
            [
                AudioSegment(
                    index=0,
                    start_ms=0.0,
                    end_ms=2500.0,
                    duration_ms=2500.0,
                    original_text="Hello world",
                    translated_text="नमस्ते दुनिया",
                    speaker_id="SPEAKER_00",
                )
            ],
        )

        # Stub TTS provider on DI container
        fake_tts = AsyncMock()
        fake_tts.synthesize.return_value = TTSSynthesisResponse(
            audio_bytes=_make_wav_bytes(1024),
            duration_ms=64.0,
            provider="sarvam",
        )
        container.pipeline.tts_providers[TTSProvider.SARVAM] = fake_tts

        admin_h = {"X-API-Key": "admin-key-phase7"}
        other_h = {"X-API-Key": "userb-key-phase7"}

        # Stages
        stages_resp = client.get(f"/jobs/{job.job_id}/stages", headers=admin_h)
        assert stages_resp.status_code == 200
        assert stages_resp.json()[0]["stage_name"] == "transcribing"

        # List segments & BOLA check
        assert client.get(f"/jobs/{job.job_id}/segments", headers=other_h).status_code == 403
        segs = client.get(f"/jobs/{job.job_id}/segments", headers=admin_h).json()
        assert len(segs) == 1 and segs[0]["original_text"] == "Hello world"

        # Invalid time range rejected
        bad_patch = client.patch(
            f"/jobs/{job.job_id}/segments/0",
            headers=admin_h,
            json={"start_ms": 3000.0, "end_ms": 1000.0},
        )
        assert bad_patch.status_code == 422

        # Valid PATCH persists edit
        patched = client.patch(
            f"/jobs/{job.job_id}/segments/0",
            headers=admin_h,
            json={"translated_text": "नमस्कार मित्रों"},
        )
        assert patched.status_code == 200
        assert patched.json()["translated_text"] == "नमस्कार मित्रों"

        # Single-segment re-synthesis stores artifact and updates segment
        resynth = client.post(
            f"/jobs/{job.job_id}/segments/0/resynthesize",
            headers=admin_h,
            json={"text": "नमस्कार मित्रों"},
        )
        assert resynth.status_code == 200
        resynth_data = resynth.json()
        assert resynth_data["size_bytes"] > 100
        assert resynth_data["segment"]["qc_status"] == "pass"
        artifact_id = resynth_data["artifact_id"]

        # Artifact list & BOLA-protected download
        arts = client.get(f"/jobs/{job.job_id}/artifacts", headers=admin_h).json()
        assert any(a["artifact_id"] == artifact_id for a in arts)
        assert (
            client.get(f"/jobs/{job.job_id}/artifacts/{artifact_id}/download", headers=other_h).status_code
            == 403
        )
        dl = client.get(f"/jobs/{job.job_id}/artifacts/{artifact_id}/download", headers=admin_h)
        assert dl.status_code == 200
        assert dl.content[:4] == b"RIFF"
        assert "attachment" in dl.headers.get("content-disposition", "").lower()

        dl_inline = client.get(
            f"/jobs/{job.job_id}/artifacts/{artifact_id}/download?inline=1",
            headers=admin_h,
        )
        assert dl_inline.status_code == 200
        assert dl_inline.content[:4] == b"RIFF"
        assert "inline" in dl_inline.headers.get("content-disposition", "").lower()

        # Subtitle export reflects edited segment text and supports inline=1 disposition
        exp = client.post(f"/jobs/{job.job_id}/subtitles/export", headers=admin_h)
        assert exp.status_code == 200
        srt_dl = client.get(f"/jobs/{job.job_id}/subtitles/srt", headers=admin_h)
        assert srt_dl.status_code == 200
        assert "नमस्कार मित्रों" in srt_dl.text
        assert "attachment" in srt_dl.headers.get("content-disposition", "").lower()

        srt_inline = client.get(f"/jobs/{job.job_id}/subtitles/srt?inline=1", headers=admin_h)
        assert srt_inline.status_code == 200
        assert "नमस्कार मित्रों" in srt_inline.text
        assert "inline" in srt_inline.headers.get("content-disposition", "").lower()

        # Master /jobs/{id}/download supports attachment default and inline=1
        master_att = client.get(f"/jobs/{job.job_id}/download", headers=admin_h)
        assert master_att.status_code == 200
        assert "attachment" in master_att.headers.get("content-disposition", "").lower()
        master_inl = client.get(f"/jobs/{job.job_id}/download?inline=1", headers=admin_h)
        assert master_inl.status_code == 200
        assert "inline" in master_inl.headers.get("content-disposition", "").lower()

        # Pagination + status filter + active_only filter on GET /jobs/
        active_job = DubbingJob(
            owner_id="local_admin",
            tenant_id="local",
            status=JobStatus.TRANSLATING,
            progress_pct=45.0,
            current_stage="translating",
            config=DubbingJobConfig(
                source_language=SupportedLanguage.ENGLISH,
                target_language=SupportedLanguage.TAMIL,
                tts_provider=TTSProvider.SARVAM,
            ),
        )
        await repo.save(active_job)
        active_list = client.get("/jobs/?active_only=true", headers=admin_h)
        assert active_list.status_code == 200
        active_ids = {j["job_id"] for j in active_list.json()}
        assert active_job.job_id in active_ids
        assert job.job_id not in active_ids

        listed = client.get("/jobs/?limit=10&offset=0&status=completed", headers=admin_h)
        assert listed.status_code == 200
        assert any(j["job_id"] == job.job_id for j in listed.json())
        assert listed.json()[0]["target_language"] == "hi"

        # Non-finite float rejected on segment timing patch
        bad_float = client.patch(
            f"/jobs/{job.job_id}/segments/0",
            headers={**admin_h, "Content-Type": "application/json"},
            content='{"start_ms": NaN}',
        )
        assert bad_float.status_code == 422

        # Invalid pull_id rejected with 422
        assert client.get("/models/pull/not-a-uuid", headers=admin_h).status_code == 422

        # Non-ID3 MP3 header (\xff\xf3) stored with .mp3 extension
        fake_tts.synthesize.return_value = TTSSynthesisResponse(
            audio_bytes=b"\xff\xf3\x84\xc4" + b"\x00" * 128,
            duration_ms=100.0,
            provider="sarvam",
        )
        mp3_resynth = client.post(
            f"/jobs/{job.job_id}/segments/0/resynthesize",
            headers=admin_h,
            json={"text": "नमस्कार मित्रों"},
        )
        assert mp3_resynth.status_code == 200
        mp3_dl = client.get(mp3_resynth.json()["download_url"], headers=admin_h)
        assert mp3_dl.status_code == 200
        assert mp3_dl.headers["content-type"].startswith("audio/mpeg")

        # SSE stream emits progress + done events for terminal job
        with client.stream("GET", f"/jobs/{job.job_id}/events", headers=admin_h) as stream:
            assert stream.status_code == 200
            assert "text/event-stream" in stream.headers["content-type"]
            body_text = "".join(stream.iter_text())
            assert "event: progress" in body_text
            assert "event: done" in body_text
            assert job.job_id in body_text

        # Path traversal containment on artifact download
        evil_path = tmp_path / "secret.txt"
        evil_path.write_text("do-not-leak", encoding="utf-8")
        evil_art_id = await repo.register_artifact(
            job_id=job.job_id,
            kind="output",
            storage_path=str(evil_path),
            size_bytes=11,
        )
        blocked = client.get(
            f"/jobs/{job.job_id}/artifacts/{evil_art_id}/download", headers=admin_h
        )
        assert blocked.status_code == 403
        assert store.is_contained_path(evil_path) is False


def test_built_frontend_bundle_is_zero_cdn_and_served(tmp_path: Path):
    import re

    dist_index = Path("frontend/dist/index.html")
    assert dist_index.exists(), "Run `npm run build` inside frontend/ before running this test"
    html = dist_index.read_text(encoding="utf-8")
    # Zero external runtime resource fetches (CDNs, external fonts/scripts/stylesheets/images)
    assert not re.search(r'<(?:script|link|img|iframe)[^>]+(?:src|href)=["\']https?://', html, re.I)
    assert not re.search(r'@import\s+(?:url\()?["\']?https?://', html, re.I)
    assert '<link rel="icon" type="image/svg+xml" href="/favicon.ico"' in html
    assert "VaaniFlow" in html

    cfg = _make_app_settings(tmp_path)
    app = create_app(app_settings=cfg)
    with TestClient(app, base_url="http://localhost") as client:
        resp = client.get("/ui")
        assert resp.status_code == 200
        assert "Content-Security-Policy" in resp.headers
        assert "font-src 'self' data:" in resp.headers["Content-Security-Policy"]
