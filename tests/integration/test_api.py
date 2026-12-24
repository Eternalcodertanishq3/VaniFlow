"""
Integration tests for the FastAPI API: durable queued job lifecycle, BOLA ownership,
UUIDv4 validation, path containment, privacy mode, cooperative cancellation, and DI overrides.
"""

import io
import struct

from fastapi.testclient import TestClient

from api.dependencies import build_app_container, get_job_repo
from api.main import app, create_app
from vaaniflow.config import Settings, settings
from vaaniflow.models import DubbingJob, DubbingJobConfig, JobStatus, SupportedLanguage


def _make_valid_wav_bytes() -> bytes:
    """Create minimal valid PCM WAV bytes with RIFF/WAVEfmt header."""
    pcm_data = b"\x00\x00" * 400
    data_size = len(pcm_data)
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, 16000, 32000, 2, 16)
    data_chunk = struct.pack("<4sI", b"data", data_size) + pcm_data
    riff_size = 4 + len(fmt_chunk) + len(data_chunk)
    return struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE") + fmt_chunk + data_chunk


def test_health_endpoint(api_client):
    """Minimal public liveness endpoints return 200 with status ok."""
    for path in ("/health", "/health/"):
        response = api_client.get(path)
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


def test_get_nonexistent_and_invalid_job_id(api_client):
    """Non-UUID job_id returns 422; nonexistent valid UUIDv4 returns 404."""
    invalid_resp = api_client.get("/jobs/nonexistent-uuid")
    assert invalid_resp.status_code == 422

    traversal_resp = api_client.get("/jobs/..%2F..%2F.env")
    assert traversal_resp.status_code in (404, 422)

    missing_uuid_resp = api_client.get("/jobs/00000000-0000-4000-8000-000000000000")
    assert missing_uuid_resp.status_code == 404


def test_create_job_enqueues_durably_without_background_tasks(api_client):
    """POST /jobs/ persists input + returns 202 QUEUED without running in-process BackgroundTasks."""
    fake_audio = io.BytesIO(_make_valid_wav_bytes())

    response = api_client.post(
        "/jobs/",
        files={"file": ("test.wav", fake_audio, "audio/wav")},
        data={
            "target_language": "hi",
            "source_language": "en",
            "tts_provider": "sarvam",
        },
    )

    assert response.status_code == 202
    data = response.json()
    assert "job_id" in data
    assert data["status"] == "queued"
    assert data["progress_pct"] == 0.0


def test_create_job_blocks_gtts_in_strict_privacy_mode(api_client):
    """POST /jobs/ with tts_provider=gtts is rejected when STRICT_PRIVACY_MODE=True."""
    fake_audio = io.BytesIO(_make_valid_wav_bytes())

    response = api_client.post(
        "/jobs/",
        files={"file": ("test.wav", fake_audio, "audio/wav")},
        data={
            "target_language": "hi",
            "source_language": "en",
            "tts_provider": "gtts",
        },
    )

    assert response.status_code == 400
    assert "STRICT_PRIVACY_MODE" in response.json()["detail"]


def test_create_job_rejects_invalid_voice_id_with_422(api_client, monkeypatch):
    """Invalid voice_id fails FastAPI Form validation (422) before consuming rate-limit slots."""
    from api.middleware.rate_limit import job_submission_limiter

    monkeypatch.setattr(settings, "rate_limit_jobs_per_minute", 1)
    job_submission_limiter.reset()
    fake_audio = io.BytesIO(_make_valid_wav_bytes())

    bad_resp = api_client.post(
        "/jobs/",
        files={"file": ("test.wav", fake_audio, "audio/wav")},
        data={
            "target_language": "hi",
            "source_language": "en",
            "tts_provider": "elevenlabs",
            "voice_id": "../etc/passwd",
        },
    )
    assert bad_resp.status_code == 422

    # Rate-limit slot was NOT consumed by the invalid voice_id request; empty string normalizes to None
    ok_resp = api_client.post(
        "/jobs/",
        files={"file": ("test.wav", io.BytesIO(_make_valid_wav_bytes()), "audio/wav")},
        data={
            "target_language": "hi",
            "source_language": "en",
            "tts_provider": "sarvam",
            "voice_id": "",
        },
    )
    assert ok_resp.status_code == 202


def test_create_get_and_cancel_queued_job(api_client):
    """Create a queued job, inspect status, cancel it immediately, and verify terminal state."""
    fake_audio = io.BytesIO(_make_valid_wav_bytes())

    create_response = api_client.post(
        "/jobs/",
        files={"file": ("test.wav", fake_audio, "audio/wav")},
        data={
            "target_language": "ta",
            "source_language": "en",
            "tts_provider": "sarvam",
        },
    )

    assert create_response.status_code == 202
    job_id = create_response.json()["job_id"]

    get_response = api_client.get(f"/jobs/{job_id}")
    assert get_response.status_code == 200
    data = get_response.json()
    assert data["job_id"] == job_id
    assert data["status"] == "queued"

    cancel_response = api_client.delete(f"/jobs/{job_id}")
    assert cancel_response.status_code == 200
    assert cancel_response.json()["status"] == "cancelled"

    # Cancelling again returns 400 (already terminal)
    assert api_client.delete(f"/jobs/{job_id}").status_code == 400


def test_download_before_completion(api_client):
    """Downloading before job completes should return 400."""
    fake_audio = io.BytesIO(_make_valid_wav_bytes())

    create_response = api_client.post(
        "/jobs/",
        files={"file": ("test.wav", fake_audio, "audio/wav")},
        data={
            "target_language": "bn",
            "source_language": "en",
            "tts_provider": "sarvam",
        },
    )

    assert create_response.status_code == 202
    job_id = create_response.json()["job_id"]

    download_response = api_client.get(f"/jobs/{job_id}/download")
    assert download_response.status_code == 400


def test_list_jobs(api_client):
    """List jobs endpoint should return a list."""
    response = api_client.get("/jobs/")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_two_principal_bola_isolation(tmp_path):
    """User B cannot read, cancel, download, or list User A's jobs."""
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    data_dir.mkdir()
    out_dir.mkdir()

    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        ENVIRONMENT="development",
        VAANIFLOW_API_KEY="",
        VAANIFLOW_API_KEYS='{"alice@acme": "alice-key-123", "bob@beta": "bob-key-456"}',
        DATA_DIR=str(data_dir),
        OUTPUT_DIR=str(out_dir),
        DATABASE_URL=f"sqlite+aiosqlite:///{(data_dir / 'bola.db').as_posix()}",
    )
    isolated_app = create_app(cfg)

    with TestClient(
        isolated_app,
        base_url="http://localhost",
        headers={"X-API-Key": "alice-key-123"},
    ) as alice_client:
        bob_client = TestClient(
            isolated_app,
            base_url="http://localhost",
            headers={"X-API-Key": "bob-key-456"},
        )

        fake_audio = io.BytesIO(_make_valid_wav_bytes())
        create_resp = alice_client.post(
            "/jobs/",
            files={"file": ("test.wav", fake_audio, "audio/wav")},
            data={
                "target_language": "hi",
                "source_language": "en",
                "tts_provider": "sarvam",
            },
        )
        assert create_resp.status_code == 202
        job_id = create_resp.json()["job_id"]

        # Bob's job list must not include Alice's job
        bob_list = bob_client.get("/jobs/")
        assert bob_list.status_code == 200
        assert all(j["job_id"] != job_id for j in bob_list.json())

        # Cross-owner access attempts must return 403
        assert bob_client.get(f"/jobs/{job_id}").status_code == 403
        assert bob_client.delete(f"/jobs/{job_id}").status_code == 403
        assert bob_client.get(f"/jobs/{job_id}/download").status_code == 403
        assert bob_client.get(f"/jobs/{job_id}/subtitles/srt").status_code == 403

        # Alice can still access her own job
        assert alice_client.get(f"/jobs/{job_id}").status_code == 200


async def test_download_path_containment_and_subtitles(tmp_path):
    """Paths escaping managed storage roots return 403; empty/missing paths return 404; valid return 200."""
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    data_dir.mkdir()
    out_dir.mkdir()
    outside_file = tmp_path / "secret.wav"
    outside_file.write_bytes(_make_valid_wav_bytes())
    inside_file = out_dir / "dubbed_ok.wav"
    inside_file.write_bytes(_make_valid_wav_bytes())

    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        ENVIRONMENT="development",
        VAANIFLOW_API_KEY="path-test-key",
        DATA_DIR=str(data_dir),
        OUTPUT_DIR=str(out_dir),
        DATABASE_URL=f"sqlite+aiosqlite:///{(data_dir / 'paths.db').as_posix()}",
    )
    isolated_app = create_app(cfg)
    container = build_app_container(cfg)
    await container.init()
    isolated_app.state.container = container
    isolated_app.state.settings = cfg

    try:
        repo = container.job_repo

        # 1. Empty output_path -> 404 (not resolved to cwd)
        job_empty = DubbingJob(
            owner_id="local_admin",
            tenant_id="local",
            status=JobStatus.COMPLETED,
            config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
            output_path="",
        )
        await repo.save(job_empty)

        # 2. Path outside output_dir/artifacts_dir -> 403
        job_outside = DubbingJob(
            owner_id="local_admin",
            tenant_id="local",
            status=JobStatus.COMPLETED,
            config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
            output_path=str(outside_file),
        )
        await repo.save(job_outside)

        # 3. Valid path inside output_dir -> 200
        job_valid = DubbingJob(
            owner_id="local_admin",
            tenant_id="local",
            status=JobStatus.COMPLETED,
            config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
            output_path=str(inside_file),
        )
        await repo.save(job_valid)

        # 4. Subtitles inside output_dir
        srt_file = out_dir / f"{job_valid.job_id}.srt"
        srt_file.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")

        client = TestClient(
            isolated_app,
            base_url="http://localhost",
            headers={"X-API-Key": "path-test-key"},
        )
        assert client.get(f"/jobs/{job_empty.job_id}/download").status_code == 404
        assert client.get(f"/jobs/{job_outside.job_id}/download").status_code == 403
        assert client.get(f"/jobs/{job_valid.job_id}/download").status_code == 200
        assert client.get(f"/jobs/{job_valid.job_id}/subtitles/srt").status_code == 200
        assert client.get(f"/jobs/{job_valid.job_id}/subtitles/vtt").status_code == 404
        assert client.get(f"/jobs/{job_valid.job_id}/subtitles/ass").status_code == 400
    finally:
        await container.close()


def test_dependency_overrides_work_on_jobs_route(api_client, mock_job_repo):
    """Routes resolve dependencies via FastAPI Depends and respect app.dependency_overrides."""
    mock_job_repo.list_by_owner.return_value = [
        DubbingJob(
            owner_id="local_admin",
            tenant_id="local",
            status=JobStatus.QUEUED,
            config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
        )
    ]
    assert get_job_repo in app.dependency_overrides
    resp = api_client.get("/jobs/")
    assert resp.status_code == 200
    assert len(resp.json()) == 1
    assert resp.json()[0]["status"] == "queued"
