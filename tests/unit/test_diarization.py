"""
Unit & API tests for Phase 5 multi-speaker diarization, SpeakerRegistry cross-chunk Re-ID,
ReferenceClipExtractor, SpeakerProfile DB persistence, and voice casting REST endpoints.
"""

from __future__ import annotations

import io
import math
import struct
import wave
from pathlib import Path

import numpy as np
import pytest

from vaaniflow.diarization import (
    DiarizationTurn,
    ReferenceClipExtractor,
    SileroVAD,
    SpeakerDiarizer,
    SpeakerRegistry,
)
from vaaniflow.diarization.diarizer import assign_speakers_to_segments
from vaaniflow.diarization.speaker_registry import classify_gender_from_f0, estimate_f0_hz
from vaaniflow.models import (
    AudioSegment,
    DubbingJob,
    DubbingJobConfig,
    JobStatus,
    SpeakerProfile,
    SupportedLanguage,
    TTSProvider,
)


def _synth_voice(f0_hz: float, duration_s: float, sr: int = 16000, amp: float = 0.4) -> np.ndarray:
    """Generate harmonic voiced wave approximating distinct male/female pitch & timbre."""
    t = np.arange(int(sr * duration_s), dtype=np.float32) / float(sr)
    sig = (
        0.60 * np.sin(2.0 * math.pi * f0_hz * t)
        + 0.25 * np.sin(2.0 * math.pi * 2.0 * f0_hz * t)
        + 0.15 * np.sin(2.0 * math.pi * 3.0 * f0_hz * t)
    )
    peak = float(np.max(np.abs(sig))) or 1.0
    return (sig / peak * amp).astype(np.float32)


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> Path:
    pcm = np.clip(samples * 32767.0, -32768.0, 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _make_minimal_wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<h", 0) * 1600)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_diarizer_two_speakers_cross_chunk_stability(tmp_path: Path):
    """
    Synthetic 2-speaker alternating WAV (male 115 Hz + female 225 Hz) across 3 chunks
    achieves 100% turn accuracy and preserves SPEAKER_00 / SPEAKER_01 IDs across chunks.
    """
    sr = 16000
    sil = np.zeros(int(sr * 1.0), dtype=np.float32)
    male = _synth_voice(115.0, 1.5, sr=sr)
    female = _synth_voice(225.0, 1.5, sr=sr)

    # 3 chunks of 5 seconds each (chunk_seconds=5.0)
    # Chunk 0: M (0-1.5s), F (2.5-4.0s)
    # Chunk 1: M (5.0-6.5s), F (7.5-9.0s)
    # Chunk 2: F (10.0-11.5s), M (12.5-14.0s)
    audio = np.concatenate([male, sil, female, sil, male, sil, female, sil, female, sil, male])
    wav_path = _write_wav(tmp_path / "two_speakers.wav", audio, sr=sr)

    diarizer = SpeakerDiarizer(enabled=True, similarity_threshold=0.72, chunk_seconds=5.0)
    result = await diarizer.diarize(wav_path)

    assert len(result.speakers) == 2
    genders = {sp.detected_gender for sp in result.speakers}
    assert genders == {"Male", "Female"}

    # 6 alternating turns expected
    assert len(result.turns) == 6
    expected_gender_order = ["Male", "Female", "Male", "Female", "Female", "Male"]
    spk_gender_map = {sp.speaker_id: sp.detected_gender for sp in result.speakers}
    actual_gender_order = [spk_gender_map[t.speaker_id] for t in result.turns]
    assert actual_gender_order == expected_gender_order

    # Verify exact speaker ID stability across all 3 chunks
    first_male_id = result.turns[0].speaker_id
    first_female_id = result.turns[1].speaker_id
    assert first_male_id != first_female_id
    assert result.turns[2].speaker_id == first_male_id
    assert result.turns[3].speaker_id == first_female_id
    assert result.turns[4].speaker_id == first_female_id
    assert result.turns[5].speaker_id == first_male_id


@pytest.mark.asyncio
async def test_silero_vad_ignores_pure_silence(tmp_path: Path):
    wav_path = _write_wav(tmp_path / "silence.wav", np.zeros(32000, dtype=np.float32))
    vad = SileroVAD()
    regions = await vad.detect_speech(wav_path)
    assert regions == []


def test_f0_and_gender_classification():
    sr = 16000
    assert classify_gender_from_f0(estimate_f0_hz(_synth_voice(110.0, 0.5, sr), sr)) == "Male"
    assert classify_gender_from_f0(estimate_f0_hz(_synth_voice(230.0, 0.5, sr), sr)) == "Female"
    assert classify_gender_from_f0(None) == "Unknown"


def test_speaker_registry_reid_and_seed():
    reg = SpeakerRegistry(similarity_threshold=0.72)
    e0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    e1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    id0 = reg.match_or_register(e0, f0_hz=120.0)
    id1 = reg.match_or_register(e1, f0_hz=220.0)
    assert id0 == "SPEAKER_00"
    assert id1 == "SPEAKER_01"
    # Similar vector matches SPEAKER_00
    assert reg.match_or_register(np.array([0.95, 0.1, 0.0, 0.0], dtype=np.float32)) == "SPEAKER_00"

    exported = reg.export_profiles(speaker_voice_map={"SPEAKER_01": "kavitha"})
    assert exported[1].target_voice_id == "kavitha"

    reg2 = SpeakerRegistry(similarity_threshold=0.72)
    reg2.seed_profiles(exported)
    assert reg2.match_or_register(e1) == "SPEAKER_01"


def test_assign_speakers_to_segments_overlap_and_nearest():
    segs = [
        AudioSegment(index=0, start_ms=100, end_ms=900, duration_ms=800, original_text="Hi"),
        AudioSegment(index=1, start_ms=3000, end_ms=3500, duration_ms=500, original_text="Bye"),
    ]
    turns = [
        DiarizationTurn(start_ms=0, end_ms=1000, speaker_id="SPEAKER_00"),
        DiarizationTurn(start_ms=2000, end_ms=2900, speaker_id="SPEAKER_01"),
    ]
    assign_speakers_to_segments(segs, turns)
    assert segs[0].speaker_id == "SPEAKER_00"
    assert segs[1].speaker_id == "SPEAKER_01"


@pytest.mark.asyncio
async def test_reference_clip_extractor_atomic_and_snr(tmp_path: Path):
    sr = 16000
    quiet_seg = _synth_voice(120.0, 2.0, sr=sr, amp=0.05)
    clean_seg = _synth_voice(120.0, 6.0, sr=sr, amp=0.6)
    audio = np.concatenate([quiet_seg, clean_seg])
    wav_path = _write_wav(tmp_path / "vocals.wav", audio, sr=sr)

    segments = [
        AudioSegment(
            index=0,
            start_ms=0,
            end_ms=2000,
            duration_ms=2000,
            original_text="short quiet",
            speaker_id="SPEAKER_00",
        ),
        AudioSegment(
            index=1,
            start_ms=2000,
            end_ms=8000,
            duration_ms=6000,
            original_text="clear long utterance",
            speaker_id="SPEAKER_00",
        ),
    ]
    speakers = [SpeakerProfile(speaker_id="SPEAKER_00", detected_gender="Male")]
    out_dir = tmp_path / "refs"
    clips = await ReferenceClipExtractor(min_duration_s=5.0, max_duration_s=10.0).extract_all(
        wav_path, segments, speakers, out_dir
    )
    assert "SPEAKER_00" in clips
    clip = clips["SPEAKER_00"]
    assert clip.path.exists()
    assert 5000.0 <= clip.duration_ms <= 10000.0
    assert clip.reference_text == "clear long utterance"
    assert not list(out_dir.glob("*.tmp.*"))


def test_config_consent_and_loudness_validation():
    # Cloning providers without consent must fail Pydantic validation
    with pytest.raises(ValueError, match="clone_consent_attested"):
        DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
            tts_provider=TTSProvider.INDIC_F5,
            clone_consent_attested=False,
        )
    with pytest.raises(ValueError, match="clone_consent_attested"):
        DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
            enable_voice_cloning=True,
            clone_consent_attested=False,
        )
    # Loudness capped at 2.5
    with pytest.raises(ValueError):
        DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
            loudness=2.8,
        )
    # Invalid voice_id in speaker_voice_map
    with pytest.raises(ValueError, match="speaker_voice_map"):
        DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
            speaker_voice_map={"SPEAKER_00": "../etc/passwd"},
        )
    # Valid with consent
    ok = DubbingJobConfig(
        source_language=SupportedLanguage.ENGLISH,
        target_language=SupportedLanguage.HINDI,
        tts_provider=TTSProvider.CHATTERBOX,
        clone_consent_attested=True,
        speaker_voice_map={"SPEAKER_00": "shubh"},
    )
    assert ok.clone_consent_attested is True


@pytest.mark.asyncio
async def test_speakers_rest_api_and_bola(api_client):
    """GET/PATCH /jobs/{id}/speakers enforces ownership, validates IDs, and persists updates."""
    from api.dependencies import get_current_principal
    from api.middleware.auth_middleware import AuthPrincipal

    repo = api_client.app.state.container.job_repo
    job = DubbingJob(
        status=JobStatus.COMPLETED,
        owner_id="user_a",
        tenant_id="tenant_1",
        config=DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
        ),
    )
    await repo.save(job)
    await repo.save_speakers(
        job.job_id,
        [
            SpeakerProfile(
                speaker_id="SPEAKER_00",
                display_name="Host",
                detected_gender="Male",
                target_voice_id="shubh",
            )
        ],
    )

    prev_principal = api_client.app.dependency_overrides.get(get_current_principal)
    api_client.app.dependency_overrides[get_current_principal] = lambda: AuthPrincipal(
        user_id="user_a", tenant_id="tenant_1", auth_method="api_key"
    )
    try:
        r_list = api_client.get(f"/jobs/{job.job_id}/speakers")
        assert r_list.status_code == 200
        assert len(r_list.json()) == 1
        assert r_list.json()[0]["target_voice_id"] == "shubh"

        r_patch = api_client.patch(
            f"/jobs/{job.job_id}/speakers/SPEAKER_00",
            json={"display_name": "Anchor", "target_voice_id": "rohan", "detected_gender": "Male"},
        )
        assert r_patch.status_code == 200
        assert r_patch.json()["display_name"] == "Anchor"
        assert r_patch.json()["target_voice_id"] == "rohan"

        r_bad_id = api_client.patch(
            f"/jobs/{job.job_id}/speakers/..bad",
            json={"target_voice_id": "shubh"},
        )
        assert r_bad_id.status_code == 422

        r_missing = api_client.patch(
            f"/jobs/{job.job_id}/speakers/SPEAKER_99",
            json={"target_voice_id": "shubh"},
        )
        assert r_missing.status_code == 404

        # Cross-owner BOLA denial
        api_client.app.dependency_overrides[get_current_principal] = lambda: AuthPrincipal(
            user_id="user_b", tenant_id="tenant_1", auth_method="api_key"
        )
        assert api_client.get(f"/jobs/{job.job_id}/speakers").status_code == 403
        assert (
            api_client.patch(
                f"/jobs/{job.job_id}/speakers/SPEAKER_00",
                json={"target_voice_id": "pooja"},
            ).status_code
            == 403
        )
    finally:
        if prev_principal is not None:
            api_client.app.dependency_overrides[get_current_principal] = prev_principal
        else:
            api_client.app.dependency_overrides.pop(get_current_principal, None)


def test_post_jobs_rejects_cloning_without_consent(api_client):
    wav = _make_minimal_wav_bytes()
    resp = api_client.post(
        "/jobs/",
        files={"file": ("sample.wav", wav, "audio/wav")},
        data={
            "source_language": "en",
            "target_language": "hi",
            "tts_provider": "indicf5",
            "clone_consent_attested": "false",
        },
    )
    assert resp.status_code == 400
    assert "clone_consent_attested" in resp.json()["detail"]

    resp2 = api_client.post(
        "/jobs/",
        files={"file": ("sample.wav", wav, "audio/wav")},
        data={
            "source_language": "en",
            "target_language": "hi",
            "enable_voice_cloning": "true",
            "clone_consent_attested": "false",
        },
    )
    assert resp2.status_code == 400
