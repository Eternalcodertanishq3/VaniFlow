"""
Phase 5 tests covering:
- Speaker-aware & Indic danda boundary optimization (P2-02, P2-05)
- 5-layer Odia fix, SSML-safe code-switch preparation & pre-translation pronunciation (P2-05)
- Cloud provider contract sync: Sarvam bulbul:v3/mayura:v1, ElevenLabs, Google batch chunking,
  and AssemblyAI auto/utterances-null/DELETE hygiene (P2-04, P2-06)
- Manifest license & pickle integrity for all Phase 5 entries
- End-to-end pipeline multi-speaker voice casting & code-switch stripping
"""

from __future__ import annotations

import base64
import io
import json
import struct
import wave
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from vaaniflow.config import settings
from vaaniflow.exceptions import TTSError
from vaaniflow.models import (
    AudioSegment,
    DubbingJob,
    DubbingJobConfig,
    JobStatus,
    SpeakerProfile,
    SupportedLanguage,
    TranscriptionProvider,
    TranscriptionResult,
    TranslationProvider,
    TTSProvider,
)
from vaaniflow.models_manager.schema import ModelManifest
from vaaniflow.normalization.code_switch_normalizer import (
    _ALL_INDIC_RANGES,
    CodeSwitchNormalizer,
)
from vaaniflow.pipeline import PipelineDependencies, VaaniFlowPipeline
from vaaniflow.pronunciation.corrector import IndianNamePronunciationCorrector
from vaaniflow.providers.transcription.assembly_provider import AssemblyAIProvider
from vaaniflow.providers.translation.google_provider import GoogleTranslationProvider
from vaaniflow.providers.translation.sarvam_provider import SarvamTranslationProvider
from vaaniflow.providers.tts.base import TTSSynthesisRequest, TTSSynthesisResponse
from vaaniflow.providers.tts.elevenlabs_provider import (
    ElevenLabsProvider,
    estimate_audio_duration_ms,
)
from vaaniflow.providers.tts.gtts_provider import GTTSProvider
from vaaniflow.providers.tts.sarvam_provider import SARVAM_V3_SPEAKERS, SarvamTTSProvider
from vaaniflow.segmentation.boundary_optimizer import (
    MAX_MERGED_CHARS,
    SmartSegmentBoundaryOptimizer,
)


def _make_tone_wav_bytes(duration_s: float = 0.5, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = [struct.pack("<h", 12000 if (i % 40) < 20 else -12000) for i in range(int(sr * duration_s))]
        wf.writeframes(b"".join(frames))
    return buf.getvalue()


def _mock_http_cm(status: int = 200, json_data=None, body_bytes: bytes = b"", text_body: str = ""):
    resp = MagicMock()
    resp.status = status
    resp.json = AsyncMock(return_value=json_data or {})
    resp.read = AsyncMock(return_value=body_bytes)
    resp.text = AsyncMock(return_value=text_body)
    resp.raise_for_status = MagicMock()
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=resp)
    cm.__aexit__ = AsyncMock(return_value=None)
    return cm


@pytest.mark.asyncio
async def test_boundary_optimizer_never_merges_across_speakers():
    opt = SmartSegmentBoundaryOptimizer(enabled=True)
    tx = TranscriptionResult(
        segments=[
            AudioSegment(
                index=0, start_ms=0, end_ms=1000, duration_ms=1000,
                original_text="Hello I think", speaker_id="SPEAKER_00",
            ),
            AudioSegment(
                index=1, start_ms=1200, end_ms=2200, duration_ms=1000,
                original_text="yes indeed", speaker_id="SPEAKER_01",
            ),
            AudioSegment(
                index=2, start_ms=2300, end_ms=3000, duration_ms=700,
                original_text="let us go", speaker_id="SPEAKER_01",
            ),
        ],
        source_language="en",
        total_duration_ms=3000,
        provider_used=TranscriptionProvider.WHISPER,
    )
    res = await opt.optimize(tx)
    assert len(res.segments) == 2
    assert res.segments[0].speaker_id == "SPEAKER_00"
    assert res.segments[1].speaker_id == "SPEAKER_01"
    assert res.segments[1].original_text == "yes indeed let us go"


@pytest.mark.asyncio
async def test_boundary_optimizer_hindi_danda_no_spacy_or_subprocess():
    opt = SmartSegmentBoundaryOptimizer(enabled=True, language="en")
    tx = TranscriptionResult(
        segments=[
            AudioSegment(index=0, start_ms=0, end_ms=1000, duration_ms=1000, original_text="यह पहला वाक्य है।"),
            AudioSegment(index=1, start_ms=1100, end_ms=2200, duration_ms=1100, original_text="यह दूसरा वाक्य है।"),
        ],
        source_language="hi",
        total_duration_ms=2200,
        provider_used=TranscriptionProvider.WHISPER,
    )
    with patch("spacy.load") as mock_spacy, patch("subprocess.run") as mock_sub:
        res = await opt.optimize(tx)
    mock_spacy.assert_not_called()
    mock_sub.assert_not_called()
    assert len(res.segments) == 2


@pytest.mark.asyncio
async def test_boundary_optimizer_caps_merged_chars():
    opt = SmartSegmentBoundaryOptimizer(enabled=True)
    long_chunk = "a" * 500
    tx = TranscriptionResult(
        segments=[
            AudioSegment(index=0, start_ms=0, end_ms=1000, duration_ms=1000, original_text=long_chunk),
            AudioSegment(index=1, start_ms=1100, end_ms=2200, duration_ms=1100, original_text=long_chunk),
        ],
        source_language="hi",
        total_duration_ms=2200,
        provider_used=TranscriptionProvider.WHISPER,
    )
    res = await opt.optimize(tx)
    assert len(res.segments) == 2
    assert all(len(s.original_text) <= MAX_MERGED_CHARS for s in res.segments)


def test_code_switch_odia_range_and_tts_tag_safety():
    assert r"\u0B00-\u0B7F" in _ALL_INDIC_RANGES
    norm = CodeSwitchNormalizer(enabled=True)
    odia_marked, norms = norm.normalize("ମୋର password reset କର", target_language="or")
    assert "[EN:password]" in odia_marked
    assert "[EN:reset]" in odia_marked
    assert len(norms) >= 2

    # Never leak [EN:...] verbatim into non-SSML or native Indic TTS providers
    for prov in ("sarvam", "indic_parler", "indicf5", "chatterbox", "kokoro", "piper"):
        cleaned, _ = norm.prepare_for_tts("ମୋର [EN:password] reset କର", prov, target_language="or")
        assert "[EN:" not in cleaned
        assert "password" in cleaned

    # SSML mode emits <lang xml:lang="en-IN">
    ssml, _ = norm.prepare_for_tts(
        "ମୋର password reset କର", "custom_ssml", target_language="or", supports_ssml_lang=True
    )
    assert '<lang xml:lang="en-IN">password</lang>' in ssml


def test_pronunciation_corrector_provider_awareness():
    corr = IndianNamePronunciationCorrector(enabled=True)
    # Bypass Latin respelling for native Indic TTS targeting Hindi
    out_hi, changes_hi = corr.correct_for_provider("I love Mumbai", "sarvam", "hi")
    assert out_hi == "I love Mumbai"
    assert changes_hi == []

    # Apply Latin respelling for English target or non-Indic engine
    out_en, changes_en = corr.correct_for_provider("I love Mumbai", "sarvam", "en")
    assert "Moom-bye" in out_en
    assert changes_en

    out_el, changes_el = corr.correct_for_provider("मैं मुंबई से हूँ", "elevenlabs", "hi")
    assert "Moom-bye" in out_el
    assert changes_el


@pytest.mark.asyncio
async def test_sarvam_tts_bulbul_v3_and_v2_contracts(monkeypatch):
    monkeypatch.setattr(settings, "sarvam_tts_model", "bulbul:v3")
    monkeypatch.setattr(settings, "sarvam_odia_fallback_enabled", True)
    provider = SarvamTTSProvider()
    b64 = base64.b64encode(b"\x00" * 44100).decode()

    mock_session = MagicMock()
    mock_session.post.return_value = _mock_http_cm(200, {"audios": [b64]})
    provider._get_session = AsyncMock(return_value=mock_session)

    await provider.synthesize(
        TTSSynthesisRequest(text="ନମସ୍କାର", language="or", speaking_rate=1.1, loudness=2.4)
    )
    _, kwargs = mock_session.post.call_args
    payload = kwargs["json"]
    assert payload["text"] == "ନମସ୍କାର"
    assert payload["language_code"] == "od-IN"
    assert payload["output_audio_codec"] == "wav"
    assert "temperature" in payload
    assert "pitch" not in payload
    assert "loudness" not in payload
    assert "inputs" not in payload

    # Odia 400 fallback retries with or-IN
    mock_session.post.side_effect = [
        _mock_http_cm(400, text_body="invalid od-IN"),
        _mock_http_cm(200, {"audios": [b64]}),
    ]
    await provider.synthesize(TTSSynthesisRequest(text="ନମସ୍କାର", language="or"))
    assert mock_session.post.call_count == 3
    _, fb_kwargs = mock_session.post.call_args
    assert fb_kwargs["json"]["language_code"] == "or-IN"

    # Legacy bulbul:v2 keeps pitch & loudness (clamped <= 2.5)
    mock_session.post.side_effect = None
    mock_session.post.return_value = _mock_http_cm(200, {"audios": [b64]})
    monkeypatch.setattr(settings, "sarvam_tts_model", "bulbul:v2")
    await provider.synthesize(TTSSynthesisRequest(text="नमस्ते", language="hi", loudness=2.9))
    _, v2_kwargs = mock_session.post.call_args
    assert v2_kwargs["json"]["inputs"] == ["नमस्ते"]
    assert v2_kwargs["json"]["target_language_code"] == "hi-IN"
    assert v2_kwargs["json"]["loudness"] == 2.5
    assert len(SARVAM_V3_SPEAKERS) == 37


@pytest.mark.asyncio
async def test_sarvam_translation_chunking_odia_and_bounded_concurrency(monkeypatch):
    monkeypatch.setattr(settings, "sarvam_max_translation_concurrency", 2)
    provider = SarvamTranslationProvider()
    active = 0
    max_active = 0

    class _FakeRespCM:
        def __init__(self, text_out: str):
            self._resp = MagicMock()
            self._resp.status = 200
            self._resp.json = AsyncMock(return_value={"translated_text": text_out})
            self._resp.raise_for_status = MagicMock()

        async def __aenter__(self):
            nonlocal active, max_active
            import asyncio

            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.02)
            return self._resp

        async def __aexit__(self, *args):
            nonlocal active
            active -= 1

    mock_session = MagicMock()
    mock_session.post.side_effect = lambda url, json: _FakeRespCM(f"TR:{json['input']}")
    provider._get_session = AsyncMock(return_value=mock_session)

    # Bounded concurrency on 8 texts
    outs = await provider.translate_batch([f"seg {i}" for i in range(8)], "en", "or")
    assert len(outs) == 8
    assert max_active <= 2
    assert mock_session.post.call_args.kwargs["json"]["target_language_code"] == "od-IN"

    # Chunking > 900 chars + glossary preservation
    mock_session.post.reset_mock()
    long_text = ". ".join([f"Sentence number {i} for VaaniFlow" for i in range(60)]) + "."
    assert len(long_text) > 1000
    translated = await provider.translate(
        long_text, "en", "hi", glossary={"VaaniFlow": "वाणीफ़्लो"}
    )
    assert mock_session.post.call_count >= 2
    assert all(len(c.kwargs["json"]["input"]) <= 900 for c in mock_session.post.call_args_list)
    assert "वाणीफ़्लो" in translated


@pytest.mark.asyncio
async def test_google_translate_batch_chunks_at_128():
    provider = GoogleTranslationProvider()
    provider.api_key = "test-key"
    mock_session = MagicMock()
    mock_session.post.side_effect = lambda url, json, headers: _mock_http_cm(
        200,
        {"data": {"translations": [{"translatedText": f"T:{t}"} for t in json["q"]]}},
    )
    provider._get_session = AsyncMock(return_value=mock_session)

    texts = [f"hello {i}" for i in range(150)]
    results = await provider.translate_batch(texts, "en", "hi")
    assert len(results) == 150
    assert mock_session.post.call_count == 2
    assert len(mock_session.post.call_args_list[0].kwargs["json"]["q"]) == 128
    assert len(mock_session.post.call_args_list[1].kwargs["json"]["q"]) == 22


@pytest.mark.asyncio
async def test_elevenlabs_contract_and_mp3_duration():
    provider = ElevenLabsProvider()
    assert provider.supports_language("en") is True
    assert provider.supports_language("hi") is True
    assert provider.supports_language("ta") is True
    for unsupported in ("bn", "te", "mr", "gu", "kn", "ml", "pa", "or"):
        assert provider.supports_language(unsupported) is False

    # Unsupported language raises TTSError before HTTP call
    provider._get_session = AsyncMock()
    with pytest.raises(TTSError, match="does not support"):
        await provider.synthesize(TTSSynthesisRequest(text="নমস্কার", language="bn"))
    provider._get_session.assert_not_called()

    # Valid language sends clamped speed (NOT speaking_rate) and stability
    mp3_frame = b"\xff\xfb\x90\x00" + b"\x00" * (417 - 4)  # MPEG-1 L3 128kbps 44.1kHz (~26.12 ms)
    fake_mp3 = mp3_frame * 10
    mock_session = MagicMock()
    mock_session.post.return_value = _mock_http_cm(200, body_bytes=fake_mp3)
    provider._get_session = AsyncMock(return_value=mock_session)

    res = await provider.synthesize(
        TTSSynthesisRequest(text="Hello", language="hi", speaking_rate=1.8, stability=0.35)
    )
    _, kwargs = mock_session.post.call_args
    vs = kwargs["json"]["voice_settings"]
    assert "speaking_rate" not in vs
    assert vs["speed"] == 1.2  # clamped to [0.7, 1.2]
    assert vs["stability"] == 0.35
    assert res.duration_ms == pytest.approx(261.22, abs=1.0)
    assert estimate_audio_duration_ms(_make_tone_wav_bytes(0.5)) == pytest.approx(500.0, abs=1.0)


def test_gtts_excludes_odia():
    assert GTTSProvider().supports_language("or") is False
    assert GTTSProvider().supports_language("hi") is True


@pytest.mark.asyncio
async def test_assemblyai_odia_auto_null_utterances_and_delete(tmp_path: Path):
    provider = AssemblyAIProvider()
    assert provider.supports_language("or") is True

    # Null utterances does not raise TypeError
    parsed_null = provider._parse_result(
        {"utterances": None, "words": None, "text": "hello world", "audio_duration": 2.0, "language_code": "en"}
    )
    assert len(parsed_null.segments) == 1
    assert parsed_null.segments[0].original_text == "hello world"

    # Speaker & word timestamps preserved
    parsed_spk = provider._parse_result(
        {
            "utterances": [
                {
                    "speaker": "A",
                    "start": 0,
                    "end": 1000,
                    "text": "Hi there",
                    "words": [
                        {"text": "Hi", "start": 0, "end": 400, "confidence": 0.99},
                        {"text": "there", "start": 500, "end": 1000, "confidence": 0.95},
                    ],
                }
            ],
            "audio_duration": 1.0,
            "language_code": "or",
        }
    )
    assert parsed_spk.segments[0].speaker_id == "SPEAKER_00"
    assert parsed_spk.segments[0].word_timestamps is not None
    assert len(parsed_spk.segments[0].word_timestamps) == 2

    # Full transcribe flow sends language_detection=True for auto, speaker_labels=True, and calls DELETE
    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(_make_tone_wav_bytes(0.2))
    mock_session = MagicMock()
    mock_session.post.side_effect = [
        _mock_http_cm(200, {"upload_url": "https://cdn.assemblyai.com/u/secret"}),
        _mock_http_cm(200, {"id": "tx-123"}),
    ]
    mock_session.get.return_value = _mock_http_cm(
        200,
        {"status": "completed", "utterances": None, "text": "ok", "audio_duration": 0.2, "language_code": "en"},
    )
    mock_session.delete.return_value = _mock_http_cm(200, {})
    provider._get_session = AsyncMock(return_value=mock_session)

    res = await provider.transcribe(audio_file, "auto")
    assert res.segments[0].original_text == "ok"
    create_payload = mock_session.post.call_args_list[1].kwargs["json"]
    assert create_payload.get("language_detection") is True
    assert "language_code" not in create_payload
    assert create_payload.get("speaker_labels") is True
    mock_session.delete.assert_called_once()
    assert mock_session.delete.call_args.args[0].endswith("/tx-123")


def test_manifest_phase5_commercial_safe_and_pickle_free():
    manifest_data = json.loads(Path("models/manifest.json").read_text(encoding="utf-8"))
    manifest = ModelManifest.model_validate(manifest_data)
    ids = {m.id for m in manifest.models}
    for required_id in (
        "silero-vad",
        "wespeaker-voxceleb-resnet34-lm",
        "indicf5",
        "chatterbox",
        "wav2vec2-base-960h",
        "multilingual-e5-small",
        "bge-m3",
    ):
        assert required_id in ids
        entry = manifest.get_model(required_id)
        assert entry.commercial_safe is True


@pytest.mark.asyncio
async def test_pipeline_multi_speaker_voice_casting_and_tag_stripping(tmp_path: Path):
    """End-to-end pipeline wires per-speaker voice_id and strips [EN:...] before TTS."""
    wav_bytes = _make_tone_wav_bytes(0.5)
    input_wav = tmp_path / "in.wav"
    input_wav.write_bytes(wav_bytes)
    out_wav = tmp_path / "out.wav"
    out_wav.write_bytes(wav_bytes)

    captured_requests: list[TTSSynthesisRequest] = []

    class _FakeTTS:
        provider_name = "sarvam"

        async def synthesize_with_logging(self, request: TTSSynthesisRequest) -> TTSSynthesisResponse:
            captured_requests.append(request)
            return TTSSynthesisResponse(audio_bytes=wav_bytes, duration_ms=500.0, provider="sarvam")

        def supports_language(self, language_code: str) -> bool:
            return True

        async def health_check(self) -> bool:
            return True

    fake_mt = MagicMock()
    fake_mt.provider_name = "sarvam"
    fake_mt.translate_batch = AsyncMock(
        return_value=["ମୋର [EN:password] reset କର", "ନମସ୍କାର [EN:friend]"]
    )
    fake_mt.translate = AsyncMock(return_value="ok")

    fake_asr = MagicMock()
    fake_asr.provider_name = "indic_conformer"
    fake_asr.transcribe = AsyncMock(
        return_value=TranscriptionResult(
            segments=[
                AudioSegment(
                    index=0, start_ms=0, end_ms=500, duration_ms=500,
                    original_text="reset my password", speaker_id="SPEAKER_00",
                ),
                AudioSegment(
                    index=1, start_ms=1000, end_ms=1500, duration_ms=500,
                    original_text="hello friend", speaker_id="SPEAKER_01",
                ),
            ],
            source_language="en",
            total_duration_ms=1500,
            provider_used=TranscriptionProvider.INDIC_CONFORMER,
            speakers=[
                SpeakerProfile(speaker_id="SPEAKER_00", detected_gender="Male"),
                SpeakerProfile(speaker_id="SPEAKER_01", detected_gender="Female"),
            ],
        )
    )

    fake_extractor = MagicMock()
    fake_extractor.extract = AsyncMock(return_value=input_wav)
    fake_stitcher = MagicMock()
    fake_stitcher.stitch = AsyncMock(return_value=out_wav)
    fake_cache = MagicMock()
    fake_cache.build_key = MagicMock(side_effect=lambda *a, **kw: f"k:{a[2]}")
    fake_cache.get = AsyncMock(return_value=None)
    fake_cache.set = AsyncMock(return_value=True)
    fake_diarizer = MagicMock()
    fake_diarizer.diarize = AsyncMock(return_value=MagicMock(turns=[], speakers=[], backend_used="mock"))
    fake_qc = MagicMock()
    fake_qc.config = MagicMock(auto_retry_on_fail=False)
    fake_qc.validate_pipeline_output = AsyncMock(
        return_value=MagicMock(segments=[], retry_segments=[], overall_status="pass", pass_count=2, warn_count=0, fail_count=0)
    )

    from vaaniflow.emotion.detector import EmotionLabel, EmotionResult

    fake_ambient = MagicMock()
    fake_ambient._demucs_available = False
    fake_ambient.separate = AsyncMock(
        return_value=MagicMock(ambient_bytes=b"", has_significant_ambient=False, ambient_level_db=-96.0)
    )
    fake_emotion = MagicMock()
    fake_emotion.enabled = True
    fake_emotion.detect = AsyncMock(
        return_value=EmotionResult(
            label=EmotionLabel.NEUTRAL,
            confidence=1.0,
            pitch_mean_hz=150.0,
            energy_rms=0.1,
            tempo_bpm=120.0,
            speaking_rate=1.0,
            pitch_shift=0.0,
            tts_stability=0.5,
        )
    )
    fake_bt = MagicMock()
    fake_bt.enabled = False
    fake_bt.score = AsyncMock(
        return_value=MagicMock(bleu_score=1.0, should_retry=False, passed=True)
    )
    fake_bt.score_direct = AsyncMock(
        return_value=MagicMock(bleu_score=1.0, should_retry=False, passed=True)
    )
    fake_aligner = MagicMock()
    fake_aligner.align = AsyncMock(side_effect=lambda path, tx: tx)
    fake_subs = MagicMock()
    fake_subs.generate_srt = MagicMock(return_value=tmp_path / "out.srt")
    fake_subs.generate_vtt = MagicMock(return_value=tmp_path / "out.vtt")
    fake_lipsync = MagicMock()
    fake_lipsync.export = AsyncMock(return_value=None)

    deps = PipelineDependencies(
        extractor=fake_extractor,
        stitcher=fake_stitcher,
        cache=fake_cache,
        tts_providers={TTSProvider.SARVAM: _FakeTTS(), TTSProvider.GTTS: _FakeTTS()},  # type: ignore[dict-item]
        translation_providers={
            TranslationProvider.SARVAM: fake_mt,
            TranslationProvider.GOOGLE: fake_mt,
        },
        transcription_providers={
            TranscriptionProvider.INDIC_CONFORMER: fake_asr,
            TranscriptionProvider.WHISPER: fake_asr,
        },
        diarizer=fake_diarizer,
        ambient_preserver=fake_ambient,
        emotion_preserver=fake_emotion,
        back_translation_scorer=fake_bt,
        aligner=fake_aligner,
        subtitle_generator=fake_subs,
        lipsync_exporter=fake_lipsync,
        qc_controller=fake_qc,
    )
    pipeline = VaaniFlowPipeline(deps=deps)
    job = DubbingJob(
        config=DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.ODIA,
            tts_provider=TTSProvider.SARVAM,
            translation_provider=TranslationProvider.SARVAM,
            transcription_provider=TranscriptionProvider.INDIC_CONFORMER,
            speaker_voice_map={"SPEAKER_00": "shubh", "SPEAKER_01": "kavitha"},
            enable_diarization=False,
        )
    )
    res_path = await pipeline.run(job, input_wav)
    assert res_path == out_wav
    assert job.status == JobStatus.COMPLETED
    assert len(captured_requests) == 2
    voice_by_spk = {r.speaker_id: r.voice_id for r in captured_requests}
    assert voice_by_spk == {"SPEAKER_00": "shubh", "SPEAKER_01": "kavitha"}
    for req in captured_requests:
        assert "[EN:" not in req.text


def test_glossary_edge_cases_and_split_limit():
    from vaaniflow.providers.translation.glossary import (
        lock_glossary_terms,
        restore_glossary_terms,
        split_text_for_limit,
    )

    # 1. Backslash in target term must not trigger re.error in fuzzy replacement
    out = restore_glossary_terms(
        "path is VFGLOSS_0 here", {"__VFGLOSS_0__": r"C:\new\1\model"}
    )
    assert out == r"path is C:\new\1\model here"

    # 2. Space-mutated placeholder ("VFGLOSS 0") matches and restores
    out2 = restore_glossary_terms("hello VFGLOSS 0 world", {"__VFGLOSS_0__": "VaaniFlow"})
    assert out2 == "hello VaaniFlow world"

    # 3. Dropped placeholder does not duplicate target term if already present
    out3 = restore_glossary_terms("Welcome to VaaniFlow", {"__VFGLOSS_0__": "VaaniFlow"})
    assert out3 == "Welcome to VaaniFlow"

    # 4. Indic script word boundaries with combining vowel signs (matras)
    locked, repl = lock_glossary_terms("मेरा नाम भारत है और भारतीय नहीं", {"भारत": "India"})
    assert "__VFGLOSS_0__" in locked
    assert "भारतीय" in locked  # must NOT match prefix inside longer Indic word
    assert "India" in restore_glossary_terms(locked, repl)

    # 5. split_text_for_limit strips whitespace padding so len <= max_chars
    padded = "   " + ("a" * 10) + "   "
    chunks = split_text_for_limit(padded, max_chars=10)
    assert chunks == ["a" * 10]
    assert all(len(c) <= 10 for c in chunks)


@pytest.mark.asyncio
async def test_assemblyai_timeout_propagates_without_wrapping(tmp_path: Path):
    from vaaniflow.exceptions import ProviderTimeoutError
    from vaaniflow.providers.transcription.assembly_provider import AssemblyAIProvider

    wav = tmp_path / "sample.wav"
    wav.write_bytes(b"RIFF" + b"\x00" * 40)

    provider = AssemblyAIProvider()
    provider.api_key = "test-key"
    provider._upload_file = AsyncMock(return_value="https://cdn.example/upload")  # type: ignore[method-assign]
    provider._poll_transcription = AsyncMock(  # type: ignore[method-assign]
        side_effect=ProviderTimeoutError("assemblyai", "polling timed out")
    )
    provider._delete_transcript = AsyncMock()  # type: ignore[method-assign]

    fake_resp = MagicMock()
    fake_resp.status = 200
    fake_resp.json = AsyncMock(return_value={"id": "tx-123"})
    fake_cm = MagicMock()
    fake_cm.__aenter__ = AsyncMock(return_value=fake_resp)
    fake_cm.__aexit__ = AsyncMock(return_value=None)
    fake_session = MagicMock()
    fake_session.post = MagicMock(return_value=fake_cm)
    provider._get_session = AsyncMock(return_value=fake_session)  # type: ignore[method-assign]

    with pytest.raises(ProviderTimeoutError):
        await provider.transcribe(wav, "en")
    provider._delete_transcript.assert_awaited_once_with(fake_session, "tx-123")


def test_speaker_registry_seed_preserves_detected_gender():
    from vaaniflow.diarization.speaker_registry import SpeakerRegistry
    from vaaniflow.models import SpeakerProfile

    reg = SpeakerRegistry()
    reg.seed_profiles(
        [
            SpeakerProfile(
                speaker_id="SPEAKER_00",
                display_name="Host",
                detected_gender="Female",
                embedding_centroid=[1.0, 0.0, 0.0],
            )
        ]
    )
    exported = reg.export_profiles()
    assert len(exported) == 1
    assert exported[0].detected_gender == "Female"
    assert exported[0].display_name == "Host"


@pytest.mark.asyncio
async def test_ref_extractor_trims_text_and_ranks_clean_audio(tmp_path: Path):
    import wave

    import numpy as np

    from vaaniflow.diarization.ref_extractor import ReferenceClipExtractor
    from vaaniflow.models import AudioSegment, SpeakerProfile

    sr = 16000
    t_long = np.arange(sr * 12, dtype=np.float32) / float(sr)
    long_clip = (0.5 * np.sin(2.0 * np.pi * 200.0 * t_long)).astype(np.float32)
    wav_path = tmp_path / "long.wav"
    pcm = np.clip(long_clip * 32767.0, -32768.0, 32767.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    seg = AudioSegment(
        index=0,
        start_ms=0.0,
        end_ms=12000.0,
        duration_ms=12000.0,
        original_text="one two three four five six seven eight nine ten eleven twelve",
        speaker_id="SPEAKER_00",
    )
    extractor = ReferenceClipExtractor(min_duration_s=5.0, max_duration_s=10.0)
    clips = await extractor.extract_all(
        wav_path, [seg], [SpeakerProfile(speaker_id="SPEAKER_00")], tmp_path / "refs"
    )
    clip = clips["SPEAKER_00"]
    assert clip.duration_ms == pytest.approx(10000.0, abs=10.0)
    assert len(clip.reference_text.split()) == 10

    # Among two 6s segments, higher-SNR clip beats noisy steady clip
    rng = np.random.default_rng(0)
    noisy = (rng.normal(0.0, 0.25, int(sr * 6.0))).astype(np.float32)
    clean_sil = np.zeros(int(sr * 1.0), dtype=np.float32)
    clean_tone = (0.6 * np.sin(2.0 * np.pi * 220.0 * (np.arange(int(sr * 5.0)) / sr))).astype(
        np.float32
    )
    combo = np.concatenate([noisy, clean_sil, clean_tone])
    wav2 = tmp_path / "rank.wav"
    pcm2 = np.clip(combo * 32767.0, -32768.0, 32767.0).astype("<i2")
    with wave.open(str(wav2), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm2.tobytes())

    segs2 = [
        AudioSegment(
            index=0,
            start_ms=0.0,
            end_ms=6000.0,
            duration_ms=6000.0,
            original_text="noisy clip",
            speaker_id="SPEAKER_00",
        ),
        AudioSegment(
            index=1,
            start_ms=6000.0,
            end_ms=12000.0,
            duration_ms=6000.0,
            original_text="clean clip",
            speaker_id="SPEAKER_00",
        ),
    ]
    clips2 = await extractor.extract_all(
        wav2, segs2, [SpeakerProfile(speaker_id="SPEAKER_00")], tmp_path / "refs2"
    )
    assert clips2["SPEAKER_00"].reference_text == "clean clip"


def test_diarizer_and_aligner_resample_to_16khz():
    import numpy as np

    from vaaniflow.diarization.diarizer import SpeakerDiarizer
    from vaaniflow.models import AudioSegment
    from vaaniflow.providers.transcription.aligner import ForcedAligner

    # 48 kHz 1-second signal
    samples_48k = np.sin(np.linspace(0, 200, 48000, dtype=np.float32))

    # Diarizer ONNX session must receive fbank computed at 16 kHz (~97 frames, not ~297)
    captured_shapes: list[tuple[int, ...]] = []

    class _FakeSession:
        def get_inputs(self):
            return [MagicMock(name="feats", shape=["batch", "frames", 80])]

        def run(self, _, feeds):
            arr = next(iter(feeds.values()))
            captured_shapes.append(arr.shape)
            return [np.ones((1, 4), dtype=np.float32)]

    diarizer = SpeakerDiarizer()
    diarizer._embed_waveform(samples_48k, 48000, _FakeSession())
    assert captured_shapes
    assert captured_shapes[0][1] < 120

    # Aligner CTC path must pass sampling_rate=16000 and resampled audio
    captured_sr: list[int] = []
    captured_len: list[int] = []

    class _FakeProcessor:
        tokenizer = MagicMock(pad_token_id=0)

        def __call__(self, wav, sampling_rate, return_tensors):
            captured_sr.append(sampling_rate)
            captured_len.append(len(wav))
            return {"input_values": wav}

    class _FakeModel:
        def __call__(self, **kwargs):
            import torch

            logits = torch.zeros((1, 10, 4), dtype=torch.float32)
            logits[0, 2:8, 1] = 5.0
            return MagicMock(logits=logits)

    seg = AudioSegment(
        index=0, start_ms=0.0, end_ms=1000.0, duration_ms=1000.0, original_text="hello world"
    )
    ForcedAligner._align_ctc(samples_48k, 48000, seg, _FakeModel(), _FakeProcessor())
    assert captured_sr == [16000]
    assert captured_len == [16000]


@pytest.mark.asyncio
async def test_speaker_patch_rejects_foreign_artifact_and_persists_ref_clip(
    api_client, tmp_path: Path
):
    import wave

    import numpy as np

    from api.dependencies import get_current_principal, get_job_repo
    from api.middleware.auth_middleware import AuthPrincipal
    from vaaniflow.db.engine import DatabaseManager
    from vaaniflow.models import (
        AudioSegment,
        DubbingJob,
        DubbingJobConfig,
        JobStatus,
        SpeakerProfile,
        SupportedLanguage,
        TranscriptionProvider,
        TranscriptionResult,
        TranslationProvider,
        TTSProvider,
        WordTimestamp,
    )
    from vaaniflow.pipeline import PipelineDependencies, VaaniFlowPipeline
    from vaaniflow.repository.sql_job_repository import SQLJobRepository
    from vaaniflow.storage.artifact_store import ArtifactStore

    db = DatabaseManager(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    await db.ensure_initialized()
    repo = SQLJobRepository(db)
    store = ArtifactStore(tmp_path / "data")

    job_a = DubbingJob(
        status=JobStatus.QUEUED,
        owner_id="user_a",
        tenant_id="t1",
        config=DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
            speaker_voice_map={"SPEAKER_00": "aditya"},
        ),
    )
    job_b = DubbingJob(
        status=JobStatus.COMPLETED,
        owner_id="user_b",
        tenant_id="t1",
        config=DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
        ),
    )
    await repo.save(job_a)
    await repo.save(job_b)
    await repo.save_speakers(
        job_a.job_id,
        [SpeakerProfile(speaker_id="SPEAKER_00", target_voice_id="aditya")],
    )
    foreign_art_id = await repo.register_artifact(
        job_b.job_id, "speaker_reference", str(tmp_path / "foreign.wav")
    )

    prev_repo = api_client.app.dependency_overrides.get(get_job_repo)
    prev_principal = api_client.app.dependency_overrides.get(get_current_principal)
    api_client.app.dependency_overrides[get_job_repo] = lambda: repo
    api_client.app.dependency_overrides[get_current_principal] = lambda: AuthPrincipal(
        user_id="user_a", tenant_id="t1", auth_method="test"
    )
    try:
        resp_missing = api_client.patch(
            f"/jobs/{job_a.job_id}/speakers/SPEAKER_00",
            json={"clone_reference_artifact_id": "nonexistent-artifact-id"},
        )
        assert resp_missing.status_code == 404

        resp_foreign = api_client.patch(
            f"/jobs/{job_a.job_id}/speakers/SPEAKER_00",
            json={"clone_reference_artifact_id": foreign_art_id},
        )
        assert resp_foreign.status_code == 404
    finally:
        if prev_repo is None:
            api_client.app.dependency_overrides.pop(get_job_repo, None)
        else:
            api_client.app.dependency_overrides[get_job_repo] = prev_repo
        if prev_principal is None:
            api_client.app.dependency_overrides.pop(get_current_principal, None)
        else:
            api_client.app.dependency_overrides[get_current_principal] = prev_principal

    # Pipeline cloning job persists speaker_reference outside ephemeral job_temp_dir
    # AND honors DB PATCH override over config.speaker_voice_map
    # AND passes reference_clip into QC retry
    await repo.update_speaker(job_a.job_id, "SPEAKER_00", target_voice_id="rohan", target_voice_id_set=True)

    input_wav = tmp_path / "in.wav"
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    tone = (0.5 * np.sin(2.0 * np.pi * 150.0 * t)).astype(np.float32)
    pcm = np.clip(tone * 32767.0, -32768.0, 32767.0).astype("<i2")
    with wave.open(str(input_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    captured_reqs: list[object] = []

    class _CloneTTS:
        provider_name = "indicf5"

        def supports_language(self, lang: str) -> bool:
            return True

        async def synthesize(self, req):
            captured_reqs.append(req)
            return MagicMock(audio_bytes=b"RIFF" + b"\x00" * 1000, duration_ms=500.0)

        async def synthesize_with_logging(self, req):
            return await self.synthesize(req)

        async def close(self):
            return None

    fake_extractor = MagicMock()
    fake_extractor.extract = AsyncMock(return_value=input_wav)
    fake_extractor.get_duration_ms = AsyncMock(return_value=2000.0)
    fake_asr = MagicMock()
    fake_asr.transcribe = AsyncMock(
        return_value=TranscriptionResult(
            segments=[
                AudioSegment(
                    index=0,
                    start_ms=0.0,
                    end_ms=2000.0,
                    duration_ms=2000.0,
                    original_text="Hello world",
                    speaker_id="SPEAKER_00",
                    word_timestamps=[WordTimestamp(word="Hello", start_ms=0.0, end_ms=900.0)],
                )
            ],
            source_language="en",
            total_duration_ms=2000.0,
            provider_used=TranscriptionProvider.WHISPER,
        )
    )
    fake_mt = MagicMock()
    fake_mt.translate_batch = AsyncMock(return_value=["नमस्ते दुनिया"])
    fake_mt.translate = AsyncMock(return_value="नमस्ते दुनिया")
    fake_mt.close = AsyncMock()
    fake_cache = MagicMock()
    fake_cache.build_key = MagicMock(side_effect=lambda *a, **kw: f"k:{a[2]}")
    fake_cache.get = AsyncMock(return_value=None)
    fake_cache.set = AsyncMock(return_value=True)
    fake_cache.close = AsyncMock()
    out_wav = tmp_path / "out.wav"
    out_wav.write_bytes(b"RIFF" + b"\x00" * 40)
    fake_stitcher = MagicMock()
    fake_stitcher.stitch = AsyncMock(return_value=out_wav)
    from vaaniflow.emotion.detector import EmotionLabel, EmotionResult

    fake_ambient = MagicMock()
    fake_ambient._demucs_available = False
    fake_ambient.separate = AsyncMock(
        return_value=MagicMock(ambient_bytes=b"", has_significant_ambient=False, ambient_level_db=-96.0)
    )
    fake_emotion = MagicMock()
    fake_emotion.enabled = True
    fake_emotion.detect = AsyncMock(
        return_value=EmotionResult(
            label=EmotionLabel.NEUTRAL,
            confidence=1.0,
            pitch_mean_hz=150.0,
            energy_rms=0.1,
            tempo_bpm=120.0,
            speaking_rate=1.0,
            pitch_shift=0.0,
            tts_stability=0.5,
        )
    )
    fake_bt = MagicMock()
    fake_bt.enabled = False
    fake_bt.score = AsyncMock(
        return_value=MagicMock(bleu_score=1.0, should_retry=False, passed=True)
    )
    fake_bt.score_direct = AsyncMock(
        return_value=MagicMock(bleu_score=1.0, should_retry=False, passed=True)
    )
    fake_qc = MagicMock()
    fake_qc.config = MagicMock(auto_retry_on_fail=True)
    fake_qc.validate_pipeline_output = AsyncMock(
        side_effect=[
            MagicMock(
                segments=[],
                retry_segments=[0],
                overall_status="fail",
                pass_count=0,
                warn_count=0,
                fail_count=1,
            ),
            MagicMock(
                segments=[],
                retry_segments=[],
                overall_status="pass",
                pass_count=1,
                warn_count=0,
                fail_count=0,
            ),
            MagicMock(
                segments=[],
                retry_segments=[],
                overall_status="pass",
                pass_count=1,
                warn_count=0,
                fail_count=0,
            ),
        ]
    )
    fake_aligner = MagicMock()
    fake_aligner.align = AsyncMock(side_effect=lambda path, tx: tx)
    fake_subs = MagicMock()
    fake_subs.generate_srt = MagicMock(return_value=tmp_path / "o.srt")
    fake_subs.generate_vtt = MagicMock(return_value=tmp_path / "o.vtt")
    fake_lipsync = MagicMock()
    fake_lipsync.export = AsyncMock(return_value=None)
    fake_diarizer = MagicMock()
    fake_diarizer.diarize = AsyncMock(
        return_value=MagicMock(turns=[], speakers=[], backend_used="mock")
    )

    clone_job = DubbingJob(
        job_id=job_a.job_id,
        status=JobStatus.QUEUED,
        owner_id="user_a",
        tenant_id="t1",
        config=DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
            tts_provider=TTSProvider.INDIC_F5,
            translation_provider=TranslationProvider.SARVAM,
            enable_diarization=False,
            speaker_voice_map={"SPEAKER_00": "aditya"},
            enable_voice_cloning=True,
            clone_consent_attested=True,
        ),
    )
    deps = PipelineDependencies(
        extractor=fake_extractor,
        stitcher=fake_stitcher,
        cache=fake_cache,
        tts_providers={TTSProvider.INDIC_F5: _CloneTTS()},  # type: ignore[dict-item]
        translation_providers={
            TranslationProvider.SARVAM: fake_mt,
            TranslationProvider.GOOGLE: fake_mt,
        },
        transcription_providers={TranscriptionProvider.WHISPER: fake_asr},
        diarizer=fake_diarizer,
        ambient_preserver=fake_ambient,
        emotion_preserver=fake_emotion,
        back_translation_scorer=fake_bt,
        aligner=fake_aligner,
        subtitle_generator=fake_subs,
        lipsync_exporter=fake_lipsync,
        qc_controller=fake_qc,
        artifact_store=store,
    )
    pipeline = VaaniFlowPipeline(deps=deps)
    await pipeline.run(clone_job, input_wav, job_repo=repo)

    # 1. Both primary synthesis and QC retry received voice_id="rohan" (DB override) and reference_audio_path
    assert len(captured_reqs) == 2
    for req in captured_reqs:
        assert req.voice_id == "rohan"  # type: ignore[attr-defined]
        assert req.reference_audio_path is not None  # type: ignore[attr-defined]
        assert Path(req.reference_audio_path).exists()  # type: ignore[attr-defined]

    # 2. Registered speaker_reference artifact file survived job_temp_dir cleanup
    arts = await repo.get_artifacts(job_a.job_id, kind="speaker_reference")
    assert len(arts) == 1
    assert Path(arts[0]["storage_path"]).exists()

    # 3. Saved segment checkpoint preserves speaker_id and word_timestamps
    saved_segs = await repo.get_segments(job_a.job_id)
    assert saved_segs[0]["speaker_id"] == "SPEAKER_00"
    assert saved_segs[0]["word_timestamps"][0]["word"] == "Hello"

    # 4. Resuming a crashed (non-terminal) job from transcribe/translate checkpoints preserves speaker_id & word_timestamps
    job_c = DubbingJob(
        status=JobStatus.QUEUED,
        owner_id="user_a",
        tenant_id="t1",
        config=clone_job.config,
    )
    await repo.save(job_c)
    await repo.save_speakers(
        job_c.job_id,
        [SpeakerProfile(speaker_id="SPEAKER_00", target_voice_id="rohan")],
    )
    await repo.save_segments(
        job_c.job_id,
        [
            AudioSegment(
                index=0,
                start_ms=0.0,
                end_ms=2000.0,
                duration_ms=2000.0,
                original_text="Hello world",
                translated_text="नमस्ते दुनिया",
                speaker_id="SPEAKER_00",
                word_timestamps=[WordTimestamp(word="Hello", start_ms=0.0, end_ms=900.0)],
            )
        ],
    )
    await repo.save_stage(
        job_c.job_id,
        "transcribe",
        "completed",
        30.0,
        metadata={"segments": 1, "source_language": "en", "duration_ms": 2000.0},
    )
    await repo.save_stage(job_c.job_id, "translate", "completed", 50.0)
    captured_reqs.clear()
    await pipeline.run(job_c, input_wav, job_repo=repo)
    assert captured_reqs[0].speaker_id == "SPEAKER_00"  # type: ignore[attr-defined]
    assert captured_reqs[0].voice_id == "rohan"  # type: ignore[attr-defined]
    resumed_segs = await repo.get_segments(job_c.job_id)
    assert resumed_segs[0]["speaker_id"] == "SPEAKER_00"
    assert resumed_segs[0]["word_timestamps"][0]["word"] == "Hello"

    await db.close()


def test_glossary_fuzzy_restore_does_not_collide_multi_digit_indices():
    """VFGLOSS_1 must not match the prefix of VFGLOSS_10 during fuzzy restoration."""
    from vaaniflow.providers.translation.glossary import restore_glossary_terms

    replacements = {
        "__VFGLOSS_1__": "ALPHA",
        "__VFGLOSS_10__": "OMEGA",
    }
    assert (
        restore_glossary_terms("Use VFGLOSS_1 and VFGLOSS_10 today", replacements)
        == "Use ALPHA and OMEGA today"
    )
    assert (
        restore_glossary_terms("Use VFGLOSS 10 only", {"__VFGLOSS_1__": "ALPHA", "__VFGLOSS_10__": "OMEGA"})
        == "Use OMEGA only ALPHA"
    )
    assert (
        restore_glossary_terms("Use vfgloss_1__ and __VFGLOSS 10_", replacements)
        == "Use ALPHA and OMEGA"
    )


@pytest.mark.asyncio
async def test_speaker_patch_clears_clone_reference_artifact_id_and_preserves_when_omitted(
    tmp_path: Path,
):
    """PATCH must preserve clone_reference_artifact_id when omitted and clear it on null/empty."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from api.dependencies import get_current_principal, get_job_repo
    from api.middleware.auth_middleware import AuthPrincipal
    from api.routes.jobs import router as jobs_router
    from vaaniflow.db.engine import DatabaseManager
    from vaaniflow.models import DubbingJob, DubbingJobConfig, JobStatus, SpeakerProfile
    from vaaniflow.repository.sql_job_repository import SQLJobRepository

    db = DatabaseManager(f"sqlite+aiosqlite:///{tmp_path / 'clear_ref.db'}")
    await db.ensure_initialized()
    repo = SQLJobRepository(db)

    job = DubbingJob(
        status=JobStatus.QUEUED,
        owner_id="user_a",
        tenant_id="t1",
        config=DubbingJobConfig(source_language="en", target_language="hi"),
    )
    await repo.save(job)
    ref_file = tmp_path / "ref.wav"
    ref_file.write_bytes(b"RIFF" + b"\x00" * 36)
    art_id = await repo.register_artifact(job.job_id, "speaker_reference", str(ref_file))
    await repo.save_speakers(
        job.job_id,
        [
            SpeakerProfile(
                speaker_id="SPEAKER_00",
                display_name="Host",
                target_voice_id="shubh",
                clone_reference_artifact_id=art_id,
            )
        ],
    )

    test_app = FastAPI()
    test_app.include_router(jobs_router, prefix="/jobs")
    test_app.dependency_overrides[get_job_repo] = lambda: repo
    test_app.dependency_overrides[get_current_principal] = lambda: AuthPrincipal(
        user_id="user_a", tenant_id="t1", auth_method="test"
    )
    client = TestClient(test_app)

    # Omitting clone_reference_artifact_id must preserve it
    r1 = client.patch(f"/jobs/{job.job_id}/speakers/SPEAKER_00", json={"display_name": "Anchor"})
    assert r1.status_code == 200
    assert r1.json()["clone_reference_artifact_id"] == art_id
    assert r1.json()["display_name"] == "Anchor"

    # Explicit null must clear clone_reference_artifact_id
    r2 = client.patch(
        f"/jobs/{job.job_id}/speakers/SPEAKER_00",
        json={"clone_reference_artifact_id": None},
    )
    assert r2.status_code == 200
    assert r2.json()["clone_reference_artifact_id"] is None

    # Re-set, then clear with empty string
    r3 = client.patch(
        f"/jobs/{job.job_id}/speakers/SPEAKER_00",
        json={"clone_reference_artifact_id": art_id},
    )
    assert r3.status_code == 200
    assert r3.json()["clone_reference_artifact_id"] == art_id

    r4 = client.patch(
        f"/jobs/{job.job_id}/speakers/SPEAKER_00",
        json={"clone_reference_artifact_id": "   "},
    )
    assert r4.status_code == 200
    assert r4.json()["clone_reference_artifact_id"] is None

    await db.close()


@pytest.mark.asyncio
async def test_google_translate_batch_length_mismatch_and_gtx_glossary(monkeypatch):
    """Google batch rejects mismatched response counts and gtx fallback preserves glossary."""
    from unittest.mock import AsyncMock, MagicMock

    from vaaniflow.config import settings
    from vaaniflow.exceptions import TranslationError
    from vaaniflow.providers.translation.google_provider import GoogleTranslationProvider

    provider = GoogleTranslationProvider()
    provider.api_key = "fake-key"

    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json = AsyncMock(
        return_value={"data": {"translations": [{"translatedText": "Only one"}]}}
    )
    mock_cm = MagicMock()
    mock_cm.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_cm.__aexit__ = AsyncMock(return_value=None)
    mock_session = MagicMock()
    mock_session.post = MagicMock(return_value=mock_cm)
    provider._get_session = AsyncMock(return_value=mock_session)  # type: ignore[method-assign]

    with pytest.raises(TranslationError, match="returned 1 items for 2 inputs"):
        await provider.translate_batch(
            ["Use Alpha", "Use Beta"],
            "en",
            "hi",
            glossary={"Alpha": "अल्फा", "Beta": "बीटा"},
        )

    # Free-gtx fallback (when explicitly opted in) locks and restores glossary terms
    provider.api_key = ""
    monkeypatch.setattr(settings, "strict_privacy_mode", False)
    monkeypatch.setattr(settings, "allow_unauthenticated_consumer_fallback", True)
    seen_gtx_inputs: list[str] = []

    async def _fake_gtx(text: str, source: str, target: str) -> str:
        seen_gtx_inputs.append(text)
        return f"अनुवाद {text}"

    provider._translate_free_gtx = _fake_gtx  # type: ignore[method-assign]
    single = await provider.translate("Use VaaniFlow", "en", "hi", glossary={"VaaniFlow": "वाणीफ्लो"})
    batch = await provider.translate_batch(
        ["Open VaaniFlow"], "en", "hi", glossary={"VaaniFlow": "वाणीफ्लो"}
    )
    assert all("VFGLOSS_0" in inp for inp in seen_gtx_inputs)
    assert "वाणीफ्लो" in single and "VFGLOSS" not in single
    assert "वाणीफ्लो" in batch[0] and "VFGLOSS" not in batch[0]


@pytest.mark.asyncio
async def test_sarvam_translate_batch_accepts_context_kwargs():
    """Passing context_prev/context_next to Sarvam translate_batch must not raise TypeError."""
    from unittest.mock import AsyncMock

    from vaaniflow.providers.translation.sarvam_provider import SarvamTranslationProvider

    provider = SarvamTranslationProvider()
    provider.translate = AsyncMock(side_effect=["नमस्ते", "दुनिया"])  # type: ignore[method-assign]

    res = await provider.translate_batch(
        ["Hello", "World"],
        "en",
        "hi",
        context_prev="ignored",
        context_next="ignored",
    )
    assert res == ["नमस्ते", "दुनिया"]


@pytest.mark.asyncio
async def test_pipeline_respects_explicitly_cleared_speaker_voice_override(tmp_path: Path):
    """When DB SpeakerProfile override clears target_voice_id to None, config.speaker_voice_map is not resurrected."""
    from unittest.mock import AsyncMock, MagicMock

    from vaaniflow.config import Settings
    from vaaniflow.db.engine import DatabaseManager
    from vaaniflow.diarization.diarizer import DiarizationResult, DiarizationTurn
    from vaaniflow.models import (
        AudioSegment,
        DubbingJob,
        DubbingJobConfig,
        JobStatus,
        SpeakerProfile,
        SupportedLanguage,
        TranscriptionProvider,
        TranscriptionResult,
        TranslationProvider,
        TTSProvider,
    )
    from vaaniflow.pipeline import PipelineDependencies, VaaniFlowPipeline
    from vaaniflow.providers.tts.base import TTSSynthesisResponse
    from vaaniflow.qc.pipeline import PipelineQCResult, QCStatus
    from vaaniflow.repository.sql_job_repository import SQLJobRepository

    input_wav = tmp_path / "input.wav"
    input_wav.write_bytes(b"RIFF" + b"\x00" * 40)

    db = DatabaseManager(f"sqlite+aiosqlite:///{tmp_path / 'cleared_voice.db'}")
    await db.ensure_initialized()
    repo = SQLJobRepository(db)

    job = DubbingJob(
        status=JobStatus.QUEUED,
        owner_id="user_a",
        tenant_id="t1",
        config=DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
            tts_provider=TTSProvider.SARVAM,
            translation_provider=TranslationProvider.SARVAM,
            transcription_provider=TranscriptionProvider.WHISPER,
            voice_id="aditya",
            speaker_voice_map={"SPEAKER_00": "shubh"},
        ),
    )
    await repo.save(job)
    # Persist explicit clear: target_voice_id=None
    await repo.save_speakers(
        job.job_id,
        [SpeakerProfile(speaker_id="SPEAKER_00", display_name="Host", target_voice_id=None)],
    )

    fake_extractor = MagicMock()
    fake_extractor.extract = AsyncMock(return_value=input_wav)
    fake_extractor.get_duration_ms = AsyncMock(return_value=1500.0)
    fake_cache = MagicMock()
    fake_cache.build_key = MagicMock(side_effect=lambda *a, **kw: f"k:{a[2]}")
    fake_cache.get = AsyncMock(return_value=None)
    fake_cache.set = AsyncMock(return_value=True)
    fake_cache.close = AsyncMock()
    fake_ambient = MagicMock()
    fake_ambient.enabled = False
    fake_ambient._demucs_available = False
    fake_ambient.separate = AsyncMock(
        return_value=MagicMock(ambient_bytes=b"", has_significant_ambient=False, ambient_level_db=-96.0)
    )
    fake_asr = MagicMock()
    fake_asr.provider_name = "whisper"
    fake_asr.transcribe = AsyncMock(
        return_value=TranscriptionResult(
            segments=[
                AudioSegment(
                    index=0, start_ms=0.0, end_ms=1500.0, duration_ms=1500.0, original_text="Hello"
                )
            ],
            source_language="en",
            total_duration_ms=1500.0,
            provider_used=TranscriptionProvider.WHISPER,
        )
    )
    fake_diarizer = MagicMock()
    fake_diarizer.diarize = AsyncMock(
        return_value=DiarizationResult(
            turns=[DiarizationTurn(start_ms=0.0, end_ms=1500.0, speaker_id="SPEAKER_00")],
            speakers=[SpeakerProfile(speaker_id="SPEAKER_00", detected_gender="Male")],
            backend_used="mock",
        )
    )
    from vaaniflow.emotion.detector import EmotionLabel, EmotionResult

    fake_mt = MagicMock()
    fake_mt.provider_name = "sarvam"
    fake_mt.translate_batch = AsyncMock(return_value=["नमस्ते"])
    fake_mt.translate = AsyncMock(return_value="Hello")
    fake_mt.close = AsyncMock()
    fake_emotion = MagicMock()
    fake_emotion.enabled = False
    fake_emotion.detect = AsyncMock(
        return_value=EmotionResult(
            label=EmotionLabel.NEUTRAL,
            confidence=1.0,
            pitch_mean_hz=150.0,
            energy_rms=0.1,
            tempo_bpm=120.0,
            speaking_rate=1.0,
            pitch_shift=0.0,
            tts_stability=0.5,
        )
    )
    fake_bt = MagicMock()
    fake_bt.enabled = False
    fake_bt.score = AsyncMock(
        return_value=MagicMock(bleu_score=1.0, should_retry=False, passed=True)
    )
    fake_bt.score_direct = AsyncMock(
        return_value=MagicMock(bleu_score=1.0, should_retry=False, passed=True)
    )
    fake_aligner = MagicMock()
    fake_aligner.enabled = False
    fake_aligner.align = AsyncMock(side_effect=lambda _, tr: tr)
    fake_subs = MagicMock()
    fake_subs.generate_srt = AsyncMock(return_value=tmp_path / "out.srt")
    fake_subs.generate_vtt = AsyncMock(return_value=tmp_path / "out.vtt")
    fake_lipsync = MagicMock()
    fake_lipsync.enabled = False
    fake_qc = MagicMock()
    fake_qc.config = MagicMock(auto_retry_on_fail=False)
    fake_qc.validate_pipeline_output = AsyncMock(
        return_value=PipelineQCResult(
            overall_status=QCStatus.PASS,
            segments=[],
            pass_count=1,
            warn_count=0,
            fail_count=0,
            retry_segments=[],
        )
    )
    out_wav = tmp_path / "out.wav"
    out_wav.write_bytes(b"RIFF" + b"\x00" * 40)
    fake_stitcher = MagicMock()
    fake_stitcher.stitch = AsyncMock(return_value=out_wav)

    captured_voices: list[str] = []

    class _CaptureTTS:
        provider_name = "sarvam"

        async def synthesize_with_logging(self, req):
            captured_voices.append(req.voice_id)
            return TTSSynthesisResponse(audio_bytes=b"RIFF" + b"\x00" * 100, duration_ms=1500.0, provider="sarvam")

        async def close(self):
            return None

    cfg = Settings(
        OFFLINE_MODE=False,
        QC_ENABLED=False,
        BOUNDARY_OPTIMIZATION_ENABLED=False,
        OUTPUT_DIR=str(tmp_path / "out"),
        DATA_DIR=str(tmp_path / "data"),
    )
    deps = PipelineDependencies(
        app_settings=cfg,
        extractor=fake_extractor,
        stitcher=fake_stitcher,
        cache=fake_cache,
        tts_providers={TTSProvider.SARVAM: _CaptureTTS(), TTSProvider.GTTS: _CaptureTTS()},  # type: ignore[dict-item]
        translation_providers={TranslationProvider.SARVAM: fake_mt, TranslationProvider.GOOGLE: fake_mt},
        transcription_providers={TranscriptionProvider.WHISPER: fake_asr},
        diarizer=fake_diarizer,
        ambient_preserver=fake_ambient,
        emotion_preserver=fake_emotion,
        back_translation_scorer=fake_bt,
        aligner=fake_aligner,
        subtitle_generator=fake_subs,
        lipsync_exporter=fake_lipsync,
        qc_controller=fake_qc,
    )
    pipeline = VaaniFlowPipeline(deps=deps)
    await pipeline.run(job, input_wav, job_repo=repo)

    assert captured_voices == ["aditya"]
    await db.close()


