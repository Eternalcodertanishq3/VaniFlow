"""
Phase 6 (P2-07 through P2-11) unit & streaming verification tests:
- P2-07: Disk-streamed upload validation (zero full-file RAM buffering)
- P2-08: Streaming FFmpeg sidechain-ducked remix, EBU R128 normalizer (44.1 kHz), chunked separation
- P2-09: O(1) FFmpeg concat demuxer stitching, WAV-header timing, duration-scaled timeouts
- P2-10: Bounded free gtx batch concurrency semaphore
- P2-11: Broadcast-wrapped/monotonic Indic & English subtitles, batched embeddings, Dockerfile Noto fonts
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import math
import shutil
import struct
import tracemalloc
import wave
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from fastapi import HTTPException, UploadFile
from starlette.datastructures import Headers

from api.middleware.upload_validation import stream_upload_to_file
from vaaniflow.audio.ambient_separator import AmbientAudioPreserver
from vaaniflow.audio.demucs_separator import DemucsAmbientPreserver
from vaaniflow.audio.normalizer import AudioNormalizer
from vaaniflow.audio.stitcher import (
    AudioStitcher,
    _escape_concat_path,
    _read_wav_duration_sec,
    compute_ffmpeg_timeout,
)
from vaaniflow.config import settings
from vaaniflow.models import AudioSegment, DubbingJobConfig, SupportedLanguage
from vaaniflow.providers.translation.google_provider import GoogleTranslationProvider
from vaaniflow.quality.embedding_scorer import EmbeddingQualityScorer
from vaaniflow.subtitles.generator import SubtitleGenerator, wrap_subtitle_text


def _make_sine_wav(duration_ms: float, freq_hz: float = 440.0, sr: int = 44100) -> bytes:
    n_frames = max(1, int(round((duration_ms / 1000.0) * sr)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_frames):
            val = int(12000 * math.sin(2.0 * math.pi * freq_hz * i / sr))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


class _FakeChunkedUpload:
    """Async UploadFile-like stream generating chunks lazily without holding full payload in RAM."""

    def __init__(self, header: bytes, body_size: int, filename: str, content_type: str):
        self.filename = filename
        self.content_type = content_type
        self.headers = Headers({"content-type": content_type})
        self._header = header
        self._remaining = body_size
        self._sent_header = False

    async def read(self, size: int = 1024 * 1024) -> bytes:
        if not self._sent_header:
            self._sent_header = True
            take = min(max(0, size - len(self._header)), self._remaining)
            self._remaining -= take
            return self._header + (b"\x00" * take)
        if self._remaining <= 0:
            return b""
        take = min(size, self._remaining)
        self._remaining -= take
        return b"\x00" * take


@pytest.mark.asyncio
async def test_stream_upload_low_memory_and_exact_sha256(tmp_path: Path):
    """P2-07: Streaming a 16 MB WAV stays well under 15 MB peak Python allocation and matches SHA-256."""
    wav_hdr = _make_sine_wav(50.0)[:44]
    payload_size = 16 * 1024 * 1024
    fake_upload = _FakeChunkedUpload(wav_hdr, payload_size, "longform.wav", "audio/wav")

    expected = hashlib.sha256(wav_hdr)
    remaining = payload_size
    zero_mb = b"\x00" * (1024 * 1024)
    while remaining > 0:
        take = min(remaining, len(zero_mb))
        expected.update(zero_mb[:take])
        remaining -= take

    tracemalloc.start()
    try:
        out_path, sha, total_size, ext = await stream_upload_to_file(
            fake_upload,  # type: ignore[arg-type]
            tmp_path,
            chunk_size=1024 * 1024,
            max_bytes=50 * 1024 * 1024,
        )
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert out_path.exists()
    assert ext == ".wav"
    assert total_size == len(wav_hdr) + payload_size
    assert sha == expected.hexdigest()
    assert peak < 15 * 1024 * 1024, f"Expected < 15 MB peak allocation, got {peak}"


@pytest.mark.asyncio
async def test_stream_upload_rejects_spoofed_chunk0_and_cleans_part(tmp_path: Path):
    """P2-07: Disguised playlist rejected on chunk 0 leaving zero .part files on disk."""
    spoof = UploadFile(
        file=io.BytesIO(b"#EXTM3U\nhttp://evil.example/a.ts\n" + b"x" * 2048),
        filename="fake.mp4",
        headers=Headers({"content-type": "video/mp4"}),
    )
    with pytest.raises(HTTPException) as exc_info:
        await stream_upload_to_file(spoof, tmp_path)
    assert exc_info.value.status_code == 400
    assert list(tmp_path.glob("*.part")) == []


def test_compute_ffmpeg_timeout_scales_with_duration():
    """P2-09: Timeout scales linearly for long-form media with 120s minimum."""
    assert compute_ffmpeg_timeout(0.0) == 120.0
    assert compute_ffmpeg_timeout(30_000.0) == 120.0
    assert compute_ffmpeg_timeout(3_600_000.0) == 5400.0  # 60 min -> 90 min timeout


def test_escape_concat_path_quotes_and_slashes():
    """P2-09: Concat list paths normalize separators to '/' and escape single quotes as '\\''."""
    escaped = _escape_concat_path(Path(r"C:\tmp\it's a test\seg.wav"))
    assert escaped == "C:/tmp/it'\\''s a test/seg.wav"


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
async def test_stitcher_concat_demuxer_50_segments_zero_ffprobe(tmp_path: Path):
    """P2-09: Stitching 50 PCM WAV segments uses WAV headers (0 ffprobe calls) and stays in sync."""
    stitcher = AudioStitcher(output_dir=tmp_path)
    segments: list[AudioSegment] = []
    wav_200 = _make_sine_wav(200.0, freq_hz=440.0, sr=44100)
    for i in range(50):
        start = i * 250.0
        end = start + 200.0
        segments.append(
            AudioSegment(
                index=i,
                start_ms=start,
                end_ms=end,
                duration_ms=200.0,
                original_text=f"seg {i}",
                translated_text=f"seg {i}",
                audio_bytes=wav_200,
            )
        )
    expected_total_ms = 50 * 250.0
    with patch.object(stitcher, "_get_duration", new_callable=AsyncMock) as mock_probe:
        out_path = await stitcher.stitch(segments, expected_total_ms, "p209_50")
    assert mock_probe.call_count == 0
    assert out_path.exists()
    actual_dur = _read_wav_duration_sec(out_path)
    assert actual_dur is not None
    assert abs(actual_dur * 1000.0 - expected_total_ms) <= 50.0
    assert len(stitcher.last_segment_timings) == 50


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
async def test_streaming_remix_and_normalizer_preserve_44100hz(tmp_path: Path):
    """P2-08: Streaming sidechain remix and EBU R128 normalizer succeed without clipping."""
    dubbed = tmp_path / "dub.wav"
    ambient = tmp_path / "amb.wav"
    remixed = tmp_path / "remix.wav"
    normalized = tmp_path / "norm.wav"
    dubbed.write_bytes(_make_sine_wav(1500.0, freq_hz=440.0, sr=44100))
    ambient.write_bytes(_make_sine_wav(1500.0, freq_hz=110.0, sr=44100))

    preserver = AmbientAudioPreserver(enabled=True, ambient_gain_db=-6.0)
    await preserver.remix_files(dubbed, ambient, remixed)
    assert remixed.exists() and remixed.stat().st_size > 1000

    await AudioNormalizer.normalize_volume(remixed, output_path=normalized, target_lufs=-16.0, target_rate=44100)
    assert normalized.exists()
    with wave.open(str(normalized), "rb") as wf:
        assert wf.getframerate() == 44100
        assert wf.getnchannels() == 1


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
async def test_demucs_separate_file_chunks_long_audio(tmp_path: Path):
    """P2-08: separate_file splits audio into chunks on disk and concatenates stems cleanly."""
    inp = tmp_path / "long_in.wav"
    vox_out = tmp_path / "vox_out.wav"
    amb_out = tmp_path / "amb_out.wav"
    inp.write_bytes(_make_sine_wav(2500.0, freq_hz=330.0, sr=16000))

    preserver = DemucsAmbientPreserver(enabled=True, fallback_to_spectral=True)
    preserver._demucs_available = False  # Force fast spectral fallback for chunking mechanics test
    with patch.object(preserver._spectral_fallback, "separate", wraps=preserver._spectral_fallback.separate) as spy:
        vox, amb, _db, _sig = await preserver.separate_file(inp, vox_out, amb_out, chunk_seconds=1.0)
    assert spy.call_count >= 2
    assert vox.exists() and vox.stat().st_size > 1000
    assert amb.exists() and amb.stat().st_size > 1000


@pytest.mark.asyncio
async def test_google_free_gtx_batch_respects_concurrency_semaphore(monkeypatch):
    """P2-10: Free gtx translate_batch enforces max_provider_concurrency semaphore."""
    monkeypatch.setattr(settings, "google_translate_api_key", "")
    monkeypatch.setattr(settings, "strict_privacy_mode", False)
    monkeypatch.setattr(settings, "allow_unauthenticated_consumer_fallback", True)
    monkeypatch.setattr(settings, "max_provider_concurrency", 2)

    provider = GoogleTranslationProvider()
    active = 0
    peak = 0

    async def _fake_gtx(text: str, source: str, target: str) -> str:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.02)
        active -= 1
        return f"hi:{text}"

    with patch.object(provider, "_translate_free_gtx", side_effect=_fake_gtx):
        out = await provider.translate_batch([f"line {i}" for i in range(8)], "en", "hi")

    assert len(out) == 8
    assert peak <= 2


def test_subtitle_wrapping_indic_and_english_monotonic_alignment(tmp_path: Path):
    """P2-11: 50-word EN & Hindi cues wrap into <=42 char 2-line monotonic non-overlapping cues."""
    en_long = " ".join(["localization"] * 50)
    hi_long = " ".join(["अनुवाद"] * 50)
    wrapped = wrap_subtitle_text("This is a moderately long sentence for broadcast subtitle wrapping", 42, 2)
    assert len(wrapped.splitlines()) <= 2

    gen = SubtitleGenerator(enabled=True, output_dir=str(tmp_path))
    segments = [
        AudioSegment(
            index=0,
            start_ms=0.0,
            end_ms=5000.0,
            duration_ms=5000.0,
            original_text=en_long,
            translated_text=en_long,
        ),
        AudioSegment(
            index=1,
            start_ms=4000.0,
            end_ms=9000.0,
            duration_ms=5000.0,
            original_text=hi_long,
            translated_text=hi_long,
        ),
    ]
    srt_path = gen.generate_srt(segments, "p211")
    vtt_path = gen.generate_vtt(segments, "p211")
    assert srt_path and srt_path.exists()
    assert vtt_path and vtt_path.exists()

    srt_text = srt_path.read_text(encoding="utf-8")
    # Every cue body has <= 2 lines
    blocks = [b for b in srt_text.strip().split("\n\n") if b.strip()]
    assert len(blocks) > 2
    for blk in blocks:
        lines = blk.splitlines()
        body_lines = lines[2:]
        assert len(body_lines) <= 2
        assert all(len(line) <= 42 for line in body_lines)

    # Monotonic non-overlapping cue timestamps
    prev_end = -1.0
    for blk in blocks:
        ts_line = blk.splitlines()[1]
        start_s, end_s = [p.strip() for p in ts_line.split("-->")]

        def _parse(ts: str) -> float:
            hms, ms = ts.split(",")
            h, m, s = [int(x) for x in hms.split(":")]
            return (h * 3600 + m * 60 + s) * 1000.0 + int(ms)

        st, en = _parse(start_s), _parse(end_s)
        assert st >= prev_end
        assert en > st
        prev_end = en


@pytest.mark.asyncio
async def test_embedding_scorer_score_batch_uses_single_batched_encode():
    """P2-11: score_batch encodes all pairs in batched calls rather than 1-by-1."""
    scorer = EmbeddingQualityScorer(threshold=0.7)
    fake_model = MagicMock()
    fake_model.encode.side_effect = lambda texts, normalize_embeddings=True, batch_size=64: (
        np.ones((len(texts), 4), dtype=np.float32) * 0.5
    )
    scorer._model = fake_model

    scores = await scorer.score_batch([("hello", "hi"), ("world", "earth"), ("foo", "bar")], batch_size=64)
    assert len(scores) == 3
    assert fake_model.encode.call_count == 2  # 1 call for texts_a, 1 call for texts_b
    assert all(isinstance(s.cosine_similarity, float) for s in scores)


def test_dockerfile_installs_noto_fonts_and_config_has_burn_subtitles():
    """P2-11: Dockerfile includes fonts-noto-core and DubbingJobConfig exposes burn_subtitles."""
    dockerfile = Path("docker/Dockerfile").read_text(encoding="utf-8")
    assert "fonts-noto-core" in dockerfile
    cfg = DubbingJobConfig(target_language=SupportedLanguage.HINDI)
    assert cfg.burn_subtitles is False


@pytest.mark.asyncio
async def test_stream_upload_handles_tiny_first_chunks(tmp_path: Path):
    """P2-07: Trickle-streamed 4-byte chunks still validate RIFF/WAVE magic bytes correctly."""
    wav_data = _make_sine_wav(50.0, sr=16000)

    class _TinyChunkUpload:
        filename = "trickle.wav"
        content_type = "audio/wav"
        headers = Headers({"content-type": "audio/wav"})

        def __init__(self, data: bytes):
            self._data = data
            self._pos = 0

        async def read(self, size: int = 1024 * 1024) -> bytes:
            if self._pos >= len(self._data):
                return b""
            chunk = self._data[self._pos : self._pos + 4]
            self._pos += 4
            return chunk

    out_path, sha, total_size, ext = await stream_upload_to_file(
        _TinyChunkUpload(wav_data),  # type: ignore[arg-type]
        tmp_path,
    )
    assert out_path.exists()
    assert ext == ".wav"
    assert total_size == len(wav_data)
    assert sha == hashlib.sha256(wav_data).hexdigest()


@pytest.mark.asyncio
async def test_stream_upload_max_bytes_error_uses_effective_limit(tmp_path: Path):
    """P2-07: 413 message reports the effective max_bytes limit, not global default."""
    wav_hdr = _make_sine_wav(50.0)[:44]
    fake_upload = _FakeChunkedUpload(wav_hdr, 3 * 1024 * 1024, "too_big.wav", "audio/wav")
    with pytest.raises(HTTPException) as exc_info:
        await stream_upload_to_file(
            fake_upload,  # type: ignore[arg-type]
            tmp_path,
            chunk_size=1024 * 1024,
            max_bytes=1 * 1024 * 1024,
        )
    assert exc_info.value.status_code == 413
    assert "Maximum: 1MB" in exc_info.value.detail
    assert list(tmp_path.glob("*.part")) == []


def test_subtitle_line_length_never_exceeds_max_chars_on_early_word_breaks(tmp_path: Path):
    """P2-11: Word-wrap packs by actual line length so no cue overflows max_chars."""
    # Crafted so total chars <= 84 (42*2), yet breaks across 3 lines if wrapped at 42 chars
    text = ("a" * 28) + " " + ("b" * 28) + " " + ("c" * 20)
    gen = SubtitleGenerator(enabled=True, output_dir=str(tmp_path), max_chars_per_line=42, max_lines=2)
    segs = [
        AudioSegment(
            index=0,
            start_ms=0.0,
            end_ms=4000.0,
            duration_ms=4000.0,
            original_text=text,
            translated_text=text,
        )
    ]
    srt_path = gen.generate_srt(segs, "wrap_edge")
    assert srt_path is not None
    blocks = [b for b in srt_path.read_text(encoding="utf-8").strip().split("\n\n") if b.strip()]
    assert len(blocks) == 2
    for blk in blocks:
        body_lines = blk.splitlines()[2:]
        assert len(body_lines) <= 2
        assert all(len(line) <= 42 for line in body_lines)


@pytest.mark.asyncio
async def test_extractor_scales_ffmpeg_timeout_from_ffprobe_duration(tmp_path: Path):
    """P2-09: AudioExtractor parses ffprobe duration and scales ffmpeg timeout accordingly."""
    from vaaniflow.audio.extractor import AudioExtractor

    inp = tmp_path / "long.mp4"
    inp.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 32)
    out_dir = tmp_path / "out"
    seen_timeouts: list[float] = []

    async def _fake_subproc(cmd, **kwargs):
        seen_timeouts.append(kwargs.get("timeout"))
        if "ffprobe" in cmd[0]:
            return (0, b"format_name=mov,mp4,m4a,3gp,3g2,mj2\nduration=3600.0\n", b"")
        Path(cmd[-1]).write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
        return (0, b"", b"")

    ext = AudioExtractor()
    with (
        patch("vaaniflow.audio.extractor._resolve_ffmpeg", return_value="ffmpeg"),
        patch("vaaniflow.audio.extractor._resolve_ffprobe", return_value="ffprobe"),
        patch("vaaniflow.audio.extractor.run_subprocess_cancellable", side_effect=_fake_subproc),
    ):
        await ext.extract(inp, output_dir=out_dir)

    assert len(seen_timeouts) == 2
    assert seen_timeouts[0] == 30.0
    assert seen_timeouts[1] == 5400.0  # 3600s * 1.5


@pytest.mark.asyncio
async def test_stream_upload_cancelled_cleans_part_file(tmp_path: Path):
    """P2-07: asyncio.CancelledError during upload closes FD and removes .part file."""
    wav_hdr = _make_sine_wav(50.0, sr=16000)[:64]

    class _CancelMidUpload:
        filename = "cancelled.wav"
        content_type = "audio/wav"
        headers = Headers({"content-type": "audio/wav"})

        def __init__(self):
            self._n = 0

        async def read(self, size: int = 1024 * 1024) -> bytes:
            self._n += 1
            if self._n == 1:
                return wav_hdr
            raise asyncio.CancelledError("client disconnected")

    with pytest.raises(asyncio.CancelledError):
        await stream_upload_to_file(_CancelMidUpload(), tmp_path)  # type: ignore[arg-type]
    assert list(tmp_path.glob("*.part")) == []


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
async def test_demucs_separate_file_preserves_ambient_alignment_with_silent_chunks(tmp_path: Path):
    """P2-08: Silent ambient chunk emits matching silence WAV instead of shifting later ambient."""
    from vaaniflow.audio.demucs_separator import SeparationResult

    inp = tmp_path / "in3s.wav"
    vox_out = tmp_path / "nested" / "vox.wav"
    amb_out = tmp_path / "nested" / "amb.wav"
    inp.write_bytes(_make_sine_wav(3000.0, freq_hz=330.0, sr=16000))

    pres = DemucsAmbientPreserver(enabled=True, fallback_to_spectral=True)
    calls = 0

    async def _fake_sep(raw: bytes) -> SeparationResult:
        nonlocal calls
        calls += 1
        if calls == 1:
            return SeparationResult(
                vocals_bytes=raw,
                ambient_bytes=b"",
                ambient_level_db=-96.0,
                has_significant_ambient=False,
            )
        return SeparationResult(
            vocals_bytes=raw,
            ambient_bytes=raw,
            ambient_level_db=-12.0,
            has_significant_ambient=True,
        )

    with patch.object(pres, "separate", side_effect=_fake_sep):
        vp, ap, _db, sig = await pres.separate_file(inp, vox_out, amb_out, chunk_seconds=1.0)

    assert sig is True
    vd = _read_wav_duration_sec(vp)
    ad = _read_wav_duration_sec(ap)
    assert vd is not None and ad is not None
    assert abs(vd - ad) <= 0.05, f"Ambient desynced: vocals={vd:.3f}s vs ambient={ad:.3f}s"


@pytest.mark.asyncio
async def test_demucs_separate_file_missing_input_raises_audio_processing_error(tmp_path: Path):
    """P2-08: Missing input file raises AudioProcessingError cleanly instead of FileNotFoundError."""
    from vaaniflow.exceptions import AudioProcessingError

    pres = DemucsAmbientPreserver(enabled=False)
    with pytest.raises(AudioProcessingError):
        await pres.separate_file(
            tmp_path / "does_not_exist.wav",
            tmp_path / "vox.wav",
            tmp_path / "amb.wav",
        )


@pytest.mark.asyncio
async def test_ambient_remix_files_bypass_creates_output_parent_dir(tmp_path: Path):
    """P2-08: Bypass copy path in remix_files creates missing output parent directory."""
    dubbed = tmp_path / "dub.wav"
    dubbed.write_bytes(_make_sine_wav(100.0, sr=44100))
    out = tmp_path / "missing_dir" / "out.wav"
    pres = AmbientAudioPreserver(enabled=True)
    await pres.remix_files(dubbed, tmp_path / "no_ambient.wav", out)
    assert out.exists() and out.stat().st_size == dubbed.stat().st_size


@pytest.mark.asyncio
async def test_back_translation_score_direct_batch_uses_single_batched_encode():
    """P2-10/P2-11: BackTranslationQualityScorer.score_direct_batch batches embeddings."""
    from vaaniflow.quality.back_translation import BackTranslationQualityScorer

    scorer = BackTranslationQualityScorer(threshold=0.3, enabled=True, embedding_enabled=True)
    fake_model = MagicMock()
    fake_model.encode.side_effect = lambda texts, normalize_embeddings=True, batch_size=64: (
        np.ones((len(texts), 4), dtype=np.float32) * 0.5
    )
    scorer.embedding_scorer._model = fake_model

    pairs = [
        ("hello world", "नमस्ते दुनिया"),
        ("", "ignored"),
        ("missing target", "   "),
        ("good morning", "सुप्रभात"),
    ]
    results = await scorer.score_direct_batch(pairs, "en", "hi", batch_size=64)
    assert len(results) == 4
    assert results[1].passed is True
    assert results[2].passed is False and results[2].should_retry is True
    assert fake_model.encode.call_count == 2  # 1 batched call for texts_a, 1 for texts_b


@pytest.mark.asyncio
async def test_subtitle_burn_scales_timeout_from_duration(tmp_path: Path):
    """P2-11: SubtitleGenerator.burn_subtitles scales timeout using duration_ms / ffprobe."""
    vid = tmp_path / "in.mp4"
    srt = tmp_path / "sub.srt"
    out = tmp_path / "out.mp4"
    vid.write_bytes(b"mp4")
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")

    seen_timeouts: list[float] = []

    async def _fake_run(cmd, **kwargs):
        seen_timeouts.append(kwargs.get("timeout"))
        Path(cmd[-1]).write_bytes(b"burned")
        return (0, b"", b"")

    gen = SubtitleGenerator(enabled=True, output_dir=str(tmp_path))
    with (
        patch("shutil.which", return_value="ffmpeg"),
        patch("vaaniflow.subtitles.generator.run_subprocess_cancellable", side_effect=_fake_run),
    ):
        await gen.burn_subtitles(vid, srt, out, duration_ms=3_600_000.0)

    assert seen_timeouts == [5400.0]


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
async def test_stitcher_1000_uniform_segments_fast_under_15s(tmp_path: Path):
    """P2-09: Stitching 1,000 uniform 44.1kHz PCM WAV segments finishes well under 15s."""
    import time

    wav_200 = _make_sine_wav(200.0, freq_hz=440.0, sr=44100)
    segs = [
        AudioSegment(
            index=i,
            start_ms=i * 250.0,
            end_ms=i * 250.0 + 200.0,
            duration_ms=200.0,
            original_text=f"s{i}",
            translated_text=f"t{i}",
            audio_bytes=wav_200,
        )
        for i in range(1000)
    ]
    stitcher = AudioStitcher(output_dir=tmp_path)
    t0 = time.perf_counter()
    with patch.object(stitcher, "_get_duration", new_callable=AsyncMock) as mock_probe:
        out = await stitcher.stitch(segs, 1000 * 250.0, "p209_1000")
    elapsed = time.perf_counter() - t0
    assert mock_probe.call_count == 0
    assert out.exists()
    dur = _read_wav_duration_sec(out)
    assert dur is not None
    assert abs(dur * 1000.0 - 250_000.0) <= 50.0
    assert elapsed < 15.0, f"Expected 1,000-segment stitch < 15s, got {elapsed:.2f}s"


def test_pipeline_wires_subtitle_wrap_settings_from_config():
    """P2-11: VaaniFlowPipeline passes subtitle_max_chars_per_line and subtitle_max_lines."""
    from vaaniflow.config import Settings
    from vaaniflow.pipeline import PipelineDependencies, VaaniFlowPipeline

    cfg = Settings(subtitle_max_chars_per_line=36, subtitle_max_lines=3)
    pipe = VaaniFlowPipeline(PipelineDependencies(app_settings=cfg))
    assert pipe.subtitle_generator.max_chars_per_line == 36
    assert pipe.subtitle_generator.max_lines == 3


@pytest.mark.asyncio
async def test_pipeline_stage65_propagates_job_cancelled_error(tmp_path: Path):
    """P2-08: JobCancelledError from remix_files is re-raised, never swallowed into in-RAM remix."""
    from vaaniflow.cancellation import JobCancelledError
    from vaaniflow.config import Settings
    from vaaniflow.models import (
        DubbingJob,
        TranscriptionProvider,
        TranscriptionResult,
        TTSProvider,
        TTSResult,
    )
    from vaaniflow.pipeline import PipelineDependencies, VaaniFlowPipeline

    in_wav = tmp_path / "in.wav"
    out_wav = tmp_path / "out.wav"
    amb_wav = tmp_path / "amb.wav"
    in_wav.write_bytes(_make_sine_wav(500.0, sr=16000))
    out_wav.write_bytes(_make_sine_wav(500.0, sr=44100))
    amb_wav.write_bytes(_make_sine_wav(500.0, sr=44100))

    class _CancellingPreserver:
        enabled = True

        async def separate_file(self, inp, vox, amb, cancellation_token=None):
            vox.write_bytes(inp.read_bytes())
            amb.write_bytes(amb_wav.read_bytes())
            return vox, amb, -12.0, True

        async def remix_files(self, dubbed, ambient, output, cancellation_token=None):
            raise JobCancelledError("cancelled during remix")

        async def remix(self, dubbed_bytes, ambient_bytes):
            raise AssertionError("in-RAM remix must NOT be called after JobCancelledError")

    cfg = Settings(
        ambient_separation_enabled=True,
        subtitle_generation_enabled=False,
        lipsync_export_enabled=False,
        output_dir=str(tmp_path),
    )
    pipe = VaaniFlowPipeline(PipelineDependencies(app_settings=cfg))
    pipe.ambient_preserver = _CancellingPreserver()  # type: ignore[assignment]
    pipe.extractor.extract = AsyncMock(return_value=in_wav)  # type: ignore[method-assign]
    seg = AudioSegment(
        index=0,
        start_ms=0.0,
        end_ms=500.0,
        duration_ms=500.0,
        original_text="hi",
        translated_text="नमस्ते",
        audio_bytes=_make_sine_wav(500.0, sr=44100),
    )
    pipe._transcribe = AsyncMock(  # type: ignore[method-assign]
        return_value=TranscriptionResult(
            segments=[seg],
            source_language=SupportedLanguage.ENGLISH,
            total_duration_ms=500.0,
            provider_used=TranscriptionProvider.WHISPER,
        )
    )
    pipe._translate = AsyncMock(  # type: ignore[method-assign]
        return_value=MagicMock(
            segments=[seg], source_language=SupportedLanguage.ENGLISH, target_language=SupportedLanguage.HINDI
        )
    )
    pipe._synthesize = AsyncMock(  # type: ignore[method-assign]
        return_value=TTSResult(
            segments=[seg],
            provider_used=TTSProvider.SARVAM,
            total_characters=2,
            total_audio_bytes=len(seg.audio_bytes or b""),
        )
    )
    pipe.qc = MagicMock(
        run=AsyncMock(return_value=MagicMock(retry_segments=[], failed_segments=[], status=MagicMock(value="pass")))
    )  # type: ignore[assignment]
    pipe.stitcher.stitch = AsyncMock(return_value=out_wav)  # type: ignore[method-assign]

    job = DubbingJob(config=DubbingJobConfig(target_language=SupportedLanguage.HINDI, preserve_ambient=True))
    with pytest.raises(JobCancelledError):
        await pipe.run(job, in_wav)


@pytest.mark.asyncio
async def test_pipeline_stage65_guards_asyncmock_uses_remix(tmp_path: Path):
    """P2-08: AsyncMock ambient_preserver falls back to .remix() instead of silently skipping."""
    from vaaniflow.audio.ambient_separator import SeparationResult
    from vaaniflow.config import Settings
    from vaaniflow.models import (
        DubbingJob,
        TranscriptionProvider,
        TranscriptionResult,
        TTSProvider,
        TTSResult,
    )
    from vaaniflow.pipeline import PipelineDependencies, VaaniFlowPipeline

    in_wav = tmp_path / "in.wav"
    out_wav = tmp_path / "out.wav"
    wav_bytes = _make_sine_wav(500.0, sr=44100)
    in_wav.write_bytes(wav_bytes)
    out_wav.write_bytes(wav_bytes)

    mock_pres = AsyncMock()
    mock_pres.enabled = True
    mock_pres.separate.return_value = SeparationResult(
        vocals_bytes=wav_bytes, ambient_bytes=wav_bytes, ambient_level_db=-12.0, has_significant_ambient=True
    )
    mock_pres.remix.return_value = wav_bytes

    cfg = Settings(
        ambient_separation_enabled=True,
        subtitle_generation_enabled=False,
        lipsync_export_enabled=False,
        output_dir=str(tmp_path),
    )
    pipe = VaaniFlowPipeline(PipelineDependencies(app_settings=cfg))
    pipe.ambient_preserver = mock_pres  # type: ignore[assignment]
    pipe.extractor.extract = AsyncMock(return_value=in_wav)  # type: ignore[method-assign]
    seg = AudioSegment(
        index=0,
        start_ms=0.0,
        end_ms=500.0,
        duration_ms=500.0,
        original_text="hi",
        translated_text="नमस्ते",
        audio_bytes=wav_bytes,
    )
    pipe._transcribe = AsyncMock(  # type: ignore[method-assign]
        return_value=TranscriptionResult(
            segments=[seg],
            source_language=SupportedLanguage.ENGLISH,
            total_duration_ms=500.0,
            provider_used=TranscriptionProvider.WHISPER,
        )
    )
    pipe._translate = AsyncMock(  # type: ignore[method-assign]
        return_value=MagicMock(
            segments=[seg], source_language=SupportedLanguage.ENGLISH, target_language=SupportedLanguage.HINDI
        )
    )
    pipe._synthesize = AsyncMock(  # type: ignore[method-assign]
        return_value=TTSResult(
            segments=[seg],
            provider_used=TTSProvider.SARVAM,
            total_characters=2,
            total_audio_bytes=len(seg.audio_bytes or b""),
        )
    )
    pipe.qc = MagicMock(
        run=AsyncMock(return_value=MagicMock(retry_segments=[], failed_segments=[], status=MagicMock(value="pass")))
    )  # type: ignore[assignment]
    pipe.stitcher.stitch = AsyncMock(return_value=out_wav)  # type: ignore[method-assign]

    job = DubbingJob(config=DubbingJobConfig(target_language=SupportedLanguage.HINDI, preserve_ambient=True))
    await pipe.run(job, in_wav)
    assert mock_pres.remix.await_count == 1
    assert mock_pres.remix_files.await_count == 0
