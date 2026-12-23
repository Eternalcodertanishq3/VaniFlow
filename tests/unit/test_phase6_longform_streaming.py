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

    await AudioNormalizer.normalize_volume(
        remixed, output_path=normalized, target_lufs=-16.0, target_rate=44100
    )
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
            index=0, start_ms=0.0, end_ms=5000.0, duration_ms=5000.0,
            original_text=en_long, translated_text=en_long,
        ),
        AudioSegment(
            index=1, start_ms=4000.0, end_ms=9000.0, duration_ms=5000.0,
            original_text=hi_long, translated_text=hi_long,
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
    fake_model.encode.side_effect = lambda texts, normalize_embeddings=True, batch_size=64: np.ones(
        (len(texts), 4), dtype=np.float32
    ) * 0.5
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
            index=0, start_ms=0.0, end_ms=4000.0, duration_ms=4000.0,
            original_text=text, translated_text=text,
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
    with patch("vaaniflow.audio.extractor._resolve_ffmpeg", return_value="ffmpeg"), \
         patch("vaaniflow.audio.extractor._resolve_ffprobe", return_value="ffprobe"), \
         patch("vaaniflow.audio.extractor.run_subprocess_cancellable", side_effect=_fake_subproc):
        await ext.extract(inp, output_dir=out_dir)

    assert len(seen_timeouts) == 2
    assert seen_timeouts[0] == 30.0
    assert seen_timeouts[1] == 5400.0  # 3600s * 1.5
