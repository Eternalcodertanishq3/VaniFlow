import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from vaaniflow.models import AudioSegment
from vaaniflow.subtitles.generator import (
    SubtitleGenerator,
    _format_srt_timestamp,
    _format_vtt_timestamp,
    escape_ffmpeg_filter_path,
)


@pytest.fixture
def segments():
    return [
        AudioSegment(
            index=0,
            start_ms=0,
            end_ms=2500,
            duration_ms=2500,
            original_text="Hello world",
            translated_text="नमस्ते दुनिया",
        ),
        AudioSegment(
            index=1,
            start_ms=2600,
            end_ms=5000,
            duration_ms=2400,
            original_text="How are you",
            translated_text="आप कैसे हैं",
        ),
    ]


def test_srt_timestamp_format():
    assert _format_srt_timestamp(0) == "00:00:00,000"
    assert _format_srt_timestamp(1500) == "00:00:01,500"
    assert _format_srt_timestamp(65000) == "00:01:05,000"


def test_vtt_timestamp_format():
    assert _format_vtt_timestamp(1500) == "00:00:01.500"


def test_generate_srt(segments, tmp_path):
    gen = SubtitleGenerator(enabled=True, output_dir=str(tmp_path))
    path = gen.generate_srt(segments, job_id="test-job", use_translated=True)
    assert path is not None and path.exists()
    content = path.read_text(encoding="utf-8")
    assert "नमस्ते दुनिया" in content
    assert "00:00:00,000 --> 00:00:02,500" in content


def test_generate_vtt(segments, tmp_path):
    gen = SubtitleGenerator(enabled=True, output_dir=str(tmp_path))
    path = gen.generate_vtt(segments, job_id="test-job")
    content = path.read_text(encoding="utf-8")
    assert content.startswith("WEBVTT")
    assert "आप कैसे हैं" in content


def test_disabled_returns_none(segments, tmp_path):
    gen = SubtitleGenerator(enabled=False, output_dir=str(tmp_path))
    assert gen.generate_srt(segments, "x") is None
    assert gen.generate_vtt(segments, "x") is None


def test_use_original_text(segments, tmp_path):
    gen = SubtitleGenerator(enabled=True, output_dir=str(tmp_path))
    path = gen.generate_srt(segments, job_id="orig-test", use_translated=False)
    content = path.read_text(encoding="utf-8")
    assert "Hello world" in content


def test_escape_ffmpeg_filter_path_escapes_all_metacharacters():
    raw = r"C:\dir name\sub'test,[1];k=v.srt"
    escaped = escape_ffmpeg_filter_path(raw)
    assert escaped == r"C\\:/dir\ name/sub\\\'test\,\[1\]\;k\=v.srt"


@pytest.mark.asyncio
async def test_burn_subtitles_mocked_command_sanitization(tmp_path):
    vid = tmp_path / "in.mp4"
    srt = tmp_path / "sub'test,[1];a=b.srt"
    out = tmp_path / "out.mp4"
    vid.write_bytes(b"mp4")
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")

    captured: dict = {}

    async def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["cwd"] = kwargs.get("cwd")
        Path(cmd[-1]).write_bytes(b"mp4-burned")
        return (0, b"", b"")

    gen = SubtitleGenerator(enabled=True, output_dir=str(tmp_path))
    with (
        patch("shutil.which", return_value="ffmpeg"),
        patch("vaaniflow.subtitles.generator.run_subprocess_cancellable", side_effect=fake_run),
    ):
        await gen.burn_subtitles(vid, srt, out)

    cmd = captured["cmd"]
    assert cmd[1] == "-nostdin"
    i_idx = cmd.index("-i")
    assert cmd[i_idx - 2 : i_idx] == ["-protocol_whitelist", "file,pipe"]
    assert captured["cwd"] == str(srt.resolve().parent)
    vf_arg = cmd[cmd.index("-vf") + 1]
    assert vf_arg == r"subtitles=sub\\\'test\,\[1\]\;a\=b.srt"


@pytest.mark.asyncio
async def test_burn_subtitles_real_ffmpeg_with_special_characters(tmp_path):
    """Real ffmpeg burn-in succeeds with quotes, commas, brackets, semicolons, and spaces in SRT filename."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg not available on PATH")

    vid = tmp_path / "input.mp4"
    srt = tmp_path / "sub'test,[1];name=1 .srt"
    out = tmp_path / "burned.mp4"

    subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:d=1",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono:d=1",
            "-shortest",
            str(vid),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
    )
    srt.write_text("1\n00:00:00,000 --> 00:00:00,800\nHello world\n\n", encoding="utf-8")

    gen = SubtitleGenerator(enabled=True, output_dir=str(tmp_path))
    result = await gen.burn_subtitles(vid, srt, out)
    assert result.exists()
    assert result.stat().st_size > 0
