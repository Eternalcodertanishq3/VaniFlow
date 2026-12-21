"""
IndicConformer-600M local ONNX transcription provider.
MIT-licensed ai4bharat/indic-conformer-600m-multilingual covering 10 target Indian languages
including Odia ('or') — zero NeMo, zero librosa, strictly offline-capable.
"""

from __future__ import annotations

import asyncio
import json
import math
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import structlog
from scipy import signal

from vaaniflow.audio.extractor import AudioExtractor
from vaaniflow.config import Settings, settings
from vaaniflow.exceptions import ConfigurationError, TranscriptionError
from vaaniflow.models import AudioSegment, TranscriptionProvider, TranscriptionResult
from vaaniflow.models_manager import ModelManager
from vaaniflow.providers.transcription.base import BaseTranscriptionProvider
from vaaniflow.runtime.hardware_profile import HardwareProfile, HardwareProfiler

log = structlog.get_logger(__name__)

INDIC_CONFORMER_MODEL_ID = "indic-conformer-600m"
INDIC_CONFORMER_SAMPLE_RATE = 16000
INDIC_CONFORMER_N_MELS = 80
INDIC_CONFORMER_N_FFT = 512
INDIC_CONFORMER_WIN_LENGTH = 400
INDIC_CONFORMER_HOP_LENGTH = 160

INDIC_CONFORMER_SUPPORTED_LANGUAGES: set[str] = {
    "hi",
    "bn",
    "te",
    "mr",
    "ta",
    "gu",
    "kn",
    "ml",
    "pa",
    "or",
}


@dataclass
class IndicConformerSessions:
    """Loaded ONNX Runtime sessions and vocabulary state for IndicConformer-600M."""

    model_dir: Path
    encoder: Any
    ctc_decoder: Any | None = None
    joint_enc: Any | None = None
    joint_post_nets: dict[str, Any] = field(default_factory=dict)
    vocab_by_lang: dict[str, list[str]] = field(default_factory=dict)
    default_vocab: list[str] = field(default_factory=list)
    blank_id: int = 0


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def _build_mel_filterbank(
    sample_rate: int = INDIC_CONFORMER_SAMPLE_RATE,
    n_fft: int = INDIC_CONFORMER_N_FFT,
    n_mels: int = INDIC_CONFORMER_N_MELS,
    f_min: float = 0.0,
    f_max: float | None = None,
) -> np.ndarray:
    """Construct a triangular mel filterbank matrix (n_mels, n_fft // 2 + 1) without librosa."""
    nyquist = sample_rate / 2.0
    upper = nyquist if f_max is None else min(f_max, nyquist)
    mel_points = np.linspace(_hz_to_mel(f_min), _hz_to_mel(upper), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(np.int64)

    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left = int(bins[m - 1])
        f_center = int(bins[m])
        f_right = int(bins[m + 1])

        if f_center > f_left:
            for k in range(max(0, f_left), min(n_freqs, f_center)):
                fb[m - 1, k] = (k - f_left) / float(f_center - f_left)
        if f_right > f_center:
            for k in range(max(0, f_center), min(n_freqs, f_right)):
                fb[m - 1, k] = (f_right - k) / float(f_right - f_center)
    return fb


_DEFAULT_MEL_FILTERBANK = _build_mel_filterbank()


def extract_log_mel_features(
    waveform: np.ndarray,
    sample_rate: int = INDIC_CONFORMER_SAMPLE_RATE,
) -> np.ndarray:
    """
    Compute normalized 80-band log-mel spectrogram (1, 80, T) using NumPy + SciPy only.
    """
    if waveform.size == 0:
        return np.zeros((1, INDIC_CONFORMER_N_MELS, 1), dtype=np.float32)

    audio = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if audio.size < INDIC_CONFORMER_WIN_LENGTH:
        audio = np.pad(audio, (0, INDIC_CONFORMER_WIN_LENGTH - audio.size))

    # Pre-emphasis filter
    emphasized = np.empty_like(audio)
    emphasized[0] = audio[0]
    emphasized[1:] = audio[1:] - 0.97 * audio[:-1]

    _, _, zxx = signal.stft(
        emphasized,
        fs=sample_rate,
        window="hann",
        nperseg=INDIC_CONFORMER_WIN_LENGTH,
        noverlap=INDIC_CONFORMER_WIN_LENGTH - INDIC_CONFORMER_HOP_LENGTH,
        nfft=INDIC_CONFORMER_N_FFT,
        boundary=None,
        padded=False,
    )
    power_spec = (np.abs(zxx) ** 2).astype(np.float32)
    mel_fb = (
        _DEFAULT_MEL_FILTERBANK
        if sample_rate == INDIC_CONFORMER_SAMPLE_RATE
        else _build_mel_filterbank(sample_rate=sample_rate)
    )
    mel_spec = np.matmul(mel_fb, power_spec)
    log_mel = np.log(np.maximum(mel_spec, 1e-10)).astype(np.float32)

    mean = np.mean(log_mel, axis=-1, keepdims=True)
    std = np.std(log_mel, axis=-1, keepdims=True)
    norm_mel = (log_mel - mean) / np.maximum(std, 1e-5)
    return norm_mel[np.newaxis, :, :]


def _load_waveform_16k_mono(audio_path: Path) -> tuple[np.ndarray, int]:
    """Load audio file into float32 mono 16 kHz NumPy array without librosa."""
    samples: np.ndarray | None = None
    src_sr: int = INDIC_CONFORMER_SAMPLE_RATE

    try:
        import soundfile as sf  # type: ignore[import-not-found]

        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        samples = np.asarray(data, dtype=np.float32)
        src_sr = int(sr)
    except Exception:
        pass

    if samples is None:
        if audio_path.suffix.lower() == ".wav":
            try:
                with wave.open(str(audio_path), "rb") as wf:
                    channels = wf.getnchannels()
                    sampwidth = wf.getsampwidth()
                    src_sr = wf.getframerate()
                    raw = wf.readframes(wf.getnframes())
                if sampwidth == 2:
                    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                elif sampwidth == 4:
                    arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
                elif sampwidth == 1:
                    arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
                else:
                    raise TranscriptionError(f"Unsupported WAV sample width: {sampwidth}")
                if channels > 1:
                    arr = arr.reshape(-1, channels).mean(axis=1)
                samples = arr
            except TranscriptionError:
                raise
            except Exception as exc:
                raise TranscriptionError(f"Failed to read WAV file {audio_path}: {exc}") from exc
        else:
            raise TranscriptionError(
                f"Cannot decode audio format '{audio_path.suffix}' without soundfile"
            )

    if samples.ndim > 1:
        samples = samples.mean(axis=1).astype(np.float32)

    if src_sr != INDIC_CONFORMER_SAMPLE_RATE and samples.size > 0:
        divisor = math.gcd(src_sr, INDIC_CONFORMER_SAMPLE_RATE)
        up = INDIC_CONFORMER_SAMPLE_RATE // divisor
        down = src_sr // divisor
        samples = signal.resample_poly(samples, up, down).astype(np.float32)
        src_sr = INDIC_CONFORMER_SAMPLE_RATE

    return samples, src_sr


def chunk_speech_by_energy(
    waveform: np.ndarray,
    sample_rate: int = INDIC_CONFORMER_SAMPLE_RATE,
    max_chunk_seconds: float = 30.0,
    min_silence_ms: int = 400,
    speech_pad_ms: int = 150,
    energy_floor: float = 1e-4,
) -> list[tuple[int, int]]:
    """
    Detect active speech spans via frame RMS energy and split into <= max_chunk_seconds chunks.
    Returns list of (start_sample, end_sample).
    """
    total_samples = int(waveform.size)
    if total_samples == 0:
        return []

    win_samples = max(1, int(0.025 * sample_rate))
    hop_samples = max(1, int(0.010 * sample_rate))

    if total_samples <= win_samples:
        rms_val = float(np.sqrt(np.mean(waveform**2)))
        if rms_val < energy_floor:
            return []
        return [(0, total_samples)]

    n_frames = 1 + (total_samples - win_samples) // hop_samples
    frames = np.lib.stride_tricks.sliding_window_view(waveform, win_samples)[::hop_samples][
        :n_frames
    ]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))

    peak_rms = float(np.percentile(rms, 95)) if rms.size else 0.0
    if peak_rms < energy_floor:
        return []

    threshold = max(energy_floor, peak_rms * 0.1)
    active = rms >= threshold

    # Bridge short silent gaps
    min_silence_frames = max(1, int((min_silence_ms / 1000.0) * sample_rate / hop_samples))
    if np.any(active):
        idx = np.flatnonzero(active)
        for i in range(len(idx) - 1):
            if idx[i + 1] - idx[i] - 1 <= min_silence_frames:
                active[idx[i] : idx[i + 1] + 1] = True

    pad_samples = int((speech_pad_ms / 1000.0) * sample_rate)
    max_chunk_samples = max(hop_samples, int(max_chunk_seconds * sample_rate))

    # Extract contiguous active regions
    raw_spans: list[tuple[int, int]] = []
    in_speech = False
    seg_start_frame = 0
    for frame_idx, is_act in enumerate(active):
        if is_act and not in_speech:
            in_speech = True
            seg_start_frame = frame_idx
        elif not is_act and in_speech:
            in_speech = False
            s = max(0, seg_start_frame * hop_samples - pad_samples)
            e = min(total_samples, frame_idx * hop_samples + win_samples + pad_samples)
            raw_spans.append((s, e))
    if in_speech:
        s = max(0, seg_start_frame * hop_samples - pad_samples)
        raw_spans.append((s, total_samples))

    # Merge overlapping spans after padding
    merged: list[tuple[int, int]] = []
    for s, e in raw_spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    # Enforce <= max_chunk_seconds by splitting long spans at lowest-energy frame
    bounded: list[tuple[int, int]] = []
    for s, e in merged:
        cur = s
        while e - cur > max_chunk_samples:
            search_lo = cur + int(0.5 * max_chunk_samples)
            search_hi = cur + max_chunk_samples
            f_lo = max(0, search_lo // hop_samples)
            f_hi = min(len(rms) - 1, search_hi // hop_samples)
            if f_hi > f_lo:
                min_f = f_lo + int(np.argmin(rms[f_lo : f_hi + 1]))
                split_pt = min(e, max(cur + hop_samples, min_f * hop_samples))
            else:
                split_pt = cur + max_chunk_samples
            bounded.append((cur, split_pt))
            cur = split_pt
        if cur < e:
            bounded.append((cur, e))

    return bounded


class IndicConformerProvider(BaseTranscriptionProvider):
    """
    AI4Bharat IndicConformer-600M multilingual ONNX transcription provider.
    Supports all 10 Indian languages including Odia ('or') offline.
    """

    provider_name = "indic_conformer"

    def __init__(
        self,
        model_manager: ModelManager | None = None,
        hardware_profile: HardwareProfile | None = None,
        app_settings: Settings | None = None,
        device: str | None = None,
        session_factory: Callable[[Path, list[str]], Any] | None = None,
        vocab_by_lang: dict[str, list[str]] | None = None,
        max_chunk_seconds: float = 30.0,
    ) -> None:
        self._model_manager = model_manager
        self._hardware_profile = hardware_profile
        self._app_settings = app_settings
        self._explicit_device = device
        self._session_factory = session_factory
        self._explicit_vocab_by_lang = vocab_by_lang or {}
        self._max_chunk_seconds = float(max_chunk_seconds)
        self._sessions: IndicConformerSessions | None = None
        self._model_lock = asyncio.Lock()
        self._audio_extractor = AudioExtractor()

    @property
    def _cfg(self) -> Settings:
        return self._app_settings if self._app_settings is not None else settings

    def _get_hardware_profile(self) -> HardwareProfile:
        if self._hardware_profile is None:
            cfg = self._cfg
            self._hardware_profile = HardwareProfiler.detect(
                override_tier=cfg.hardware_tier,
                vram_budget_override_gb=cfg.vram_budget_gb,
            )
        return self._hardware_profile

    def _resolve_ort_providers(self) -> list[str]:
        profile = self._get_hardware_profile()
        device = self._explicit_device or (
            "cuda" if profile.gpu_backend == "cuda" else "cpu"
        )
        if device == "cuda":
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def _create_onnx_session(self, onnx_path: Path, ort_providers: list[str]) -> Any:
        if self._session_factory is not None:
            return self._session_factory(onnx_path, ort_providers)
        import onnxruntime as ort

        return ort.InferenceSession(str(onnx_path), providers=ort_providers)

    @staticmethod
    def _load_vocabularies(model_dir: Path) -> tuple[dict[str, list[str]], list[str]]:
        """Load optional per-language or shared vocabulary files from model_dir."""
        vocab_by_lang: dict[str, list[str]] = {}
        default_vocab: list[str] = []

        for candidate in (model_dir / "assets" / "vocab.json", model_dir / "vocab.json"):
            if candidate.is_file():
                try:
                    raw = json.loads(candidate.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        for key, val in raw.items():
                            if isinstance(val, list):
                                vocab_by_lang[str(key)] = [str(t) for t in val]
                    elif isinstance(raw, list):
                        default_vocab = [str(t) for t in raw]
                except Exception as exc:
                    log.warning("indic_conformer_vocab_parse_failed", path=str(candidate), error=str(exc))

        for lang in INDIC_CONFORMER_SUPPORTED_LANGUAGES:
            tok_file = model_dir / "assets" / f"tokens_{lang}.txt"
            if tok_file.is_file():
                lines = tok_file.read_text(encoding="utf-8").splitlines()
                vocab_by_lang[lang] = [line.split(" ", 1)[0] for line in lines if line != ""]

        return vocab_by_lang, default_vocab

    def _load_model(self) -> IndicConformerSessions:
        """Synchronously verify manifest path and initialize ONNX sessions (test seam)."""
        cfg = self._cfg
        offline_mode = bool(cfg.offline_mode)
        mgr = self._model_manager or ModelManager(
            manifest_path=cfg.model_manifest_path,
            models_dir=cfg.models_dir,
            offline_mode=offline_mode,
        )

        try:
            model_dir = mgr.resolve_verified_path(
                INDIC_CONFORMER_MODEL_ID, offline_mode=offline_mode
            )
        except ConfigurationError as exc:
            raise TranscriptionError(
                f"IndicConformer model '{INDIC_CONFORMER_MODEL_ID}' is unavailable or failed "
                f"SHA-256 verification: {exc}"
            ) from exc

        encoder_path = model_dir / "assets" / "encoder.onnx"
        ctc_path = model_dir / "assets" / "ctc_decoder.onnx"
        joint_enc_path = model_dir / "assets" / "joint_enc.onnx"

        if not encoder_path.is_file():
            raise TranscriptionError(f"Missing IndicConformer encoder ONNX: {encoder_path}")
        if not ctc_path.is_file() and not joint_enc_path.is_file():
            raise TranscriptionError(
                f"Missing IndicConformer decoder ONNX ({ctc_path} or {joint_enc_path})"
            )

        ort_providers = self._resolve_ort_providers()
        try:
            encoder = self._create_onnx_session(encoder_path, ort_providers)
            ctc_decoder = (
                self._create_onnx_session(ctc_path, ort_providers) if ctc_path.is_file() else None
            )
            joint_enc = (
                self._create_onnx_session(joint_enc_path, ort_providers)
                if joint_enc_path.is_file()
                else None
            )
        except Exception as exc:
            raise TranscriptionError(f"Failed to load IndicConformer ONNX session: {exc}") from exc

        loaded_vocab_by_lang, default_vocab = self._load_vocabularies(model_dir)
        merged_vocab_by_lang = {**loaded_vocab_by_lang, **self._explicit_vocab_by_lang}

        log.info(
            "indic_conformer_loaded",
            model_dir=str(model_dir),
            has_ctc=ctc_decoder is not None,
            has_joint=joint_enc is not None,
            offline_mode=offline_mode,
        )
        return IndicConformerSessions(
            model_dir=model_dir,
            encoder=encoder,
            ctc_decoder=ctc_decoder,
            joint_enc=joint_enc,
            vocab_by_lang=merged_vocab_by_lang,
            default_vocab=default_vocab,
        )

    async def _get_sessions(self) -> IndicConformerSessions:
        """Lazy-load ONNX sessions guarded by asyncio.Lock off the event loop."""
        if self._sessions is not None:
            return self._sessions
        async with self._model_lock:
            if self._sessions is not None:
                return self._sessions
            self._sessions = await asyncio.to_thread(self._load_model)
            return self._sessions

    def supports_language(self, language_code: str) -> bool:
        normalized = (
            language_code.value if hasattr(language_code, "value") else str(language_code)
        ).strip().lower()
        return normalized in INDIC_CONFORMER_SUPPORTED_LANGUAGES

    @staticmethod
    def _run_encoder(encoder: Any, features: np.ndarray) -> np.ndarray:
        """Execute encoder ONNX session with adaptive input names."""
        time_steps = np.array([features.shape[-1]], dtype=np.int64)
        feed: dict[str, Any] = {}
        if hasattr(encoder, "get_inputs"):
            inputs = encoder.get_inputs()
            if len(inputs) >= 1:
                feed[inputs[0].name] = features
            if len(inputs) >= 2:
                feed[inputs[1].name] = time_steps
        if not feed:
            feed = {"audio_signal": features, "length": time_steps}
        outputs = encoder.run(None, feed)
        return np.asarray(outputs[0], dtype=np.float32)

    def _run_decoder_logits(
        self,
        sessions: IndicConformerSessions,
        enc_out: np.ndarray,
        lang: str,
    ) -> np.ndarray:
        """Execute CTC decoder (or joint_enc + joint_post_net_{lang}) returning (T_enc, V)."""
        if sessions.ctc_decoder is not None:
            dec = sessions.ctc_decoder
            feed: dict[str, Any] = {}
            if hasattr(dec, "get_inputs"):
                inputs = dec.get_inputs()
                if inputs:
                    feed[inputs[0].name] = enc_out
            if not feed:
                feed = {"encoder_output": enc_out}
            logits = np.asarray(dec.run(None, feed)[0], dtype=np.float32)
        elif sessions.joint_enc is not None:
            j_enc = sessions.joint_enc
            feed = {}
            if hasattr(j_enc, "get_inputs"):
                inputs = j_enc.get_inputs()
                if inputs:
                    feed[inputs[0].name] = enc_out
            if not feed:
                feed = {"encoder_outputs": enc_out}
            joint_hidden = np.asarray(j_enc.run(None, feed)[0], dtype=np.float32)

            post_net = sessions.joint_post_nets.get(lang)
            if post_net is None:
                post_path = sessions.model_dir / "assets" / f"joint_post_net_{lang}.onnx"
                if post_path.is_file():
                    post_net = self._create_onnx_session(
                        post_path, self._resolve_ort_providers()
                    )
                    sessions.joint_post_nets[lang] = post_net

            if post_net is not None:
                p_feed: dict[str, Any] = {}
                if hasattr(post_net, "get_inputs"):
                    p_inputs = post_net.get_inputs()
                    if p_inputs:
                        p_feed[p_inputs[0].name] = joint_hidden
                if not p_feed:
                    p_feed = {"joint_output": joint_hidden}
                logits = np.asarray(post_net.run(None, p_feed)[0], dtype=np.float32)
            else:
                logits = joint_hidden
        else:
            raise TranscriptionError("IndicConformer has neither ctc_decoder nor joint_enc loaded")

        if logits.ndim == 3:
            logits = logits[0]
        return logits

    @staticmethod
    def _ctc_greedy_decode(
        logits: np.ndarray,
        vocab: list[str],
        blank_id: int = 0,
    ) -> str:
        """Collapse consecutive repeats and remove CTC blank tokens."""
        if logits.size == 0:
            return ""
        if logits.ndim == 1:
            token_ids = [int(x) for x in logits]
        else:
            token_ids = [int(x) for x in np.argmax(logits, axis=-1)]

        collapsed: list[int] = []
        prev: int | None = None
        for tid in token_ids:
            if tid != prev and tid != blank_id:
                collapsed.append(tid)
            prev = tid

        if not collapsed:
            return ""

        pieces: list[str] = []
        for tid in collapsed:
            if 0 <= tid < len(vocab):
                tok = vocab[tid]
                if tok in {"<blk>", "<pad>", "<s>", "</s>", "<unk>"}:
                    continue
                pieces.append(tok)
            else:
                pieces.append(f"<{tid}>")

        text = "".join(pieces).replace("\u2581", " ").strip()
        return " ".join(text.split())

    def _transcribe_sync(
        self,
        sessions: IndicConformerSessions,
        audio_path: Path,
        source_lang: str,
    ) -> tuple[list[AudioSegment], float]:
        """Run audio load, energy VAD chunking, log-mel extraction, and ONNX CTC decode."""
        waveform, sr = _load_waveform_16k_mono(audio_path)
        waveform_duration_ms = (float(waveform.size) / float(sr)) * 1000.0 if sr > 0 else 0.0

        spans = chunk_speech_by_energy(
            waveform,
            sample_rate=sr,
            max_chunk_seconds=self._max_chunk_seconds,
        )
        if not spans:
            raise TranscriptionError("No speech detected in input audio/video file.")

        vocab = (
            sessions.vocab_by_lang.get(source_lang)
            or self._explicit_vocab_by_lang.get(source_lang)
            or sessions.default_vocab
        )

        segments: list[AudioSegment] = []
        for start_sample, end_sample in spans:
            chunk = waveform[start_sample:end_sample]
            features = extract_log_mel_features(chunk, sample_rate=sr)
            enc_out = self._run_encoder(sessions.encoder, features)
            logits = self._run_decoder_logits(sessions, enc_out, source_lang)
            text = self._ctc_greedy_decode(logits, vocab=vocab, blank_id=sessions.blank_id)
            if not text:
                continue

            start_ms = (float(start_sample) / float(sr)) * 1000.0
            end_ms = (float(end_sample) / float(sr)) * 1000.0
            segments.append(
                AudioSegment(
                    index=len(segments),
                    start_ms=start_ms,
                    end_ms=end_ms,
                    duration_ms=max(0.0, end_ms - start_ms),
                    original_text=text,
                )
            )

        if not segments:
            raise TranscriptionError("No speech detected in input audio/video file.")

        return segments, waveform_duration_ms

    async def transcribe(self, audio_path: Path, source_language: str) -> TranscriptionResult:
        """Transcribe Indic audio (including Odia 'or') locally via ONNX Runtime."""
        source_code = (
            source_language.value if hasattr(source_language, "value") else str(source_language)
        ).strip().lower()

        if not self.supports_language(source_code):
            raise TranscriptionError(
                f"IndicConformerProvider does not support language '{source_code}'. "
                f"Supported: {sorted(INDIC_CONFORMER_SUPPORTED_LANGUAGES)}"
            )

        if not audio_path.exists():
            raise TranscriptionError(f"Audio file not found: {audio_path}")

        try:
            sessions = await self._get_sessions()
            segments, waveform_duration_ms = await asyncio.to_thread(
                self._transcribe_sync,
                sessions,
                audio_path,
                source_code,
            )

            total_duration_ms = 0.0
            try:
                probed_ms = await self._audio_extractor.get_duration_ms(audio_path)
                if probed_ms and probed_ms > 0.0:
                    total_duration_ms = float(probed_ms)
            except Exception as probe_exc:
                log.warning(
                    "indic_conformer_duration_probe_failed",
                    audio_path=str(audio_path),
                    error=str(probe_exc),
                )

            if total_duration_ms <= 0.0:
                total_duration_ms = waveform_duration_ms or (
                    segments[-1].end_ms if segments else 0.0
                )

            log.info(
                "indic_conformer_transcription_done",
                language=source_code,
                segments=len(segments),
                total_duration_ms=total_duration_ms,
            )

            return TranscriptionResult(
                segments=segments,
                source_language=source_code,
                total_duration_ms=float(total_duration_ms),
                provider_used=TranscriptionProvider.INDIC_CONFORMER,
            )
        except TranscriptionError:
            raise
        except Exception as exc:
            raise TranscriptionError(f"IndicConformer transcription failed: {exc}") from exc

    async def health_check(self) -> bool:
        """Return True if IndicConformer ONNX sessions load cleanly offline."""
        try:
            await self._get_sessions()
            return True
        except Exception:
            return False
