"""
ChatterboxTTSProvider — MIT-licensed zero-shot voice cloning for English and Hindi
via ResembleAI/chatterbox (24 kHz WAV output with built-in PerTh audio watermarking,
gated behind explicit speaker consent).
"""

from __future__ import annotations

import asyncio
import io
import wave
from pathlib import Path
from typing import Any

import numpy as np
import structlog

from vaaniflow.config import Settings, settings
from vaaniflow.exceptions import TTSError
from vaaniflow.models_manager import ModelManager
from vaaniflow.providers.tts.base import BaseTTSProvider, TTSSynthesisRequest, TTSSynthesisResponse
from vaaniflow.runtime.hardware_profile import HardwareProfiler

log = structlog.get_logger(__name__)

CHATTERBOX_SUPPORTED_LANGUAGES = frozenset({"en", "hi"})


def _float_pcm_to_wav(samples: np.ndarray, sample_rate: int = 24000) -> bytes:
    arr = np.asarray(samples, dtype=np.float32).ravel()
    pcm = np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class ChatterboxTTSProvider(BaseTTSProvider):
    """Zero-shot EN/HI voice cloning TTS backed by ResembleAI/chatterbox (MIT)."""

    provider_name = "chatterbox"
    MANIFEST_MODEL_ID = "chatterbox"
    SAMPLE_RATE = 24000
    WATERMARK_BACKEND = "perth"

    def __init__(
        self,
        *,
        model_manager: ModelManager | None = None,
        hardware_profile: Any | None = None,
        app_settings: Settings | None = None,
    ) -> None:
        self._settings = app_settings or settings
        self._model_manager = model_manager or ModelManager(
            manifest_path=self._settings.model_manifest_path,
            models_dir=self._settings.models_dir,
            offline_mode=bool(self._settings.offline_mode),
        )
        self._hardware_profile = hardware_profile
        self._model: Any = None
        self._load_lock = asyncio.Lock()

    def supports_language(self, language_code: str) -> bool:
        return str(language_code).strip().lower() in CHATTERBOX_SUPPORTED_LANGUAGES

    def unload(self) -> None:
        self._model = None

    def _is_gpu_available(self) -> bool:
        profile = self._hardware_profile
        if profile is not None:
            return str(getattr(profile, "gpu_backend", "cpu")) != "cpu"
        detected = HardwareProfiler.detect(override_tier=self._settings.hardware_tier)
        return str(detected.gpu_backend) != "cpu"

    def _load_model_sync(self) -> Any:
        if self._model is not None:
            return self._model
        model_dir = self._model_manager.resolve_verified_path(
            self.MANIFEST_MODEL_ID,
            offline_mode=bool(self._settings.offline_mode),
        )
        try:
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS

            device = "cuda" if self._is_gpu_available() else "cpu"
            self._model = ChatterboxMultilingualTTS.from_local(str(model_dir), device=device)
            log.info(
                "chatterbox_loaded",
                path=str(model_dir),
                device=device,
                watermark=self.WATERMARK_BACKEND,
            )
            return self._model
        except Exception as err:
            raise TTSError(f"Failed to load Chatterbox model from {model_dir}: {err}") from err

    async def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        async with self._load_lock:
            if self._model is None:
                return await asyncio.to_thread(self._load_model_sync)
            return self._model

    async def synthesize(self, request: TTSSynthesisRequest) -> TTSSynthesisResponse:
        if not request.clone_consent_attested:
            raise TTSError(
                "Chatterbox voice cloning requires explicit clone_consent_attested=True"
            )
        lang = str(request.language).strip().lower()
        if not self.supports_language(lang):
            raise TTSError(f"Chatterbox does not support language '{lang}'")
        if not request.reference_audio_path:
            raise TTSError("Chatterbox voice cloning requires reference_audio_path")
        ref_path = Path(request.reference_audio_path)
        if not ref_path.exists():
            raise TTSError(f"Chatterbox reference audio file not found: {ref_path}")

        if not self._is_gpu_available() and not self._settings.allow_cpu_voice_cloning:
            raise TTSError(
                "Chatterbox zero-shot cloning requires a Tier 2/3 GPU (set ALLOW_CPU_VOICE_CLONING=true to override)"
            )

        model = await self._ensure_model()
        wav_bytes, duration_ms = await asyncio.to_thread(
            self._infer_sync,
            model,
            request.text,
            lang,
            str(ref_path),
        )
        return TTSSynthesisResponse(
            audio_bytes=wav_bytes,
            duration_ms=duration_ms,
            provider=self.provider_name,
        )

    def _infer_sync(
        self,
        model: Any,
        text: str,
        language: str,
        ref_audio_path: str,
    ) -> tuple[bytes, float]:
        wav = model.generate(text, language_id=language, audio_prompt_path=ref_audio_path)
        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().numpy()
        arr = np.asarray(wav, dtype=np.float32).ravel()
        if arr.size == 0:
            raise TTSError("Chatterbox returned empty audio")
        sample_rate = int(getattr(model, "sr", self.SAMPLE_RATE))
        wav_bytes = _float_pcm_to_wav(arr, sample_rate)
        duration_ms = (arr.size / float(sample_rate)) * 1000.0
        return wav_bytes, duration_ms

    async def health_check(self) -> bool:
        try:
            self._model_manager.resolve_verified_path(
                self.MANIFEST_MODEL_ID,
                offline_mode=bool(self._settings.offline_mode),
            )
            return self._is_gpu_available() or bool(self._settings.allow_cpu_voice_cloning)
        except Exception:
            return False
