"""
IndicF5TTSProvider — MIT-licensed zero-shot voice cloning for 10+ Indian languages
via ai4bharat/IndicF5 (24 kHz WAV output, gated behind explicit speaker consent).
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

INDIC_F5_SUPPORTED_LANGUAGES = frozenset({"hi", "bn", "te", "mr", "ta", "gu", "kn", "ml", "pa", "or"})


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


class IndicF5TTSProvider(BaseTTSProvider):
    """Zero-shot Indic voice cloning TTS backed by ai4bharat/IndicF5 (MIT)."""

    provider_name = "indicf5"
    MANIFEST_MODEL_ID = "indicf5"
    SAMPLE_RATE = 24000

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
        return str(language_code).strip().lower() in INDIC_F5_SUPPORTED_LANGUAGES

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
            from transformers import AutoModel

            device = "cuda" if self._is_gpu_available() else "cpu"
            # Manifest-verified local directory loaded strictly offline (local_files_only=True).
            model = AutoModel.from_pretrained(  # nosec B615
                str(model_dir),
                local_files_only=True,
                trust_remote_code=True,
            )
            if hasattr(model, "to"):
                model = model.to(device)
            self._model = model
            log.info("indicf5_loaded", path=str(model_dir), device=device)
            return self._model
        except Exception as err:
            raise TTSError(f"Failed to load IndicF5 model from {model_dir}: {err}") from err

    async def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        async with self._load_lock:
            if self._model is None:
                return await asyncio.to_thread(self._load_model_sync)
            return self._model

    async def synthesize(self, request: TTSSynthesisRequest) -> TTSSynthesisResponse:
        if not request.clone_consent_attested:
            raise TTSError("IndicF5 voice cloning requires explicit clone_consent_attested=True")
        lang = str(request.language).strip().lower()
        if not self.supports_language(lang):
            raise TTSError(f"IndicF5 does not support language '{lang}'")
        if not request.reference_audio_path:
            raise TTSError("IndicF5 voice cloning requires reference_audio_path")
        ref_path = Path(request.reference_audio_path)
        if not ref_path.exists():
            raise TTSError(f"IndicF5 reference audio file not found: {ref_path}")

        if not self._is_gpu_available() and not self._settings.allow_cpu_voice_cloning:
            raise TTSError(
                "IndicF5 zero-shot cloning requires a Tier 2/3 GPU (set ALLOW_CPU_VOICE_CLONING=true to override)"
            )

        model = await self._ensure_model()
        wav_bytes, duration_ms = await asyncio.to_thread(
            self._infer_sync,
            model,
            request.text,
            str(ref_path),
            request.reference_text or "",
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
        ref_audio_path: str,
        ref_text: str,
    ) -> tuple[bytes, float]:
        audio = model(text, ref_audio_path=ref_audio_path, ref_text=ref_text)
        arr = np.asarray(audio, dtype=np.float32).ravel()
        if arr.size == 0:
            raise TTSError("IndicF5 returned empty audio")
        # Normalize peak gently if outside [-1, 1]
        peak = float(np.max(np.abs(arr)))
        if peak > 1.0:
            arr = arr / peak
        wav_bytes = _float_pcm_to_wav(arr, self.SAMPLE_RATE)
        duration_ms = (arr.size / float(self.SAMPLE_RATE)) * 1000.0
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
