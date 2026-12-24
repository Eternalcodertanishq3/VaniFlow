"""
Indic-Parler-TTS local offline provider (Apache-2.0, ai4bharat/indic-parler-tts).
Covers English and all 10 target Indian languages with natural-language prosody prompting.
"""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import Any, Callable

import numpy as np
import structlog
from scipy.io import wavfile

from vaaniflow.config import Settings, apply_offline_env_guards, settings
from vaaniflow.exceptions import ConfigurationError, TTSError
from vaaniflow.models_manager import ModelManager
from vaaniflow.providers.tts.base import BaseTTSProvider, TTSSynthesisRequest, TTSSynthesisResponse

log = structlog.get_logger(__name__)

INDIC_PARLER_MODEL_ID = "indic-parler-tts"
INDIC_PARLER_REPO_ID = "ai4bharat/indic-parler-tts"
INDIC_PARLER_DEFAULT_SAMPLE_RATE = 24000

INDIC_PARLER_SUPPORTED_LANGUAGES: frozenset[str] = frozenset(
    {"en", "hi", "bn", "te", "mr", "ta", "gu", "kn", "ml", "pa", "or"}
)

# Curated commercial-safe speakers per language (male, female)
INDIC_PARLER_SPEAKERS: dict[str, tuple[str, str]] = {
    "en": ("Thoma", "Mary"),
    "hi": ("Rohit", "Divya"),
    "bn": ("Arjun", "Aditi"),
    "te": ("Prakash", "Lalitha"),
    "mr": ("Sanjay", "Sunita"),
    "ta": ("Jaya", "Kani"),
    "gu": ("Yash", "Neha"),
    "kn": ("Suresh", "Anu"),
    "ml": ("Harish", "Anjali"),
    "pa": ("Gurpreet", "Simran"),
    "or": ("Manas", "Debjani"),
}

# Known catalog voice_id -> speaker display name
INDIC_PARLER_VOICE_ALIASES: dict[str, str] = {
    speaker.lower(): speaker for pair in INDIC_PARLER_SPEAKERS.values() for speaker in pair
}
for _lang, (_male, _female) in INDIC_PARLER_SPEAKERS.items():
    INDIC_PARLER_VOICE_ALIASES[f"indic_parler_{_lang}_male"] = _male
    INDIC_PARLER_VOICE_ALIASES[f"indic_parler_{_lang}_female"] = _female
    INDIC_PARLER_VOICE_ALIASES[f"indic_parler_{_male.lower()}"] = _male
    INDIC_PARLER_VOICE_ALIASES[f"indic_parler_{_female.lower()}"] = _female
    INDIC_PARLER_VOICE_ALIASES[f"indic_parler_{_lang}_{_male.lower()}"] = _male
    INDIC_PARLER_VOICE_ALIASES[f"indic_parler_{_lang}_{_female.lower()}"] = _female


def _resolve_speaker(language: str, voice_id: str | None) -> str:
    if voice_id:
        cleaned = voice_id.strip().lower()
        if cleaned in INDIC_PARLER_VOICE_ALIASES:
            return INDIC_PARLER_VOICE_ALIASES[cleaned]
        if cleaned:
            return voice_id.strip().replace("_", " ").title()
    return INDIC_PARLER_SPEAKERS.get(language, ("Rohit", "Divya"))[0]


def build_parler_prompt(request: TTSSynthesisRequest) -> str:
    """Map TTSSynthesisRequest prosody controls into a natural-language Parler-TTS description."""
    speaker = _resolve_speaker(request.language, request.voice_id)

    if request.speaking_rate < 0.85:
        pace_desc = "slowly"
    elif request.speaking_rate > 1.15:
        pace_desc = "quickly"
    else:
        pace_desc = "at a normal pace"

    if request.pitch > 0.25:
        pitch_desc = "with a slightly high-pitched voice"
    elif request.pitch < -0.25:
        pitch_desc = "with a slightly low-pitched voice"
    else:
        pitch_desc = "with a balanced natural pitch"

    if request.stability >= 0.7:
        expr_desc = "monotone, calm, and very clear with no background noise"
    elif request.stability <= 0.35:
        expr_desc = "very expressive and animated, very clear with no background noise"
    else:
        expr_desc = "moderately expressive and natural, very clear with no background noise"

    return f"{speaker} speaks {pace_desc} {pitch_desc}, delivering speech that is {expr_desc}."


def encode_pcm16_wav(waveform: np.ndarray, sample_rate: int = INDIC_PARLER_DEFAULT_SAMPLE_RATE) -> tuple[bytes, float]:
    """Encode a 1D float32/int16 numpy waveform into valid 16-bit PCM WAV bytes and exact duration_ms."""
    arr = np.asarray(waveform).squeeze()
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if arr.size == 0:
        raise TTSError("TTS synthesizer produced an empty waveform")

    if np.issubdtype(arr.dtype, np.floating):
        clipped = np.clip(arr.astype(np.float32, copy=False), -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype(np.int16)
    elif np.issubdtype(arr.dtype, np.integer):
        pcm16 = arr.astype(np.int16, copy=False)
    else:
        raise TTSError(f"Unsupported waveform dtype: {arr.dtype}")

    buf = io.BytesIO()
    wavfile.write(buf, int(sample_rate), pcm16)
    wav_bytes = buf.getvalue()
    duration_ms = (float(pcm16.shape[0]) / float(sample_rate)) * 1000.0
    return wav_bytes, duration_ms


class IndicParlerTTSProvider(BaseTTSProvider):
    """
    Commercial-safe (Apache-2.0) local offline TTS via ai4bharat/indic-parler-tts.
    """

    provider_name = "indic_parler"

    def __init__(
        self,
        *,
        model_manager: ModelManager | None = None,
        app_settings: Settings | None = None,
        device: str | None = None,
        model_loader: Callable[[Path, bool], Any] | None = None,
        synthesizer_fn: Callable[[Any, str, str, TTSSynthesisRequest], tuple[np.ndarray, int]] | None = None,
    ) -> None:
        self._app_settings = app_settings
        cfg = self._active_settings()
        self._model_manager = model_manager or ModelManager(
            manifest_path=cfg.model_manifest_path,
            models_dir=cfg.models_dir,
            cache_dir=cfg.model_cache_dir.strip() or None,
            offline_mode=bool(cfg.offline_mode),
        )
        self._device = device
        self._model_loader = model_loader
        self._synthesizer_fn = synthesizer_fn
        self._load_lock = asyncio.Lock()
        self._loaded_bundle: Any = None

    def _active_settings(self) -> Settings:
        return self._app_settings if self._app_settings is not None else settings

    def _is_offline(self) -> bool:
        return bool(self._active_settings().offline_mode)

    def supports_language(self, language_code: str) -> bool:
        return language_code in INDIC_PARLER_SUPPORTED_LANGUAGES

    def _resolve_device(self) -> str:
        if self._device:
            return self._device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    def _resolve_local_model_path(self) -> Path:
        offline = self._is_offline()
        if offline:
            apply_offline_env_guards(self._active_settings())
        try:
            return self._model_manager.resolve_verified_path(INDIC_PARLER_MODEL_ID, offline_mode=offline)
        except ConfigurationError as exc:
            if offline or self._model_loader is None:
                raise TTSError(f"Indic-Parler-TTS local model unavailable: {exc}") from exc
            return self._model_manager.resolve_model_dir(INDIC_PARLER_MODEL_ID)

    def _load_model_sync(self) -> Any:
        offline = self._is_offline()
        if offline:
            apply_offline_env_guards(self._active_settings())

        model_dir = self._resolve_local_model_path()

        if self._model_loader is not None:
            return self._model_loader(model_dir, offline)

        if not model_dir.exists():
            raise TTSError(
                f"Indic-Parler-TTS weights not found at {model_dir}. "
                f"Run 'vaaniflow models pull --model {INDIC_PARLER_MODEL_ID}'."
            )

        try:
            import torch
            from parler_tts import ParlerTTSForConditionalGeneration  # type: ignore[import-not-found]
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise TTSError(
                f"parler_tts/transformers/torch dependency missing for IndicParlerTTSProvider: {exc}"
            ) from exc

        device = self._resolve_device()
        model = ParlerTTSForConditionalGeneration.from_pretrained(str(model_dir), local_files_only=True).to(device)
        # Manifest-verified local directory loaded strictly offline (local_files_only=True).
        tokenizer = AutoTokenizer.from_pretrained(  # nosec B615
            str(model_dir), local_files_only=True
        )
        desc_tokenizer = AutoTokenizer.from_pretrained(  # nosec B615
            getattr(model.config.text_encoder, "_name_or_path", str(model_dir)),
            local_files_only=True,
        )
        sample_rate = int(getattr(model.config, "sampling_rate", INDIC_PARLER_DEFAULT_SAMPLE_RATE))
        return {
            "model": model,
            "tokenizer": tokenizer,
            "desc_tokenizer": desc_tokenizer,
            "device": device,
            "sample_rate": sample_rate,
            "torch": torch,
        }

    async def _ensure_loaded(self) -> Any:
        if self._loaded_bundle is not None:
            return self._loaded_bundle
        async with self._load_lock:
            if self._loaded_bundle is None:
                self._loaded_bundle = await asyncio.to_thread(self._load_model_sync)
                log.info("indic_parler_model_loaded", offline=self._is_offline())
        return self._loaded_bundle

    def _synthesize_sync(self, bundle: Any, request: TTSSynthesisRequest, prompt: str) -> tuple[bytes, float]:
        if self._synthesizer_fn is not None:
            waveform, sr = self._synthesizer_fn(bundle, request.text, prompt, request)
            return encode_pcm16_wav(waveform, sr)

        if callable(bundle) and not isinstance(bundle, dict):
            waveform, sr = bundle(request.text, prompt, request)
            return encode_pcm16_wav(waveform, sr)

        torch = bundle["torch"]
        model = bundle["model"]
        tokenizer = bundle["tokenizer"]
        desc_tokenizer = bundle["desc_tokenizer"]
        device = bundle["device"]
        sample_rate = int(bundle.get("sample_rate", INDIC_PARLER_DEFAULT_SAMPLE_RATE))

        input_ids = desc_tokenizer(prompt, return_tensors="pt").to(device)
        prompt_ids = tokenizer(request.text, return_tensors="pt").to(device)

        with torch.no_grad():
            generation = model.generate(
                input_ids=input_ids.input_ids,
                attention_mask=input_ids.attention_mask,
                prompt_input_ids=prompt_ids.input_ids,
                prompt_attention_mask=prompt_ids.attention_mask,
            )
        audio_arr = generation.cpu().numpy().squeeze().astype(np.float32)
        return encode_pcm16_wav(audio_arr, sample_rate)

    async def synthesize(self, request: TTSSynthesisRequest) -> TTSSynthesisResponse:
        if not self.supports_language(request.language):
            raise TTSError(f"IndicParlerTTSProvider does not support language {request.language!r}")
        if not request.text or not request.text.strip():
            raise TTSError("Cannot synthesize empty text")

        prompt = build_parler_prompt(request)
        try:
            bundle = await self._ensure_loaded()
            wav_bytes, duration_ms = await asyncio.to_thread(self._synthesize_sync, bundle, request, prompt)
            return TTSSynthesisResponse(
                audio_bytes=wav_bytes,
                duration_ms=duration_ms,
                provider=self.provider_name,
            )
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(f"IndicParler synthesis failed: {exc}") from exc

    async def health_check(self) -> bool:
        try:
            await asyncio.to_thread(self._resolve_local_model_path)
            return True
        except Exception:
            return False
