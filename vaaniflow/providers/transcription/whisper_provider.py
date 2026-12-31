"""
Whisper transcription provider using faster-whisper.
Local inference — no API key needed.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any

import structlog

from vaaniflow.audio.extractor import AudioExtractor
from vaaniflow.config import Settings, resolve_whisper_model_size, settings
from vaaniflow.exceptions import ConfigurationError, TranscriptionError
from vaaniflow.models import AudioSegment, TranscriptionProvider, TranscriptionResult
from vaaniflow.models_manager import ModelManager
from vaaniflow.providers.transcription.base import BaseTranscriptionProvider
from vaaniflow.runtime.hardware_profile import HardwareProfile, HardwareProfiler

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

log = structlog.get_logger(__name__)

# faster-whisper 1.2.1 does NOT include Odia ('or') in _LANGUAGE_CODES.
WHISPER_SUPPORTED_LANGUAGES = {
    "en",
    "hi",
    "bn",
    "te",
    "mr",
    "ta",
    "gu",
    "kn",
    "ml",
    "pa",
}

_WHISPER_MANIFEST_IDS: dict[str, str] = {
    "small": "faster-whisper-small",
    "large-v3-turbo": "faster-whisper-large-v3-turbo",
}

_LANGUAGE_INITIAL_PROMPTS: dict[str, str] = {
    "en": "Transcribe clearly with proper punctuation and capitalization.",
    "hi": "देवनागरी लिपि में स्पष्ट विराम चिह्नों के साथ लिखें।",
    "bn": "বাংলা লিপিতে স্পষ্ট বিরামচিহ্ন সহ লিখুন।",
    "te": "తెలుగు లిపిలో స్పష్టమైన విరామ చిహ్నాలతో వ్రాయండి.",
    "mr": "देवनागरी लिपीत स्पष्ट विरामचिन्हांसह लिहा.",
    "ta": "தமிழ் எழுத்தில் தெளிவான நிறுத்தற்குறிகளுடன் எழுதவும்.",
    "gu": "ગુજરાતી લિપિમાં સ્પષ્ટ વિરામચિહ્નો સાથે લખો.",
    "kn": "ಕನ್ನಡ ಲಿಪಿಯಲ್ಲಿ ಸ್ಪಷ್ಟ ವಿರಾಮ ಚಿಹ್ನೆಗಳೊಂದಿಗೆ ಬರೆಯಿರಿ.",
    "ml": "മലയാളം ലിപിയിൽ വ്യക്തമായ വിരാമചിഹ്നങ്ങളോടെ എഴുതുക.",
    "pa": "ਗੁਰਮੁਖੀ ਲਿਪੀ ਵਿੱਚ ਸਪਸ਼ਟ ਵਿਸ਼ਰਾਮ ਚਿੰਨ੍ਹਾਂ ਨਾਲ ਲਿਖੋ।",
}


def _build_initial_prompt(source_language: str) -> str | None:
    """Return script/punctuation priming prompt for known languages, else None."""
    normalized = source_language.strip().lower()
    if not normalized or normalized == "auto":
        return None
    return _LANGUAGE_INITIAL_PROMPTS.get(normalized)


class WhisperProvider(BaseTranscriptionProvider):
    """
    faster-whisper local transcription provider.
    Runs inference locally — no API calls, no rate limits.
    """

    provider_name = "whisper"

    def __init__(
        self,
        model_size: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
        model_manager: ModelManager | None = None,
        hardware_profile: HardwareProfile | None = None,
        app_settings: Settings | None = None,
    ) -> None:
        self._explicit_model_size = model_size
        self._explicit_device = device
        self._explicit_compute_type = compute_type
        self._model_manager = model_manager
        self._hardware_profile = hardware_profile
        self._app_settings = app_settings
        self._model: WhisperModel | Any | None = None
        self._loaded_model_size: str | None = None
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

    def _resolve_model_params(self, source_language: str | None = None) -> tuple[str, str, str, bool]:
        """Resolve (model_size, device, compute_type, offline_mode)."""
        cfg = self._cfg
        profile = self._get_hardware_profile()

        if self._explicit_model_size is not None:
            model_size = self._explicit_model_size
        else:
            model_size = resolve_whisper_model_size(cfg, profile, source_language=source_language)

        if self._explicit_device is not None:
            device = self._explicit_device
        elif "whisper_device" in cfg.model_fields_set or cfg.whisper_device != "cpu":
            device = cfg.whisper_device
        else:
            device = "cuda" if profile.gpu_backend == "cuda" else "cpu"

        if self._explicit_compute_type is not None:
            compute_type = self._explicit_compute_type
        elif "whisper_compute_type" in cfg.model_fields_set or cfg.whisper_compute_type != "int8":
            compute_type = cfg.whisper_compute_type
        else:
            compute_type = "int8" if device == "cpu" else profile.whisper_compute_type

        return model_size, device, compute_type, bool(cfg.offline_mode)

    @staticmethod
    def _is_hf_model_cached_locally(model_size: str) -> bool:
        """Return True if Systran/faster-whisper-<model_size> exists in the local HF cache."""
        try:
            from huggingface_hub import snapshot_download

            path = snapshot_download(
                repo_id=f"Systran/faster-whisper-{model_size}",
                local_files_only=True,
            )
            return Path(path).is_dir()
        except Exception:
            return False

    def _resolve_effective_model_size(self, source_language: str | None = None) -> tuple[str, str, str, bool]:
        """Resolve model params, falling back to tier default if an auto-routed model is uncached offline."""
        model_size, device, compute_type, offline_mode = self._resolve_model_params(source_language)
        if (
            offline_mode
            and self._explicit_model_size is None
            and source_language is not None
            and model_size not in _WHISPER_MANIFEST_IDS
        ):
            base_size = resolve_whisper_model_size(self._cfg, self._get_hardware_profile(), source_language=None)
            if model_size != base_size and not self._is_hf_model_cached_locally(model_size):
                log.warning(
                    "whisper_language_override_unavailable_fallback",
                    source_language=source_language,
                    preferred_model=model_size,
                    fallback_model=base_size,
                    offline_mode=True,
                )
                model_size = base_size
        return model_size, device, compute_type, offline_mode

    def _resolve_model_source(self, model_size: str, offline_mode: bool) -> str:
        """Resolve manifest-verified local directory when available or required offline."""
        manifest_id = _WHISPER_MANIFEST_IDS.get(model_size)
        if manifest_id is None:
            return model_size

        cfg = self._cfg
        mgr = self._model_manager or ModelManager(
            manifest_path=cfg.model_manifest_path,
            models_dir=cfg.models_dir,
            offline_mode=offline_mode,
        )
        try:
            verified_dir = mgr.resolve_verified_path(manifest_id, offline_mode=offline_mode)
            return str(verified_dir)
        except ConfigurationError as exc:
            if offline_mode:
                raise TranscriptionError(
                    f"Offline Whisper model '{manifest_id}' is missing or unverified: {exc}"
                ) from exc
            return model_size

    def _load_model_sync(self, model_size: str, device: str, compute_type: str, offline_mode: bool) -> Any:
        """Synchronously load WhisperModel; executed via asyncio.to_thread()."""
        from faster_whisper import WhisperModel

        model_source = self._resolve_model_source(model_size, offline_mode)

        try:
            model = WhisperModel(
                model_source,
                device=device,
                compute_type=compute_type,
                local_files_only=offline_mode,
            )
            log.info(
                "whisper_model_loaded",
                model_size=model_size,
                model_source=model_source,
                device=device,
                compute_type=compute_type,
                offline_mode=offline_mode,
            )
            return model
        except TranscriptionError:
            raise
        except Exception as e:
            log.error("whisper_model_load_failed", error=str(e), offline_mode=offline_mode)
            raise TranscriptionError(f"Failed to load Whisper model: {e}") from e

    async def _get_model(self, source_language: str | None = None) -> Any:
        """Lazy-load the Whisper model safely under an asyncio.Lock off the event loop."""
        model_size, device, compute_type, offline_mode = self._resolve_effective_model_size(source_language)
        if self._model is not None and self._loaded_model_size == model_size:
            return self._model
        async with self._model_lock:
            if self._model is not None and self._loaded_model_size == model_size:
                return self._model
            if self._model is not None and self._loaded_model_size != model_size:
                log.info(
                    "whisper_model_switching",
                    previous_model=self._loaded_model_size,
                    next_model=model_size,
                    source_language=source_language,
                )
                self._model = None
                self._loaded_model_size = None
            model = await asyncio.to_thread(
                self._load_model_sync,
                model_size,
                device,
                compute_type,
                offline_mode,
            )
            self._model = model
            self._loaded_model_size = model_size
            return self._model

    def supports_language(self, language_code: str) -> bool:
        normalized = (language_code.value if hasattr(language_code, "value") else str(language_code)).strip().lower()
        return normalized in WHISPER_SUPPORTED_LANGUAGES

    async def transcribe(self, audio_path: Path, source_language: str) -> TranscriptionResult:
        """
        Transcribe audio using faster-whisper.
        Runs model loading and inference off the event loop via asyncio.to_thread().
        """
        source_code = (
            (source_language.value if hasattr(source_language, "value") else str(source_language)).strip().lower()
        )

        if source_code == "or":
            raise TranscriptionError("faster-whisper does not support Odia ('or'); route to IndicConformerProvider")

        if not audio_path.exists():
            raise TranscriptionError(f"Audio file not found: {audio_path}")

        try:
            model = await self._get_model(source_code)
            audio_segments, detected_language, language_probability = await asyncio.to_thread(
                self._transcribe_sync,
                model,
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
                    "whisper_duration_probe_failed",
                    audio_path=str(audio_path),
                    error=str(probe_exc),
                )

            if total_duration_ms <= 0.0:
                total_duration_ms = float(audio_segments[-1].end_ms if audio_segments else 0.0)

            log.info(
                "whisper_transcription_done",
                segments=len(audio_segments),
                detected_language=detected_language,
                language_probability=round(float(language_probability), 3),
                total_duration_ms=total_duration_ms,
            )

            return TranscriptionResult(
                segments=audio_segments,
                source_language=detected_language or source_code,
                total_duration_ms=total_duration_ms,
                provider_used=TranscriptionProvider.WHISPER,
            )
        except TranscriptionError:
            raise
        except Exception as e:
            raise TranscriptionError(f"Whisper transcription failed: {e}") from e

    def _transcribe_sync(
        self,
        model: Any,
        audio_path: Path,
        source_language: str,
    ) -> tuple[list[AudioSegment], str, float]:
        """Synchronous transcription — runs in worker thread."""
        lang_arg = source_language if source_language != "auto" else None
        initial_prompt = _build_initial_prompt(source_language)

        segments_iter, info = model.transcribe(
            str(audio_path),
            language=lang_arg,
            beam_size=5,
            condition_on_previous_text=False,
            word_timestamps=True,
            initial_prompt=initial_prompt,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 500,
                "speech_pad_ms": 200,
            },
        )

        audio_segments = self._collect_segments(segments_iter)

        # Fallback: If VAD filter produced 0 segments, retry without VAD filter
        if not audio_segments:
            log.info("whisper_vad_filtered_all", message="Retrying transcription without VAD filter")
            segments_iter, info = model.transcribe(
                str(audio_path),
                language=lang_arg,
                beam_size=5,
                condition_on_previous_text=False,
                word_timestamps=True,
                initial_prompt=initial_prompt,
                vad_filter=False,
            )
            audio_segments = self._collect_segments(segments_iter)

        if not audio_segments:
            log.warning("whisper_no_speech_detected", audio_path=str(audio_path))
            raise TranscriptionError("No speech detected in input audio/video file.")

        detected_lang = str(getattr(info, "language", "") or source_language)
        lang_prob = float(getattr(info, "language_probability", 1.0) or 0.0)
        return audio_segments, detected_lang, lang_prob

    @staticmethod
    def _collect_segments(segments_iter: Any) -> list[AudioSegment]:
        """Collect non-empty AudioSegments from faster-whisper iterator."""
        audio_segments: list[AudioSegment] = []
        for segment in segments_iter:
            text = segment.text.strip()
            if not text:
                continue
            start_ms = float(segment.start) * 1000.0
            end_ms = float(segment.end) * 1000.0
            audio_segments.append(
                AudioSegment(
                    index=len(audio_segments),
                    start_ms=start_ms,
                    end_ms=end_ms,
                    duration_ms=max(0.0, end_ms - start_ms),
                    original_text=text,
                )
            )
        return audio_segments

    async def health_check(self) -> bool:
        """Check if Whisper model can be loaded off the event loop."""
        try:
            await self._get_model()
            return True
        except Exception:
            return False
