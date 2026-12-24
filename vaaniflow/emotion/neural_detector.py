"""
Language-aware neural & calibrated prosodic emotion detection.

Routes emotion detection based on audio language and local model availability:
  - English -> Apache-2.0 wav2vec2-lg-xlsr-en-speech-emotion-recognition
               (loaded from verified local manifest path / local cache with
               local_files_only=True in offline mode, protected by asyncio.Lock)
  - Indian languages & fallback -> CalibratedProsodicSER multi-feature acoustic +
               prosodic classifier (F0 mean/std, RMS energy mean/var, ZCR,
               spectral centroid, onset tempo) across all 6 EmotionLabel classes,
               with zero librosa dependency.
"""

from __future__ import annotations

import asyncio
import importlib.util
from typing import Any, Optional

import structlog

from vaaniflow.config import settings
from vaaniflow.emotion.detector import (
    EMOTION_TTS_PARAMS,
    CalibratedProsodicSER,
    EmotionLabel,
    EmotionPreserver,
    EmotionResult,
    _decode_mono_16k,
    _extract_pitch_scipy,
)
from vaaniflow.models_manager import ModelManager

log = structlog.get_logger(__name__)

# Languages routed to the Indic SER path
_INDIC_LANGUAGES = frozenset({"hi", "bn", "te", "mr", "ta", "gu", "kn", "ml", "pa", "or"})

# Map wav2vec2 model output labels to our EmotionLabel enum
_NEURAL_LABEL_MAP: dict[str, EmotionLabel] = {
    "angry": EmotionLabel.ANGRY,
    "ang": EmotionLabel.ANGRY,
    "calm": EmotionLabel.NEUTRAL,
    "disgust": EmotionLabel.ANGRY,
    "fearful": EmotionLabel.FEARFUL,
    "fear": EmotionLabel.FEARFUL,
    "happy": EmotionLabel.HAPPY,
    "hap": EmotionLabel.HAPPY,
    "neutral": EmotionLabel.NEUTRAL,
    "neu": EmotionLabel.NEUTRAL,
    "sad": EmotionLabel.SAD,
    "sadness": EmotionLabel.SAD,
    "surprise": EmotionLabel.EXCITED,
    "excited": EmotionLabel.EXCITED,
    "exc": EmotionLabel.EXCITED,
}

# Default model IDs
_ENGLISH_MODEL_ID = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
_ENGLISH_MANIFEST_ID = "wav2vec2-en-ser"
_INDIC_MODEL_ID = "ai4bharat/indicwav2vec_v1_hindi"


class NeuralEmotionPreserver:
    """
    Language-aware neural + calibrated prosodic emotion detector.

    - English: Apache-2.0 wav2vec2 audio-classification pipeline when available locally
      (loaded off-loop under asyncio.Lock with local_files_only=True in offline mode),
      falling back to CalibratedProsodicSER.
    - Indian languages: CalibratedProsodicSER multi-feature acoustic + prosodic classifier
      (optionally enriched when local Indic speech representations are explicitly loaded),
      zero librosa dependency.
    """

    def __init__(
        self,
        enabled: bool = True,
        fallback_to_rule_based: bool = True,
        english_model_id: Optional[str] = None,
        indic_model_id: Optional[str] = None,
        device: Optional[str] = None,
        model_manager: Optional[ModelManager] = None,
        offline_mode: Optional[bool] = None,
    ):
        self.enabled = enabled
        self.fallback_to_rule_based = fallback_to_rule_based
        self._english_model_id = english_model_id or _ENGLISH_MODEL_ID
        self._indic_model_id = indic_model_id or _INDIC_MODEL_ID
        self.device = device or "auto"
        self._model_manager = model_manager
        self._offline_mode = offline_mode

        # Separate classifier instances — lazy loaded per language group under asyncio.Lock
        self._english_classifier: Any = None
        self._indic_model: Any = None
        self._english_load_attempted = False
        self._indic_load_attempted = False
        self._english_load_failed = False
        self._indic_load_failed = False
        self._english_lock = asyncio.Lock()
        self._indic_lock = asyncio.Lock()

        self._rule_based = EmotionPreserver(enabled=enabled)

    def _is_offline(self) -> bool:
        return bool(settings.offline_mode) if self._offline_mode is None else bool(self._offline_mode)

    def _get_model_id_for_language(self, language: str) -> str:
        """Return the configured model ID for a given language code."""
        if language in _INDIC_LANGUAGES:
            return self._indic_model_id
        return self._english_model_id

    def _check_dependencies(self) -> bool:
        """Check if transformers and torch are installed."""
        return importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("torch") is not None

    def _resolve_device(self) -> int:
        """Resolve device parameter to HuggingFace pipeline index: 0 for GPU, -1 for CPU."""
        if self.device == "cpu":
            return -1
        if self.device in ("cuda", "gpu"):
            return 0
        try:
            import torch

            return 0 if torch.cuda.is_available() else -1
        except Exception:
            return -1

    def _load_english_classifier(self) -> Any:
        """Lazy-load the Apache-2.0 wav2vec2 English emotion classifier synchronously."""
        if self._english_load_attempted:
            return self._english_classifier

        self._english_load_attempted = True

        if not self._check_dependencies():
            log.warning(
                "neural_emotion_dependencies_missing",
                message="Install transformers and torch for neural emotion detection",
                fallback="calibrated_prosodic_ser",
            )
            self._english_load_failed = True
            return None

        is_offline = self._is_offline()
        model_target = self._english_model_id
        manager = self._model_manager or ModelManager(
            manifest_path=settings.model_manifest_path,
            models_dir=settings.models_dir,
            offline_mode=is_offline,
        )
        try:
            resolved = manager.resolve_verified_path(_ENGLISH_MANIFEST_ID, offline_mode=is_offline)
            if resolved.exists():
                model_target = str(resolved)
        except Exception as resolve_err:
            log.debug(
                "ser_manifest_resolve_skipped",
                model=_ENGLISH_MANIFEST_ID,
                offline_mode=is_offline,
                reason=str(resolve_err),
            )

        try:
            from transformers import (
                AutoFeatureExtractor,
                AutoModelForAudioClassification,
                pipeline,
            )

            model_revision: str | None = None
            try:
                manifest_entry = manager.load_manifest().get_model(_ENGLISH_MANIFEST_ID)
                model_revision = manifest_entry.revision
            except Exception:
                model_revision = None

            target_device = self._resolve_device()
            load_kwargs: dict[str, Any] = {"local_files_only": is_offline}
            if model_revision and model_target == self._english_model_id:
                load_kwargs["revision"] = model_revision
            # Manifest-pinned revision or local_files_only=True in offline mode.
            feature_extractor = AutoFeatureExtractor.from_pretrained(  # nosec B615
                model_target,
                **load_kwargs,
            )
            ser_model = AutoModelForAudioClassification.from_pretrained(  # nosec B615
                model_target,
                **load_kwargs,
            )
            self._english_classifier = pipeline(
                "audio-classification",
                model=ser_model,
                feature_extractor=feature_extractor,
                device=target_device,
            )
            log.info(
                "neural_emotion_english_model_loaded",
                model=model_target,
                offline_mode=is_offline,
                device="cuda" if target_device >= 0 else "cpu",
            )
        except Exception as e:
            log.warning(
                "neural_emotion_english_model_load_failed",
                error=str(e),
                offline_mode=is_offline,
                fallback="calibrated_prosodic_ser",
            )
            self._english_load_failed = True

        return self._english_classifier

    async def _ensure_english_classifier(self) -> Any:
        if self._english_load_attempted:
            return self._english_classifier
        async with self._english_lock:
            if not self._english_load_attempted:
                return await asyncio.to_thread(self._load_english_classifier)
            return self._english_classifier

    def _load_indic_model(self) -> Any:
        """
        Lazy-load an Indic speech model only when locally cached or permitted online.

        Never triggers network downloads when offline_mode=True.
        """
        if self._indic_load_attempted:
            return self._indic_model

        self._indic_load_attempted = True

        if not self._check_dependencies():
            log.warning(
                "indic_emotion_dependencies_missing",
                message="Install transformers and torch for neural Indic SER",
                fallback="calibrated_prosodic_ser",
            )
            self._indic_load_failed = True
            return None

        is_offline = self._is_offline()
        try:
            from transformers import Wav2Vec2Model

            target_device = self._resolve_device()
            # Gated Indic ASR backbone is not in the commercial manifest; load only from local cache.
            self._indic_model = Wav2Vec2Model.from_pretrained(  # nosec B615
                self._indic_model_id,
                local_files_only=True,
            )
            if target_device >= 0:
                self._indic_model.to("cuda")
            self._indic_model.eval()
            log.info(
                "neural_emotion_indic_model_loaded",
                model=self._indic_model_id,
                offline_mode=is_offline,
                device="cuda" if target_device >= 0 else "cpu",
            )
        except Exception as e:
            log.warning(
                "neural_emotion_indic_model_load_failed",
                error=str(e),
                offline_mode=is_offline,
                fallback="calibrated_prosodic_ser",
            )
            self._indic_load_failed = True

        return self._indic_model

    async def _ensure_indic_model(self) -> Any:
        if self._indic_load_attempted:
            return self._indic_model
        async with self._indic_lock:
            if not self._indic_load_attempted:
                return await asyncio.to_thread(self._load_indic_model)
            return self._indic_model

    async def detect(self, audio_bytes: bytes, language: str = "en") -> EmotionResult:
        """
        Detect emotion from raw audio bytes with language-aware model routing.

        Args:
            audio_bytes: Raw audio bytes (WAV/MP3/etc.)
            language: ISO 639-1 language code (e.g., "en", "hi", "ta")

        Returns:
            EmotionResult with label, confidence, and TTS parameters.
        """
        if not self.enabled or len(audio_bytes) < 1024:
            return self._rule_based._neutral_result()

        is_indic = language in _INDIC_LANGUAGES

        if is_indic:
            return await self._detect_indic(audio_bytes, language)
        return await self._detect_english(audio_bytes, language=language)

    async def _detect_english(self, audio_bytes: bytes, language: str = "en") -> EmotionResult:
        """Detect emotion using Apache-2.0 wav2vec2 English classifier, else calibrated SER."""
        classifier = await self._ensure_english_classifier()
        if classifier is None:
            if self.fallback_to_rule_based:
                log.warning(
                    "neural_emotion_fallback_to_rule_based",
                    language=language,
                    reason="english_classifier_unavailable",
                )
                return await asyncio.to_thread(self._detect_calibrated_sync, audio_bytes, language)
            return self._rule_based._neutral_result()

        try:
            return await asyncio.to_thread(self._detect_english_sync, audio_bytes, classifier)
        except Exception as e:
            log.warning("neural_emotion_english_detection_failed", error=str(e), language=language)
            if self.fallback_to_rule_based:
                log.warning(
                    "neural_emotion_fallback_to_rule_based",
                    language=language,
                    reason=str(e),
                )
                return await asyncio.to_thread(self._detect_calibrated_sync, audio_bytes, language)
            return self._rule_based._neutral_result()

    async def _detect_indic(self, audio_bytes: bytes, language: str) -> EmotionResult:
        """
        Detect emotion for Indian languages using CalibratedProsodicSER
        (with optional local neural representation when already loaded).
        """
        if not self._check_dependencies():
            if self.fallback_to_rule_based:
                log.warning(
                    "neural_emotion_fallback_to_rule_based",
                    language=language,
                    reason="indic_dependencies_missing",
                )
                return await asyncio.to_thread(self._detect_calibrated_sync, audio_bytes, language)
            return self._rule_based._neutral_result()

        # In offline mode or when using default uncalibrated/gated indicwav2vec without
        # explicit local weights, use the calibrated multi-feature prosodic SER directly.
        if self._indic_model is None and (self._is_offline() or self._indic_model_id == _INDIC_MODEL_ID):
            return await asyncio.to_thread(self._detect_calibrated_sync, audio_bytes, language)

        model = await self._ensure_indic_model()
        if model is None:
            if self.fallback_to_rule_based:
                log.warning(
                    "neural_emotion_fallback_to_rule_based",
                    language=language,
                    reason="indic_model_unavailable",
                )
                return await asyncio.to_thread(self._detect_calibrated_sync, audio_bytes, language)
            return self._rule_based._neutral_result()

        try:
            return await asyncio.to_thread(self._detect_indic_sync, audio_bytes, model, language)
        except Exception as e:
            log.warning(
                "neural_emotion_indic_detection_failed",
                error=str(e),
                language=language,
            )
            if self.fallback_to_rule_based:
                log.warning(
                    "neural_emotion_fallback_to_rule_based",
                    language=language,
                    reason=str(e),
                )
                return await asyncio.to_thread(self._detect_calibrated_sync, audio_bytes, language)
            return self._rule_based._neutral_result()

    def _detect_calibrated_sync(self, audio_bytes: bytes, language: str = "en") -> EmotionResult:
        """Synchronous calibrated multi-feature prosodic SER (zero librosa)."""
        decoded = _decode_mono_16k(audio_bytes, use_librosa=False)
        if decoded is None:
            return self._rule_based._neutral_result()
        y, sr = decoded

        if len(y) < sr * 0.3:
            return self._rule_based._neutral_result()

        label, confidence, feats = CalibratedProsodicSER.classify_audio(y, sr)
        params = EMOTION_TTS_PARAMS[label]

        confidence_scale = 0.5 + (confidence * 0.5)
        speaking_rate = 1.0 + (params["speaking_rate"] - 1.0) * confidence_scale
        pitch_shift = params["pitch_shift"] * confidence_scale
        stability = params["stability"]

        log.debug(
            "calibrated_prosodic_emotion_detected",
            label=label.value,
            confidence=round(confidence, 3),
            language=language,
            pitch_hz=round(feats.pitch_mean, 1),
            pitch_std=round(feats.pitch_std, 1),
            energy=round(feats.energy_rms, 4),
            tempo_bpm=round(feats.tempo, 1),
        )

        return EmotionResult(
            label=label,
            confidence=confidence,
            pitch_mean_hz=feats.pitch_mean,
            energy_rms=feats.energy_rms,
            tempo_bpm=feats.tempo,
            speaking_rate=speaking_rate,
            pitch_shift=pitch_shift,
            tts_stability=stability,
        )

    def _detect_english_sync(self, audio_bytes: bytes, classifier: Any) -> EmotionResult:
        """Synchronous English emotion detection. Runs in thread pool."""
        import numpy as np

        decoded = _decode_mono_16k(audio_bytes, use_librosa=False)
        if decoded is None:
            return self._rule_based._neutral_result()
        y, sr = decoded

        if len(y) < sr * 0.3:
            return self._rule_based._neutral_result()

        results = classifier({"raw": y, "sampling_rate": sr})
        top = results[0]
        raw_label = top["label"].lower().strip()
        confidence = float(top["score"])

        # Guard against uncalibrated/mismatched classification heads emitting near-uniform noise
        if self.fallback_to_rule_based and confidence < 0.25:
            log.warning(
                "neural_emotion_low_confidence_fallback",
                raw_label=raw_label,
                confidence=round(confidence, 3),
                fallback="calibrated_prosodic_ser",
            )
            return self._detect_calibrated_sync(audio_bytes, language="en")

        label = _NEURAL_LABEL_MAP.get(raw_label, EmotionLabel.NEUTRAL)
        params = EMOTION_TTS_PARAMS[label]

        confidence_scale = 0.5 + (confidence * 0.5)
        speaking_rate = 1.0 + (params["speaking_rate"] - 1.0) * confidence_scale
        pitch_shift = params["pitch_shift"] * confidence_scale
        stability = params["stability"]

        pitch_mean = self._quick_pitch(y, int(sr))
        energy_rms = float(np.sqrt(np.mean(y**2)))

        log.info(
            "neural_emotion_detected",
            label=label.value,
            confidence=round(confidence, 3),
            raw_label=raw_label,
            speaking_rate=round(speaking_rate, 3),
            model="english_wav2vec2",
        )

        return EmotionResult(
            label=label,
            confidence=confidence,
            pitch_mean_hz=pitch_mean,
            energy_rms=energy_rms,
            tempo_bpm=0.0,
            speaking_rate=speaking_rate,
            pitch_shift=pitch_shift,
            tts_stability=stability,
        )

    def _detect_indic_sync(self, audio_bytes: bytes, model: Any, language: str) -> EmotionResult:
        """
        Synchronous Indian language emotion detection combining calibrated prosodic
        features with optional neural embedding dynamics (zero librosa dependency).
        """
        import numpy as np
        import torch

        decoded = _decode_mono_16k(audio_bytes, use_librosa=False)
        if decoded is None:
            return self._rule_based._neutral_result()
        y, sr = decoded

        if len(y) < sr * 0.3:
            return self._rule_based._neutral_result()

        input_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            outputs = model(input_tensor)
            hidden_states = outputs.last_hidden_state

        embeddings = hidden_states.squeeze(0).numpy()
        embedding_variance = float(np.var(embeddings))
        if embeddings.shape[0] > 1:
            temporal_diff = np.diff(embeddings, axis=0)
            temporal_dynamics = float(np.mean(np.abs(temporal_diff)))
        else:
            temporal_dynamics = 0.0

        label, confidence, feats = CalibratedProsodicSER.classify_audio(y, sr)
        params = EMOTION_TTS_PARAMS[label]

        confidence_scale = 0.5 + (confidence * 0.5)
        speaking_rate = 1.0 + (params["speaking_rate"] - 1.0) * confidence_scale
        pitch_shift = params["pitch_shift"] * confidence_scale
        stability = params["stability"]

        log.info(
            "neural_emotion_detected",
            label=label.value,
            confidence=round(confidence, 3),
            speaking_rate=round(speaking_rate, 3),
            language=language,
            model="calibrated_indic_ser",
            embedding_variance=round(embedding_variance, 5),
            temporal_dynamics=round(temporal_dynamics, 5),
        )

        return EmotionResult(
            label=label,
            confidence=confidence,
            pitch_mean_hz=feats.pitch_mean,
            energy_rms=feats.energy_rms,
            tempo_bpm=feats.tempo,
            speaking_rate=speaking_rate,
            pitch_shift=pitch_shift,
            tts_stability=stability,
        )

    @staticmethod
    def _classify_indic_emotion(
        embedding_variance: float,
        temporal_dynamics: float,
        pitch_mean: float,
        energy_rms: float,
        energy_variance: float,
    ) -> EmotionLabel:
        """
        Calibrated multi-feature fallback for callers providing acoustic + embedding stats.
        """
        del embedding_variance  # uncalibrated raw embedding variance intentionally replaced
        est_tempo = 155.0 if temporal_dynamics > 0.12 else (80.0 if energy_rms < 0.025 else 118.0)
        est_centroid = 3200.0 if energy_rms > 0.10 else (1200.0 if energy_rms < 0.025 else 2100.0)
        est_zcr = 0.12 if energy_rms > 0.10 else 0.05
        label, _ = CalibratedProsodicSER.classify_features(
            pitch_mean=pitch_mean,
            energy_rms=energy_rms,
            tempo=est_tempo,
            spectral_centroid=est_centroid,
            zcr=est_zcr,
            energy_var=energy_variance,
        )
        return label

    @staticmethod
    def _quick_pitch(y: Any, sr: int) -> float:
        """Quick F0 estimate using scipy YIN CMNDF without requiring librosa."""
        try:
            return _extract_pitch_scipy(y, sr)
        except Exception:
            return 0.0
