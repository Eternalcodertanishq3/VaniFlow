"""
Piper ONNX local offline TTS provider (MIT code + strictly non-NC allowlisted voices).
Strict GPL isolation:
- NEVER imports piper_phonemize, phonemizer, espeakng_loader, or kokoro_onnx.
- Converts text to IPA phonemes via isolated OS subprocess `espeak-ng -q --ipa=3 --stdin`
  using `run_subprocess_cancellable`, with pure-Python character-to-phoneme fallback
  when the `espeak-ng` binary is absent.
- Maps phonemes via `.onnx.json` `phoneme_id_map` and runs `onnxruntime.InferenceSession`.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Any, Callable

import numpy as np
import structlog

from vaaniflow.config import Settings, apply_offline_env_guards, settings
from vaaniflow.exceptions import ConfigurationError, TTSError
from vaaniflow.models_manager import ModelManager
from vaaniflow.models_manager.schema import BANNED_LICENSE_RE
from vaaniflow.providers.tts.base import BaseTTSProvider, TTSSynthesisRequest, TTSSynthesisResponse
from vaaniflow.providers.tts.indic_parler_provider import encode_pcm16_wav
from vaaniflow.utils.subprocess_utils import run_subprocess_cancellable

log = structlog.get_logger(__name__)

PIPER_DEFAULT_SAMPLE_RATE = 22050
PIPER_DEFAULT_VOICE = "en_US-bryce-medium"

# Strictly allowlisted non-NC Piper voices ONLY (zero CC-BY-NC / CPML / unverified voices).
PIPER_APPROVED_VOICES: dict[str, dict[str, str]] = {
    "en_US-bryce-medium": {
        "language": "en",
        "espeak_voice": "en-us",
        "license_spdx": "CC0-1.0",
        "model_id": "piper-en-us-bryce-medium",
        "onnx_relpath": "en/en_US/bryce/medium/en_US-bryce-medium.onnx",
        "config_relpath": "en/en_US/bryce/medium/en_US-bryce-medium.onnx.json",
        "gender": "Male",
        "description": "English (US) - Bryce (CC0-1.0 Public Domain, Fast CPU)",
    },
    "en_GB-cori-medium": {
        "language": "en",
        "espeak_voice": "en-gb",
        "license_spdx": "CC-BY-4.0",
        "model_id": "piper-en-gb-cori-medium",
        "onnx_relpath": "en/en_GB/cori/medium/en_GB-cori-medium.onnx",
        "config_relpath": "en/en_GB/cori/medium/en_GB-cori-medium.onnx.json",
        "gender": "Female",
        "description": "English (UK) - Cori (CC-BY-4.0 Commercial-Safe, Fast CPU)",
    },
    "en_GB-alba-medium": {
        "language": "en",
        "espeak_voice": "en-gb",
        "license_spdx": "CC-BY-4.0",
        "model_id": "piper-en-gb-alba-medium",
        "onnx_relpath": "en/en_GB/alba/medium/en_GB-alba-medium.onnx",
        "config_relpath": "en/en_GB/alba/medium/en_GB-alba-medium.onnx.json",
        "gender": "Female",
        "description": "English (UK) - Alba (CC-BY-4.0 Commercial-Safe, Fast CPU)",
    },
    "en_GB-aru-medium": {
        "language": "en",
        "espeak_voice": "en-gb",
        "license_spdx": "CC-BY-4.0",
        "model_id": "piper-en-gb-aru-medium",
        "onnx_relpath": "en/en_GB/aru/medium/en_GB-aru-medium.onnx",
        "config_relpath": "en/en_GB/aru/medium/en_GB-aru-medium.onnx.json",
        "gender": "Female",
        "description": "English (UK) - Aru (CC-BY-4.0 Commercial-Safe, Fast CPU)",
    },
}

# Explicit NC / banned voices for clear error diagnostics
PIPER_BANNED_VOICES: frozenset[str] = frozenset(
    {
        "hi_IN-pratham",
        "hi_IN-pratham-medium",
        "hi_IN-priyamvada",
        "hi_IN-priyamvada-medium",
        "hi_IN-rohan",
        "hi_IN-rohan-medium",
        "en_GB-alan",
        "en_GB-alan-medium",
        "en_GB-semaine",
        "en_GB-semaine-medium",
    }
)

PIPER_SUPPORTED_LANGUAGES: frozenset[str] = frozenset(
    info["language"] for info in PIPER_APPROVED_VOICES.values()
)

DEFAULT_PIPER_PHONEME_ID_MAP: dict[str, list[int]] = {
    "_": [0],
    "^": [1],
    "$": [2],
    " ": [3],
    "!": [4],
    ",": [5],
    ".": [6],
    "?": [7],
    "a": [14],
    "b": [15],
    "c": [16],
    "d": [17],
    "e": [18],
    "f": [19],
    "g": [20],
    "h": [21],
    "i": [22],
    "j": [23],
    "k": [24],
    "l": [25],
    "m": [26],
    "n": [27],
    "o": [28],
    "p": [29],
    "q": [30],
    "r": [31],
    "s": [32],
    "t": [33],
    "u": [34],
    "v": [35],
    "w": [36],
    "x": [37],
    "y": [38],
    "z": [39],
}


def validate_piper_voice(voice_id: str, metadata: dict[str, Any] | None = None) -> dict[str, str]:
    """
    Validate that `voice_id` and optional metadata belong strictly to the non-NC allowlist.
    Raises TTSError on any NC-licensed or unverified voice.
    """
    cleaned = voice_id.strip()
    if not cleaned:
        raise TTSError("Voice rejected: non-commercial or unverified license (empty voice_id)")

    if cleaned in PIPER_BANNED_VOICES or BANNED_LICENSE_RE.search(cleaned):
        raise TTSError(f"Voice rejected: non-commercial or unverified license ({cleaned!r})")

    if metadata is not None:
        for key in ("license", "license_spdx", "dataset_license", "rights"):
            val = metadata.get(key)
            if isinstance(val, str) and BANNED_LICENSE_RE.search(val):
                raise TTSError(
                    f"Voice rejected: non-commercial or unverified license ({cleaned!r}: {val!r})"
                )

    info = PIPER_APPROVED_VOICES.get(cleaned)
    if info is None:
        raise TTSError(f"Voice rejected: non-commercial or unverified license ({cleaned!r})")
    return info


def text_to_piper_fallback_phonemes(text: str) -> str:
    """Pure-Python character-to-phoneme fallback when espeak-ng binary is unavailable."""
    normalized = unicodedata.normalize("NFKD", text.strip().lower())
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


class PiperTTSProvider(BaseTTSProvider):
    """
    Commercial-safe (MIT + non-NC allowlisted voices) local offline TTS via Piper ONNX.
    Uses zero GPL in-process C libraries.
    """

    provider_name = "piper"

    def __init__(
        self,
        *,
        model_manager: ModelManager | None = None,
        app_settings: Settings | None = None,
        session_factory: Callable[[Path], Any] | None = None,
        espeak_bin: str | None = None,
    ) -> None:
        self._app_settings = app_settings
        cfg = self._active_settings()
        self._model_manager = model_manager or ModelManager(
            manifest_path=cfg.model_manifest_path,
            models_dir=cfg.models_dir,
            cache_dir=cfg.model_cache_dir.strip() or None,
            offline_mode=bool(cfg.offline_mode),
        )
        self._session_factory = session_factory
        self._espeak_bin = espeak_bin
        self._load_lock = asyncio.Lock()
        self._sessions: dict[str, tuple[Any, dict[str, Any]]] = {}

    def _active_settings(self) -> Settings:
        return self._app_settings if self._app_settings is not None else settings

    def _is_offline(self) -> bool:
        return bool(self._active_settings().offline_mode)

    def supports_language(self, language_code: str) -> bool:
        return language_code in PIPER_SUPPORTED_LANGUAGES

    def _resolve_espeak_bin(self) -> str | None:
        configured = self._espeak_bin or self._active_settings().espeak_ng_bin
        if configured:
            if os.path.isabs(configured) and Path(configured).is_file():
                return configured
            found = shutil.which(configured)
            if found:
                return found
        return shutil.which("espeak-ng")

    def _select_voice_for_request(self, request: TTSSynthesisRequest) -> tuple[str, dict[str, str]]:
        if request.voice_id is not None:
            info = validate_piper_voice(request.voice_id)
            return request.voice_id.strip(), info

        for vid, info in PIPER_APPROVED_VOICES.items():
            if info["language"] == request.language:
                return vid, info
        raise TTSError(f"PiperTTSProvider does not support language {request.language!r}")

    def _resolve_voice_dir(self, voice_info: dict[str, str]) -> Path:
        offline = self._is_offline()
        if offline:
            apply_offline_env_guards(self._active_settings())
        model_id = voice_info["model_id"]
        try:
            return self._model_manager.resolve_verified_path(model_id, offline_mode=offline)
        except ConfigurationError as exc:
            if offline or self._session_factory is None:
                raise TTSError(f"Piper ONNX voice unavailable ({model_id}): {exc}") from exc
            return self._model_manager.resolve_model_dir(model_id)

    def _load_voice_sync(self, voice_id: str, voice_info: dict[str, str]) -> tuple[Any, dict[str, Any]]:
        voice_dir = self._resolve_voice_dir(voice_info)
        onnx_path = voice_dir / voice_info["onnx_relpath"]
        cfg_path = voice_dir / voice_info["config_relpath"]

        if not onnx_path.is_file():
            flat_onnx = voice_dir / f"{voice_id}.onnx"
            if flat_onnx.is_file():
                onnx_path = flat_onnx
        if not cfg_path.is_file():
            flat_cfg = voice_dir / f"{voice_id}.onnx.json"
            if flat_cfg.is_file():
                cfg_path = flat_cfg

        voice_cfg: dict[str, Any] = {}
        if cfg_path.is_file():
            voice_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            validate_piper_voice(voice_id, metadata=voice_cfg)

        if self._session_factory is not None:
            session = self._session_factory(onnx_path)
            return session, voice_cfg

        if not onnx_path.is_file():
            raise TTSError(
                f"Piper ONNX voice file not found at {onnx_path}. "
                f"Run 'vaaniflow models pull --model {voice_info['model_id']}'."
            )

        import onnxruntime as ort  # type: ignore[import-untyped]

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        return session, voice_cfg

    async def _ensure_voice_loaded(
        self, voice_id: str, voice_info: dict[str, str]
    ) -> tuple[Any, dict[str, Any]]:
        cached = self._sessions.get(voice_id)
        if cached is not None:
            return cached
        async with self._load_lock:
            cached = self._sessions.get(voice_id)
            if cached is None:
                loaded = await asyncio.to_thread(self._load_voice_sync, voice_id, voice_info)
                self._sessions[voice_id] = loaded
                log.info("piper_onnx_voice_loaded", voice_id=voice_id)
                return loaded
        return cached

    async def _text_to_phonemes(self, text: str, espeak_voice: str) -> str:
        espeak_bin = self._resolve_espeak_bin()
        if espeak_bin:
            try:
                rc, stdout, stderr = await run_subprocess_cancellable(
                    [espeak_bin, "-q", "--ipa=3", "-v", espeak_voice, "--stdin"],
                    timeout=15.0,
                    input_bytes=text.encode("utf-8"),
                )
                if rc == 0:
                    ipa = stdout.decode("utf-8", errors="replace").strip()
                    ipa = re.sub(r"\s+", " ", ipa)
                    if ipa:
                        return ipa
                else:
                    log.debug(
                        "piper_espeak_nonzero_exit",
                        returncode=rc,
                        stderr=stderr.decode(errors="replace")[:200],
                    )
            except Exception as exc:
                log.debug("piper_espeak_subprocess_failed", error=str(exc))
        return text_to_piper_fallback_phonemes(text)

    @staticmethod
    def _phonemes_to_ids(phonemes: str, voice_cfg: dict[str, Any]) -> list[int]:
        phoneme_id_map: dict[str, list[int]] = voice_cfg.get(
            "phoneme_id_map", DEFAULT_PIPER_PHONEME_ID_MAP
        )
        bos = list(phoneme_id_map.get("^", [1]))
        eos = list(phoneme_id_map.get("$", [2]))
        pad = list(phoneme_id_map.get("_", [0]))
        space_ids = phoneme_id_map.get(" ", [3])

        ids: list[int] = []
        ids.extend(bos)
        ids.extend(pad)

        normalized = unicodedata.normalize("NFD", phonemes)
        for ch in normalized:
            mapped = phoneme_id_map.get(ch)
            if mapped is None and ch.isspace():
                mapped = space_ids
            if mapped is not None:
                ids.extend(int(i) for i in mapped)
                ids.extend(pad)

        ids.extend(eos)
        return ids

    @staticmethod
    def _run_onnx_sync(
        session: Any,
        phoneme_ids: list[int],
        voice_cfg: dict[str, Any],
        speaking_rate: float,
    ) -> tuple[np.ndarray, int]:
        inf_cfg = voice_cfg.get("inference", {})
        noise_scale = float(inf_cfg.get("noise_scale", 0.667))
        base_length_scale = float(inf_cfg.get("length_scale", 1.0))
        noise_w = float(inf_cfg.get("noise_w", 0.8))

        rate = float(np.clip(speaking_rate, 0.5, 2.0))
        length_scale = base_length_scale / rate

        input_arr = np.array([phoneme_ids], dtype=np.int64)
        lengths_arr = np.array([len(phoneme_ids)], dtype=np.int64)
        scales_arr = np.array([noise_scale, length_scale, noise_w], dtype=np.float32)

        feeds: dict[str, Any] = {
            "input": input_arr,
            "input_lengths": lengths_arr,
            "scales": scales_arr,
        }
        input_names = [inp.name for inp in session.get_inputs()]
        if "sid" in input_names:
            feeds["sid"] = np.array([0], dtype=np.int64)

        outputs = session.run(None, feeds)
        waveform = np.asarray(outputs[0], dtype=np.float32).squeeze()
        if waveform.ndim > 1:
            waveform = waveform.reshape(-1)

        sample_rate = int(voice_cfg.get("audio", {}).get("sample_rate", PIPER_DEFAULT_SAMPLE_RATE))
        return waveform, sample_rate

    async def synthesize(self, request: TTSSynthesisRequest) -> TTSSynthesisResponse:
        # Validate explicit voice_id first so NC/banned voices always raise explicit TTSError
        voice_id, voice_info = self._select_voice_for_request(request)
        if not self.supports_language(request.language):
            raise TTSError(f"PiperTTSProvider does not support language {request.language!r}")
        if voice_info["language"] != request.language:
            raise TTSError(
                f"Piper voice {voice_id!r} is for language {voice_info['language']!r}, not {request.language!r}"
            )
        if not request.text or not request.text.strip():
            raise TTSError("Cannot synthesize empty text")

        try:
            session, voice_cfg = await self._ensure_voice_loaded(voice_id, voice_info)
            phonemes = await self._text_to_phonemes(request.text, voice_info["espeak_voice"])
            phoneme_ids = self._phonemes_to_ids(phonemes, voice_cfg)
            waveform, sample_rate = await asyncio.to_thread(
                self._run_onnx_sync, session, phoneme_ids, voice_cfg, request.speaking_rate
            )
            wav_bytes, duration_ms = await asyncio.to_thread(
                encode_pcm16_wav, waveform, sample_rate
            )
            return TTSSynthesisResponse(
                audio_bytes=wav_bytes,
                duration_ms=duration_ms,
                provider=self.provider_name,
            )
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(f"Piper synthesis failed: {exc}") from exc

    async def health_check(self) -> bool:
        try:
            info = PIPER_APPROVED_VOICES[PIPER_DEFAULT_VOICE]
            await asyncio.to_thread(self._resolve_voice_dir, info)
            return True
        except Exception:
            return False
