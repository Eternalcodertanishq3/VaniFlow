"""
Kokoro-82M ONNX local offline TTS provider (Apache-2.0, onnx-community/Kokoro-82M-v1.0-ONNX).
Supports English (en) and Hindi (hi) with strict GPL isolation:
- NEVER imports kokoro_onnx, espeakng_loader, phonemizer, or piper_phonemize.
- English G2P uses pure-Python misaki.en.G2P (with rule-based fallback if absent).
- Hindi G2P uses isolated OS subprocess `espeak-ng -q --ipa=3 -v hi --stdin` via
  `run_subprocess_cancellable`, with pure-Python Devanagari-to-IPA fallback when absent.
- Synthesis runs directly on onnxruntime.InferenceSession + raw float32 voices/*.bin buffers.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np
import structlog

from vaaniflow.config import Settings, apply_offline_env_guards, settings
from vaaniflow.exceptions import ConfigurationError, TTSError
from vaaniflow.models_manager import ModelManager
from vaaniflow.providers.tts.base import BaseTTSProvider, TTSSynthesisRequest, TTSSynthesisResponse
from vaaniflow.providers.tts.indic_parler_provider import encode_pcm16_wav
from vaaniflow.utils.subprocess_utils import run_subprocess_cancellable

log = structlog.get_logger(__name__)

KOKORO_MODEL_ID = "kokoro-82m-onnx"
KOKORO_SAMPLE_RATE = 24000
KOKORO_MAX_PHONEME_TOKENS = 510
KOKORO_SUPPORTED_LANGUAGES: frozenset[str] = frozenset({"en", "hi"})

# Verified Kokoro-82M IPA phoneme -> integer token ID table (Apache-2.0)
KOKORO_DEFAULT_VOCAB: dict[str, int] = {
    ";": 1,
    ":": 2,
    ",": 3,
    ".": 4,
    "!": 5,
    "?": 6,
    "—": 9,
    "…": 10,
    '"': 11,
    "(": 12,
    ")": 13,
    "“": 14,
    "”": 15,
    " ": 16,
    "̃": 17,
    "ʣ": 18,
    "ʥ": 19,
    "ʦ": 20,
    "ʨ": 21,
    "ᵝ": 22,
    "ꭧ": 23,
    "A": 24,
    "I": 25,
    "O": 31,
    "Q": 33,
    "S": 35,
    "T": 36,
    "W": 39,
    "Y": 41,
    "ᵊ": 42,
    "a": 43,
    "b": 44,
    "c": 45,
    "d": 46,
    "e": 47,
    "f": 48,
    "h": 50,
    "i": 51,
    "j": 52,
    "k": 53,
    "l": 54,
    "m": 55,
    "n": 56,
    "o": 57,
    "p": 58,
    "q": 59,
    "r": 60,
    "s": 61,
    "t": 62,
    "u": 63,
    "v": 64,
    "w": 65,
    "x": 66,
    "y": 67,
    "z": 68,
    "ɑ": 69,
    "ɐ": 70,
    "ɒ": 71,
    "æ": 72,
    "β": 75,
    "ɔ": 76,
    "ɕ": 77,
    "ç": 78,
    "ɖ": 80,
    "ð": 81,
    "ʤ": 82,
    "ə": 83,
    "ɚ": 85,
    "ɛ": 86,
    "ɜ": 87,
    "ɟ": 90,
    "ɡ": 92,
    "ɥ": 99,
    "ɨ": 101,
    "ɪ": 102,
    "ʝ": 103,
    "ɯ": 110,
    "ɰ": 111,
    "ŋ": 112,
    "ɳ": 113,
    "ɲ": 114,
    "ɴ": 115,
    "ø": 116,
    "ɸ": 118,
    "θ": 119,
    "œ": 120,
    "ɹ": 123,
    "ɾ": 125,
    "ɻ": 126,
    "ʁ": 128,
    "ɽ": 129,
    "ʂ": 130,
    "ʃ": 131,
    "ʈ": 132,
    "ʧ": 133,
    "ʊ": 135,
    "ʋ": 136,
    "ʌ": 138,
    "ɣ": 139,
    "ɤ": 140,
    "χ": 142,
    "ʎ": 143,
    "ʒ": 147,
    "ʔ": 148,
    "ˈ": 156,
    "ˌ": 157,
    "ː": 158,
    "ʰ": 162,
    "ʲ": 164,
    "↓": 169,
    "→": 171,
    "↗": 172,
    "↘": 173,
    "ᵻ": 177,
}

KOKORO_DEFAULT_VOICES: dict[str, str] = {
    "en": "af_heart",
    "hi": "hf_alpha",
}

KOKORO_APPROVED_VOICES: frozenset[str] = frozenset(
    {
        "af_heart",
        "af_bella",
        "am_adam",
        "bf_emma",
        "bm_george",
        "hf_alpha",
        "hf_beta",
        "hm_omega",
        "hm_psi",
    }
)

_DEVANAGARI_CONSONANTS: dict[str, str] = {
    "क": "k",
    "ख": "kʰ",
    "ग": "ɡ",
    "घ": "ɡʰ",
    "ङ": "ŋ",
    "च": "ʧ",
    "छ": "ʧʰ",
    "ज": "ʤ",
    "झ": "ʤʰ",
    "ञ": "ɲ",
    "ट": "ʈ",
    "ठ": "ʈʰ",
    "ड": "ɖ",
    "ढ": "ɖʰ",
    "ण": "ɳ",
    "त": "t",
    "थ": "tʰ",
    "द": "d",
    "ध": "dʰ",
    "न": "n",
    "प": "p",
    "फ": "pʰ",
    "ब": "b",
    "भ": "bʰ",
    "म": "m",
    "य": "j",
    "र": "ɾ",
    "ल": "l",
    "व": "ʋ",
    "श": "ʃ",
    "ष": "ʂ",
    "स": "s",
    "ह": "h",
    "ड़": "ɽ",
    "ढ़": "ɽʰ",
    "क़": "q",
    "ख़": "χ",
    "ग़": "ɣ",
    "ज़": "z",
    "फ़": "f",
}

_DEVANAGARI_INDEPENDENT_VOWELS: dict[str, str] = {
    "अ": "ə",
    "आ": "ɑː",
    "इ": "ɪ",
    "ई": "iː",
    "उ": "ʊ",
    "ऊ": "uː",
    "ऋ": "ɾɪ",
    "ए": "eː",
    "ऐ": "ɛː",
    "ओ": "oː",
    "औ": "ɔː",
}

_DEVANAGARI_MATRAS: dict[str, str] = {
    "ा": "ɑː",
    "ि": "ɪ",
    "ी": "iː",
    "ु": "ʊ",
    "ू": "uː",
    "ृ": "ɾɪ",
    "े": "eː",
    "ै": "ɛː",
    "ो": "oː",
    "ौ": "ɔː",
}

_DEVANAGARI_NUKTA_COMPOSITES: dict[tuple[str, str], str] = {
    ("ड", "़"): "ड़",
    ("ढ", "़"): "ढ़",
    ("क", "़"): "क़",
    ("ख", "़"): "ख़",
    ("ग", "़"): "ग़",
    ("ज", "़"): "ज़",
    ("फ", "़"): "फ़",
}


def devanagari_to_ipa(text: str) -> str:
    """Pure-Python rule-based Devanagari-to-IPA fallback when espeak-ng binary is unavailable."""
    out: list[str] = []
    chars = list(text.strip())
    i = 0
    n = len(chars)
    while i < n:
        ch = chars[i]
        # Handle nukta composite
        if i + 1 < n and (ch, chars[i + 1]) in _DEVANAGARI_NUKTA_COMPOSITES:
            ch = _DEVANAGARI_NUKTA_COMPOSITES[(ch, chars[i + 1])]
            i += 2
        else:
            i += 1

        if ch in _DEVANAGARI_CONSONANTS:
            out.append(_DEVANAGARI_CONSONANTS[ch])
            nxt = chars[i] if i < n else ""
            if nxt == "्":  # virama / halant suppresses inherent schwa
                i += 1
            elif nxt in _DEVANAGARI_MATRAS:
                out.append(_DEVANAGARI_MATRAS[nxt])
                i += 1
            else:
                out.append("ə")
        elif ch in _DEVANAGARI_INDEPENDENT_VOWELS:
            out.append(_DEVANAGARI_INDEPENDENT_VOWELS[ch])
        elif ch in _DEVANAGARI_MATRAS:
            out.append(_DEVANAGARI_MATRAS[ch])
        elif ch in {"ं", "ँ"}:
            out.append("̃")
        elif ch == "ः":
            out.append("h")
        elif ch in {"।", "॥"}:
            out.append(".")
        elif ch in {" ", ",", ".", "!", "?", ";", ":"}:
            out.append(ch)
        elif ch.isascii() and ch.isalpha():
            out.append(ch.lower())
    return re.sub(r"\s+", " ", "".join(out)).strip()


def english_fallback_to_ipa(text: str) -> str:
    """Pure-Python minimal English grapheme-to-phoneme fallback when misaki is unavailable."""
    cleaned = text.strip().lower()
    replacements = (
        ("tion", "ʃən"),
        ("sh", "ʃ"),
        ("ch", "ʧ"),
        ("th", "θ"),
        ("ng", "ŋ"),
        ("oo", "uː"),
        ("ee", "iː"),
    )
    for src, dst in replacements:
        cleaned = cleaned.replace(src, dst)
    filtered = [ch for ch in cleaned if ch in KOKORO_DEFAULT_VOCAB]
    return "".join(filtered).strip()


class KokoroTTSProvider(BaseTTSProvider):
    """
    Commercial-safe (Apache-2.0) local offline TTS via Kokoro-82M ONNX.
    Uses zero GPL in-process C libraries.
    """

    provider_name = "kokoro"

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
        self._session: Any = None
        self._model_dir: Path | None = None
        self._vocab: dict[str, int] = dict(KOKORO_DEFAULT_VOCAB)
        self._voices_cache: dict[str, np.ndarray] = {}
        self._en_g2p_us: Any = None
        self._en_g2p_gb: Any = None

    def _active_settings(self) -> Settings:
        return self._app_settings if self._app_settings is not None else settings

    def _is_offline(self) -> bool:
        return bool(self._active_settings().offline_mode)

    def supports_language(self, language_code: str) -> bool:
        return language_code in KOKORO_SUPPORTED_LANGUAGES

    def _resolve_espeak_bin(self) -> str | None:
        configured = self._espeak_bin or self._active_settings().espeak_ng_bin
        if configured:
            if os.path.isabs(configured) and Path(configured).is_file():
                return configured
            found = shutil.which(configured)
            if found:
                return found
        return shutil.which("espeak-ng")

    def _resolve_voice_name(self, request: TTSSynthesisRequest) -> str:
        if request.voice_id:
            candidate = request.voice_id.strip().removesuffix(".bin")
            if candidate in KOKORO_APPROVED_VOICES:
                return candidate
            if self._model_dir is not None and (self._model_dir / "voices" / f"{candidate}.bin").is_file():
                return candidate
        return KOKORO_DEFAULT_VOICES.get(request.language, "af_heart")

    def _resolve_model_dir(self) -> Path:
        offline = self._is_offline()
        if offline:
            apply_offline_env_guards(self._active_settings())
        try:
            return self._model_manager.resolve_verified_path(KOKORO_MODEL_ID, offline_mode=offline)
        except ConfigurationError as exc:
            if offline or self._session_factory is None:
                raise TTSError(f"Kokoro ONNX model unavailable: {exc}") from exc
            return self._model_manager.resolve_model_dir(KOKORO_MODEL_ID)

    def _load_session_sync(self) -> tuple[Any, Path, dict[str, int]]:
        model_dir = self._resolve_model_dir()

        vocab = dict(KOKORO_DEFAULT_VOCAB)
        tok_path = model_dir / "tokenizer.json"
        if tok_path.is_file():
            try:
                tok_data = json.loads(tok_path.read_text(encoding="utf-8"))
                model_vocab = tok_data.get("model", {}).get("vocab")
                if isinstance(model_vocab, dict) and model_vocab:
                    vocab = {str(k): int(v) for k, v in model_vocab.items()}
            except Exception:
                pass
        else:
            cfg_path = model_dir / "config.json"
            if cfg_path.is_file():
                try:
                    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                    cfg_vocab = cfg_data.get("vocab")
                    if isinstance(cfg_vocab, dict) and cfg_vocab:
                        vocab = {str(k): int(v) for k, v in cfg_vocab.items()}
                except Exception:
                    pass

        onnx_candidates = [
            model_dir / "onnx" / "model_quantized.onnx",
            model_dir / "onnx" / "model.onnx",
            model_dir / "model_quantized.onnx",
            model_dir / "model.onnx",
        ]
        onnx_path = next((p for p in onnx_candidates if p.is_file()), onnx_candidates[0])

        if self._session_factory is not None:
            session = self._session_factory(onnx_path)
            return session, model_dir, vocab

        if not onnx_path.is_file():
            raise TTSError(
                f"Kokoro ONNX model file not found at {onnx_path}. "
                f"Run 'vaaniflow models pull --model {KOKORO_MODEL_ID}'."
            )

        import onnxruntime as ort  # type: ignore[import-untyped]

        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        session = ort.InferenceSession(str(onnx_path), providers=providers)
        return session, model_dir, vocab

    async def _ensure_loaded(self) -> tuple[Any, Path, dict[str, int]]:
        if self._session is not None and self._model_dir is not None:
            return self._session, self._model_dir, self._vocab
        async with self._load_lock:
            if self._session is None:
                self._session, self._model_dir, self._vocab = await asyncio.to_thread(self._load_session_sync)
                log.info("kokoro_onnx_session_loaded", model_dir=str(self._model_dir))
        assert self._model_dir is not None
        return self._session, self._model_dir, self._vocab

    def _load_voice_embedding_sync(self, model_dir: Path, voice_name: str) -> np.ndarray:
        cached = self._voices_cache.get(voice_name)
        if cached is not None:
            return cached

        voice_path = model_dir / "voices" / f"{voice_name}.bin"
        if not voice_path.is_file():
            # Fallback to any available .bin in voices/
            voices_dir = model_dir / "voices"
            available = sorted(voices_dir.glob("*.bin")) if voices_dir.is_dir() else []
            if available:
                voice_path = available[0]
            else:
                raise TTSError(f"Kokoro voice embedding file not found: {voice_path}")

        raw_bytes = voice_path.read_bytes()
        arr = np.frombuffer(raw_bytes, dtype=np.float32)
        if arr.size < 256 or arr.size % 256 != 0:
            raise TTSError(f"Invalid Kokoro float32 voice buffer size ({arr.size} floats) in {voice_path.name}")
        reshaped = arr.reshape(-1, 256)
        self._voices_cache[voice_name] = reshaped
        return reshaped

    def _phonemize_english_sync(self, text: str, british: bool) -> str:
        try:
            import misaki.en  # type: ignore[import-not-found]

            if british:
                if self._en_g2p_gb is None:
                    self._en_g2p_gb = misaki.en.G2P(trf=False, british=True, fallback=None)
                phonemes, _ = self._en_g2p_gb(text)
            else:
                if self._en_g2p_us is None:
                    self._en_g2p_us = misaki.en.G2P(trf=False, british=False, fallback=None)
                phonemes, _ = self._en_g2p_us(text)
            if isinstance(phonemes, str) and phonemes.strip():
                return phonemes.strip()
        except Exception as exc:
            log.debug("misaki_en_g2p_fallback", error=str(exc))
        return english_fallback_to_ipa(text)

    async def _phonemize_hindi(self, text: str) -> str:
        espeak_bin = self._resolve_espeak_bin()
        if espeak_bin:
            try:
                rc, stdout, stderr = await run_subprocess_cancellable(
                    [espeak_bin, "-q", "--ipa=3", "-v", "hi", "--stdin"],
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
                        "espeak_hi_nonzero_exit",
                        returncode=rc,
                        stderr=stderr.decode(errors="replace")[:200],
                    )
            except Exception as exc:
                log.debug("espeak_hi_subprocess_failed", error=str(exc))
        return devanagari_to_ipa(text)

    async def _text_to_phonemes(self, text: str, language: str, voice_name: str) -> str:
        if language == "hi":
            return await self._phonemize_hindi(text)
        british = voice_name.startswith(("bf_", "bm_"))
        return await asyncio.to_thread(self._phonemize_english_sync, text, british)

    def _phonemes_to_token_chunks(self, phonemes: str, vocab: dict[str, int]) -> list[list[int]]:
        token_ids = [vocab[ch] for ch in phonemes if ch in vocab]
        if not token_ids:
            # Ensure non-empty valid input sequence if input text had only unsupported symbols
            space_id = vocab.get(" ", 16)
            token_ids = [space_id]
        chunks: list[list[int]] = []
        for i in range(0, len(token_ids), KOKORO_MAX_PHONEME_TOKENS):
            chunks.append(token_ids[i : i + KOKORO_MAX_PHONEME_TOKENS])
        return chunks

    def _run_onnx_sync(
        self,
        session: Any,
        voice_table: np.ndarray,
        token_chunks: list[list[int]],
        speed: float,
    ) -> np.ndarray:
        input_names = [inp.name for inp in session.get_inputs()]
        token_key = (
            "input_ids" if "input_ids" in input_names else ("tokens" if "tokens" in input_names else input_names[0])
        )
        style_key = "style" if "style" in input_names else ("ref_s" if "ref_s" in input_names else input_names[1])
        speed_key = "speed" if "speed" in input_names else None

        speed_val = float(np.clip(speed, 0.5, 2.0))
        audio_parts: list[np.ndarray] = []

        for chunk in token_chunks:
            padded = np.array([[0, *chunk, 0]], dtype=np.int64)
            style_idx = min(len(chunk), voice_table.shape[0] - 1)
            ref_s = voice_table[style_idx].astype(np.float32, copy=False).reshape(1, 256)

            feeds: dict[str, Any] = {
                token_key: padded,
                style_key: ref_s,
            }
            if speed_key is not None:
                feeds[speed_key] = np.array([speed_val], dtype=np.float32)

            outputs = session.run(None, feeds)
            waveform = np.asarray(outputs[0], dtype=np.float32).squeeze()
            if waveform.ndim > 1:
                waveform = waveform.reshape(-1)
            if waveform.size > 0:
                audio_parts.append(waveform)

        if not audio_parts:
            raise TTSError("Kokoro ONNX inference returned empty audio")
        return np.concatenate(audio_parts, axis=0) if len(audio_parts) > 1 else audio_parts[0]

    async def synthesize(self, request: TTSSynthesisRequest) -> TTSSynthesisResponse:
        if not self.supports_language(request.language):
            raise TTSError(f"KokoroTTSProvider does not support language {request.language!r}")
        if not request.text or not request.text.strip():
            raise TTSError("Cannot synthesize empty text")

        try:
            session, model_dir, vocab = await self._ensure_loaded()
            voice_name = self._resolve_voice_name(request)
            voice_table = await asyncio.to_thread(self._load_voice_embedding_sync, model_dir, voice_name)
            phonemes = await self._text_to_phonemes(request.text, request.language, voice_name)
            token_chunks = self._phonemes_to_token_chunks(phonemes, vocab)

            waveform = await asyncio.to_thread(
                self._run_onnx_sync,
                session,
                voice_table,
                token_chunks,
                request.speaking_rate,
            )
            wav_bytes, duration_ms = await asyncio.to_thread(encode_pcm16_wav, waveform, KOKORO_SAMPLE_RATE)
            return TTSSynthesisResponse(
                audio_bytes=wav_bytes,
                duration_ms=duration_ms,
                provider=self.provider_name,
            )
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(f"Kokoro synthesis failed: {exc}") from exc

    async def health_check(self) -> bool:
        try:
            await asyncio.to_thread(self._resolve_model_dir)
            return True
        except Exception:
            return False
