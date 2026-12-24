"""
IndicTrans2 local offline machine translation provider.
MIT-licensed ai4bharat/indictrans2 (200M distilled for Tier 1 / 1B for Tier 2-3),
supporting dual local backends (CTranslate2 INT8/FP16 + Transformers safetensors)
covering English and all 10 target Indian languages with zero outbound network calls.
"""

from __future__ import annotations

import asyncio
import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Literal

import structlog

from vaaniflow.config import Settings, settings
from vaaniflow.exceptions import ConfigurationError, TranslationError
from vaaniflow.models import SupportedLanguage
from vaaniflow.models_manager import ModelManager
from vaaniflow.providers.translation.base import BaseTranslationProvider
from vaaniflow.providers.translation.glossary import lock_glossary_terms, restore_glossary_terms
from vaaniflow.runtime.hardware_profile import HardwareProfile, HardwareProfiler, HardwareTier

log = structlog.get_logger(__name__)

INDICTRANS2_SUPPORTED_LANGUAGES: set[str] = {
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
    "or",
}

FLORES_LANG_MAP: dict[str, str] = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "bn": "ben_Beng",
    "te": "tel_Telu",
    "mr": "mar_Deva",
    "ta": "tam_Taml",
    "gu": "guj_Gujr",
    "kn": "kan_Knda",
    "ml": "mal_Mlym",
    "pa": "pan_Guru",
    "or": "ory_Orya",
}

_SPECIAL_TOKENS_RE = re.compile(r"</?(?:s|pad|unk)>")
_FLORES_TAG_PREFIX_RE = re.compile(r"^(?:[a-z]{3}_[A-Za-z]{4}\s+){1,2}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?।॥])")


class IndicProcessor:
    """
    Pure-Python IndicProcessor-compatible preprocessing and postprocessing.
    Avoids C++ IndicTransToolkit build dependencies on Windows while preserving
    IndicTrans2 `<src_tag> <tgt_tag> <normalized_text>` formatting.
    """

    @staticmethod
    def normalize_text(text: str) -> str:
        normalized = unicodedata.normalize("NFC", text)
        # Normalize non-breaking / zero-width spaces cleanly
        normalized = normalized.replace("\u00a0", " ").replace("\u200b", "")
        normalized = re.sub(r"\s+", " ", normalized).strip()
        return normalized

    @classmethod
    def preprocess_batch(
        cls,
        texts: list[str],
        src_lang: str,
        tgt_lang: str,
    ) -> list[str]:
        src_tag = FLORES_LANG_MAP[src_lang]
        tgt_tag = FLORES_LANG_MAP[tgt_lang]
        out: list[str] = []
        for item in texts:
            norm = cls.normalize_text(item)
            out.append(f"{src_tag} {tgt_tag} {norm}")
        return out

    @classmethod
    def postprocess_batch(
        cls,
        texts: list[str],
        tgt_lang: str,  # kept for API parity
    ) -> list[str]:
        _ = tgt_lang
        out: list[str] = []
        for item in texts:
            cleaned = _SPECIAL_TOKENS_RE.sub("", item)
            cleaned = cleaned.replace("\u2581", " ")
            cleaned = _FLORES_TAG_PREFIX_RE.sub("", cleaned.strip())
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
            cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
            out.append(unicodedata.normalize("NFC", cleaned))
        return out


@dataclass
class _LoadedMTEngine:
    model_id: str
    model_dir: Path
    backend: Literal["ctranslate2", "safetensors"]
    translator: Any
    tokenizer: Any
    target_tokenizer: Any | None = None
    device: str = "cpu"


class _SentencePieceDualTokenizer:
    """Thin SentencePiece wrapper supporting encode/decode for CTranslate2 IndicTrans2."""

    def __init__(self, src_sp: Any | None, tgt_sp: Any | None) -> None:
        self._src_sp = src_sp
        self._tgt_sp = tgt_sp or src_sp

    def encode_pieces(self, text: str) -> list[str]:
        parts = text.split(" ", 2)
        if len(parts) == 3 and parts[0] in FLORES_LANG_MAP.values() and parts[1] in FLORES_LANG_MAP.values():
            tags = [parts[0], parts[1]]
            body = parts[2]
        else:
            tags = []
            body = text

        if self._src_sp is not None:
            pieces = list(self._src_sp.encode(body, out_type=str))
        else:
            pieces = body.split()
        return [*tags, *pieces]

    def decode_pieces(self, pieces: list[str]) -> str:
        if self._tgt_sp is not None:
            return str(self._tgt_sp.decode(pieces))
        return "".join(pieces).replace("\u2581", " ").strip()


def _lang_code(lang: SupportedLanguage | str) -> str:
    return lang.value if isinstance(lang, Enum) else str(lang)


class IndicTrans2Provider(BaseTranslationProvider):
    """
    Local offline IndicTrans2 machine translation provider.
    Supports English <-> 10 Indian languages and Indic <-> Indic (direct 1B or 2-hop 200M).
    """

    provider_name = "indictrans2"

    def __init__(
        self,
        model_manager: ModelManager | None = None,
        hardware_profile: HardwareProfile | None = None,
        app_settings: Settings | None = None,
        device: str | None = None,
        compute_type: str | None = None,
        translator_factory: Callable[[Path, str, str], Any] | None = None,
        tokenizer_factory: Callable[[Path, str], Any] | None = None,
    ) -> None:
        self._model_manager = model_manager
        self._hardware_profile = hardware_profile
        self._app_settings = app_settings
        self._explicit_device = device
        self._explicit_compute_type = compute_type
        self._translator_factory = translator_factory
        self._tokenizer_factory = tokenizer_factory
        self._engines: dict[str, _LoadedMTEngine] = {}
        self._load_lock = asyncio.Lock()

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

    def _get_model_manager(self) -> ModelManager:
        if self._model_manager is not None:
            return self._model_manager
        cfg = self._cfg
        return ModelManager(
            manifest_path=cfg.model_manifest_path,
            models_dir=cfg.models_dir,
            offline_mode=bool(cfg.offline_mode),
        )

    def supports_language(self, language_code: str) -> bool:
        normalized = (language_code.value if hasattr(language_code, "value") else str(language_code)).strip().lower()
        return normalized in INDICTRANS2_SUPPORTED_LANGUAGES

    def _resolve_device_and_compute_type(self) -> tuple[str, str]:
        profile = self._get_hardware_profile()
        device = self._explicit_device or ("cuda" if profile.gpu_backend == "cuda" else "cpu")
        if self._explicit_compute_type is not None:
            compute_type = self._explicit_compute_type
        elif device == "cuda" and profile.tier == HardwareTier.TIER3:
            compute_type = "float16"
        else:
            compute_type = "int8"
        return device, compute_type

    def _resolve_model_id_for_direction(self, src_lang: str, tgt_lang: str) -> str:
        profile = self._get_hardware_profile()
        is_200m = profile.indictrans2_variant == "200m"
        if src_lang == "en" and tgt_lang != "en":
            return "indictrans2-en-indic-dist-200m" if is_200m else "indictrans2-en-indic-1b"
        if src_lang != "en" and tgt_lang == "en":
            return "indictrans2-indic-en-dist-200m" if is_200m else "indictrans2-indic-en-1b"
        return "indictrans2-indic-indic-1b"

    def _load_sentencepiece(self, sp_path: Path) -> Any:
        import sentencepiece as spm  # type: ignore[import-not-found]

        proc = spm.SentencePieceProcessor()
        proc.Load(str(sp_path))
        return proc

    def _load_ct2_tokenizer(self, model_dir: Path, model_id: str) -> Any:
        if self._tokenizer_factory is not None:
            return self._tokenizer_factory(model_dir, model_id)

        src_sp = None
        tgt_sp = None
        for name in ("model.SRC", "source.spm", "spiece.model"):
            cand = model_dir / name
            if cand.is_file():
                src_sp = self._load_sentencepiece(cand)
                break
        for name in ("model.TGT", "target.spm", "spiece.model"):
            cand = model_dir / name
            if cand.is_file():
                tgt_sp = self._load_sentencepiece(cand)
                break

        if src_sp is not None or tgt_sp is not None:
            return _SentencePieceDualTokenizer(src_sp, tgt_sp)

        if (model_dir / "tokenizer_config.json").is_file() or (model_dir / "dict.SRC.json").is_file():
            from transformers import AutoTokenizer

            # Manifest-verified local directory loaded strictly offline (local_files_only=True).
            return AutoTokenizer.from_pretrained(  # nosec B615
                str(model_dir),
                local_files_only=True,
                trust_remote_code=True,
            )

        return _SentencePieceDualTokenizer(None, None)

    def _load_engine_sync(self, model_id: str) -> _LoadedMTEngine:
        """Verify manifest path and load CT2 or Transformers safetensors backend synchronously."""
        mgr = self._get_model_manager()
        offline_mode = bool(self._cfg.offline_mode)
        try:
            model_dir = mgr.resolve_verified_path(model_id, offline_mode=offline_mode)
        except ConfigurationError as exc:
            raise TranslationError(
                f"IndicTrans2 model '{model_id}' is unavailable or failed SHA-256 verification: {exc}"
            ) from exc

        device, compute_type = self._resolve_device_and_compute_type()
        has_ct2 = (model_dir / "model.bin").is_file()
        has_safetensors = (model_dir / "model.safetensors").is_file() or (
            model_dir / "model.safetensors.index.json"
        ).is_file()

        if has_ct2:
            backend: Literal["ctranslate2", "safetensors"] = "ctranslate2"
        elif has_safetensors:
            backend = "safetensors"
        elif self._translator_factory is not None:
            backend = "ctranslate2"
        else:
            raise TranslationError(
                f"IndicTrans2 directory {model_dir} contains neither model.bin (CTranslate2) nor model.safetensors"
            )

        try:
            if backend == "ctranslate2":
                if self._translator_factory is not None:
                    translator = self._translator_factory(model_dir, model_id, "ctranslate2")
                else:
                    import ctranslate2

                    translator = ctranslate2.Translator(
                        str(model_dir),
                        device=device,
                        compute_type=compute_type,
                    )
                tokenizer = self._load_ct2_tokenizer(model_dir, model_id)
            else:
                if self._translator_factory is not None:
                    translator = self._translator_factory(model_dir, model_id, "safetensors")
                else:
                    from transformers import AutoModelForSeq2SeqLM

                    # Manifest-verified local directory loaded strictly offline (local_files_only=True).
                    translator = AutoModelForSeq2SeqLM.from_pretrained(  # nosec B615
                        str(model_dir),
                        local_files_only=True,
                        trust_remote_code=True,
                    )
                    if device == "cuda" and hasattr(translator, "to"):
                        translator = translator.to("cuda")
                    if hasattr(translator, "eval"):
                        translator.eval()

                if self._tokenizer_factory is not None:
                    tokenizer = self._tokenizer_factory(model_dir, model_id)
                else:
                    from transformers import AutoTokenizer

                    # Manifest-verified local directory loaded strictly offline (local_files_only=True).
                    tokenizer = AutoTokenizer.from_pretrained(  # nosec B615
                        str(model_dir),
                        local_files_only=True,
                        trust_remote_code=True,
                    )
        except TranslationError:
            raise
        except Exception as exc:
            raise TranslationError(f"Failed to load IndicTrans2 '{model_id}' ({backend}): {exc}") from exc

        log.info(
            "indictrans2_model_loaded",
            model_id=model_id,
            backend=backend,
            device=device,
            compute_type=compute_type if backend == "ctranslate2" else "native",
            offline_mode=offline_mode,
        )
        return _LoadedMTEngine(
            model_id=model_id,
            model_dir=model_dir,
            backend=backend,
            translator=translator,
            tokenizer=tokenizer,
            device=device,
        )

    async def _get_engine(self, model_id: str) -> _LoadedMTEngine:
        """Lazy-load a directional IndicTrans2 engine under asyncio.Lock off the event loop."""
        cached = self._engines.get(model_id)
        if cached is not None:
            return cached
        async with self._load_lock:
            cached = self._engines.get(model_id)
            if cached is not None:
                return cached
            engine = await asyncio.to_thread(self._load_engine_sync, model_id)
            self._engines[model_id] = engine
            return engine

    @staticmethod
    def _run_ct2_batch(engine: _LoadedMTEngine, preprocessed: list[str]) -> list[str]:
        tokenizer = engine.tokenizer
        tokenized: list[list[str]] = []
        for text in preprocessed:
            if hasattr(tokenizer, "encode_pieces"):
                tokenized.append(tokenizer.encode_pieces(text))
            elif hasattr(tokenizer, "tokenize"):
                tokenized.append(list(tokenizer.tokenize(text)))
            elif hasattr(tokenizer, "encode"):
                encoded = tokenizer.encode(text, out_type=str) if callable(tokenizer.encode) else []
                tokenized.append(list(encoded))
            else:
                tokenized.append(text.split())

        results = engine.translator.translate_batch(tokenized, beam_size=4)
        decoded: list[str] = []
        for item in results:
            if hasattr(item, "hypotheses") and item.hypotheses:
                hyp = item.hypotheses[0]
            elif isinstance(item, list):
                hyp = item
            else:
                decoded.append(str(item))
                continue

            if hasattr(tokenizer, "decode_pieces"):
                decoded.append(tokenizer.decode_pieces(hyp))
            elif hasattr(tokenizer, "convert_tokens_to_string"):
                decoded.append(str(tokenizer.convert_tokens_to_string(hyp)))
            elif hasattr(tokenizer, "decode"):
                decoded.append(str(tokenizer.decode(hyp)))
            else:
                decoded.append(" ".join(str(t) for t in hyp))
        return decoded

    @staticmethod
    def _run_safetensors_batch(engine: _LoadedMTEngine, preprocessed: list[str]) -> list[str]:
        tokenizer = engine.tokenizer
        model = engine.translator

        encoded = tokenizer(
            preprocessed,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        if engine.device == "cuda" and isinstance(encoded, dict):
            encoded = {k: v.to("cuda") if hasattr(v, "to") else v for k, v in encoded.items()}

        try:
            import torch

            ctx: Any = torch.no_grad()
        except Exception:
            from contextlib import nullcontext

            ctx = nullcontext()

        with ctx:
            generated = model.generate(
                **encoded,
                max_new_tokens=256,
                num_beams=4,
                use_cache=True,
            )

        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        return [str(x) for x in decoded]

    def _infer_batch_sync(
        self,
        engine: _LoadedMTEngine,
        texts: list[str],
        src_lang: str,
        tgt_lang: str,
    ) -> list[str]:
        preprocessed = IndicProcessor.preprocess_batch(texts, src_lang, tgt_lang)
        if engine.backend == "ctranslate2":
            raw_outputs = self._run_ct2_batch(engine, preprocessed)
        else:
            raw_outputs = self._run_safetensors_batch(engine, preprocessed)
        return IndicProcessor.postprocess_batch(raw_outputs, tgt_lang)

    async def _translate_direct_batch(
        self,
        texts: list[str],
        src_lang: str,
        tgt_lang: str,
        model_id: str,
    ) -> list[str]:
        engine = await self._get_engine(model_id)
        return await asyncio.to_thread(
            self._infer_batch_sync,
            engine,
            texts,
            src_lang,
            tgt_lang,
        )

    async def translate(
        self,
        text: str,
        source_language: SupportedLanguage | str,
        target_language: SupportedLanguage | str,
        speaker_gender: str | None = None,
        translation_mode: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Translate a single string locally via IndicTrans2."""
        _ = (speaker_gender, translation_mode, kwargs)
        if not text or not text.strip():
            return text
        results = await self.translate_batch(
            [text],
            source_language=source_language,
            target_language=target_language,
            speaker_gender=speaker_gender,
            translation_mode=translation_mode,
            **kwargs,
        )
        return results[0]

    async def translate_batch(
        self,
        texts: list[str],
        source_language: SupportedLanguage | str,
        target_language: SupportedLanguage | str,
        speaker_gender: str | None = None,
        translation_mode: str | None = None,
        **kwargs: Any,
    ) -> list[str]:
        """Translate a batch of texts locally with zero outbound network calls."""
        _ = (speaker_gender, translation_mode, kwargs)
        src_lang = _lang_code(source_language).strip().lower()
        tgt_lang = _lang_code(target_language).strip().lower()

        if not self.supports_language(src_lang):
            raise TranslationError(f"IndicTrans2 does not support source language '{src_lang}'")
        if not self.supports_language(tgt_lang):
            raise TranslationError(f"IndicTrans2 does not support target language '{tgt_lang}'")

        if not texts or src_lang == tgt_lang:
            return list(texts)

        non_empty_indices = [idx for idx, item in enumerate(texts) if item and item.strip()]
        if not non_empty_indices:
            return list(texts)

        active_glossary = kwargs.get("glossary")
        locked_pairs = [lock_glossary_terms(texts[idx], active_glossary) for idx in non_empty_indices]
        payload = [p[0] for p in locked_pairs]
        profile = self._get_hardware_profile()

        if src_lang == "en" or tgt_lang == "en":
            model_id = self._resolve_model_id_for_direction(src_lang, tgt_lang)
            translated_payload = await self._translate_direct_batch(payload, src_lang, tgt_lang, model_id)
        else:
            # Indic <-> Indic: direct 1B on Tier 2/3 when present; 2-hop pivot via English on Tier 1 or fallback
            use_direct_1b = profile.indictrans2_variant != "200m"
            translated_payload = []
            if use_direct_1b:
                try:
                    translated_payload = await self._translate_direct_batch(
                        payload, src_lang, tgt_lang, "indictrans2-indic-indic-1b"
                    )
                except TranslationError as direct_exc:
                    log.info(
                        "indictrans2_direct_indic_unavailable_pivoting_via_en",
                        src_lang=src_lang,
                        tgt_lang=tgt_lang,
                        reason=str(direct_exc),
                    )
                    use_direct_1b = False

            if not use_direct_1b:
                indic_en_id = self._resolve_model_id_for_direction(src_lang, "en")
                en_indic_id = self._resolve_model_id_for_direction("en", tgt_lang)
                english_mid = await self._translate_direct_batch(payload, src_lang, "en", indic_en_id)
                translated_payload = await self._translate_direct_batch(english_mid, "en", tgt_lang, en_indic_id)

        output = list(texts)
        for idx, translated_text, pair in zip(non_empty_indices, translated_payload, locked_pairs, strict=True):
            output[idx] = restore_glossary_terms(translated_text, pair[1])
        return output

    async def health_check(self) -> bool:
        """Verify offline IndicTrans2 manifest and at least one verified local model."""
        if self._engines:
            return True

        def _check_sync() -> bool:
            mgr = self._get_model_manager()
            offline_mode = bool(self._cfg.offline_mode)
            manifest = mgr.load_manifest()
            mt_ids = [m.id for m in manifest.models if m.role == "mt"]
            for mid in mt_ids:
                try:
                    mgr.resolve_verified_path(mid, offline_mode=offline_mode)
                    return True
                except ConfigurationError:
                    continue
            return False

        try:
            return await asyncio.to_thread(_check_sync)
        except Exception:
            return False
