"""
Unit tests for IndicTrans2Provider (P1-09).
Covers all en <-> 10 Indic pairs, Indic <-> Indic (direct 1B & 2-hop 200M pivot),
CTranslate2 + Transformers safetensors backends, batching, and Probe 1 zero-egress.
"""

from __future__ import annotations

import hashlib
import json
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from vaaniflow.config import Settings
from vaaniflow.exceptions import TranslationError
from vaaniflow.models import SupportedLanguage
from vaaniflow.models_manager import ModelManager
from vaaniflow.providers.translation.indictrans2_provider import (
    FLORES_LANG_MAP,
    INDICTRANS2_SUPPORTED_LANGUAGES,
    IndicProcessor,
    IndicTrans2Provider,
)
from vaaniflow.runtime.hardware_profile import HardwareProfiler

ALL_INDIC_LANGS = ["hi", "bn", "te", "mr", "ta", "gu", "kn", "ml", "pa", "or"]


def _build_mt_manifest(tmp_path: Path, entries_spec: list[tuple[str, str]]) -> tuple[Path, Path]:
    models_dir = tmp_path / "models"
    models = []
    for model_id, weight_filename in entries_spec:
        mdir = models_dir / model_id
        mdir.mkdir(parents=True, exist_ok=True)
        payload = f"weights-{model_id}".encode("utf-8")
        (mdir / weight_filename).write_bytes(payload)
        fmt = "ctranslate2" if weight_filename == "model.bin" else "safetensors"
        models.append(
            {
                "id": model_id,
                "source": "huggingface",
                "repo_id": f"ai4bharat/{model_id}",
                "revision": "4" * 40,
                "files": [
                    {
                        "path": weight_filename,
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                ],
                "format": fmt,
                "license_spdx": "MIT",
                "commercial_safe": True,
                "tier": ["tier1", "tier2", "tier3"],
                "languages": ["en", *ALL_INDIC_LANGS],
                "role": "mt",
                "gated": True,
            }
        )

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "generated_at": "2026-12-19T00:00:00Z",
                "models": models,
            }
        ),
        encoding="utf-8",
    )
    return manifest_path, models_dir


class _FakeCT2Translator:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.batch_calls: list[list[list[str]]] = []

    def translate_batch(self, tokenized_batch: list[list[str]], **_kwargs):
        self.batch_calls.append(tokenized_batch)
        out = []
        for tokens in tokenized_batch:
            src_tag, tgt_tag = tokens[0], tokens[1]
            body = " ".join(tokens[2:])
            out.append(SimpleNamespace(hypotheses=[[f"[{self.model_id}:{src_tag}->{tgt_tag}]", body]]))
        return out


class _FakeCT2Tokenizer:
    def encode_pieces(self, text: str) -> list[str]:
        return text.split()

    def decode_pieces(self, pieces: list[str]) -> str:
        return " ".join(pieces)


def test_indictrans2_supported_languages_and_flores_map():
    assert INDICTRANS2_SUPPORTED_LANGUAGES == {"en", *ALL_INDIC_LANGS}
    assert len(FLORES_LANG_MAP) == 11
    assert FLORES_LANG_MAP["en"] == "eng_Latn"
    assert FLORES_LANG_MAP["or"] == "ory_Orya"

    pre = IndicProcessor.preprocess_batch(["  Hello   world!  "], "en", "or")
    assert pre == ["eng_Latn ory_Orya Hello world!"]
    post = IndicProcessor.postprocess_batch(["</s> eng_Latn ory_Orya  ନମସ୍ତେ । <pad>"], "or")
    assert post == ["ନମସ୍ତେ।"]


@pytest.mark.asyncio
@pytest.mark.parametrize("indic_lang", ALL_INDIC_LANGS)
async def test_indictrans2_en_to_indic_and_indic_to_en_all_10_languages_offline(
    indic_lang: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manifest_path, models_dir = _build_mt_manifest(
        tmp_path,
        [
            ("indictrans2-en-indic-dist-200m", "model.bin"),
            ("indictrans2-indic-en-dist-200m", "model.bin"),
        ],
    )
    cfg = Settings(
        offline_mode=True,
        models_dir=str(models_dir),
        model_manifest_path=str(manifest_path),
    )
    t1 = HardwareProfiler.detect(override_tier="tier1", gpu_backend_override="cpu", vram_gb_override=0.0)
    mgr = ModelManager(manifest_path=manifest_path, models_dir=models_dir, offline_mode=True)

    blocked_calls: list[str] = []

    def _deny_dns(host, *args, **kwargs):
        if host not in ("127.0.0.1", "localhost", "::1"):
            blocked_calls.append(f"getaddrinfo:{host}")
            raise OSError(f"Probe 1 blocked DNS: {host}")
        return socket.getaddrinfo.__wrapped__(host, *args, **kwargs)  # type: ignore[attr-defined]

    monkeypatch.setattr(socket, "getaddrinfo", _deny_dns)

    provider = IndicTrans2Provider(
        model_manager=mgr,
        hardware_profile=t1,
        app_settings=cfg,
        translator_factory=lambda _dir, mid, _backend: _FakeCT2Translator(mid),
        tokenizer_factory=lambda _dir, _mid: _FakeCT2Tokenizer(),
    )

    fwd = await provider.translate(
        "Hello",
        SupportedLanguage.ENGLISH,
        indic_lang,
        speaker_gender="Female",
        translation_mode="informal",
    )
    assert f"eng_Latn->{FLORES_LANG_MAP[indic_lang]}" in fwd
    assert "indictrans2-en-indic-dist-200m" in fwd

    bwd = await provider.translate(
        "नमस्ते",
        indic_lang,
        SupportedLanguage.ENGLISH,
    )
    assert f"{FLORES_LANG_MAP[indic_lang]}->eng_Latn" in bwd
    assert "indictrans2-indic-en-dist-200m" in bwd
    assert blocked_calls == []


@pytest.mark.asyncio
async def test_indictrans2_batching_and_2hop_pivot_vs_direct_1b(tmp_path):
    # Tier 1: 2-hop indic -> en -> indic via 200M models
    t1_dir = tmp_path / "t1"
    manifest_t1, models_t1 = _build_mt_manifest(
        t1_dir,
        [
            ("indictrans2-en-indic-dist-200m", "model.bin"),
            ("indictrans2-indic-en-dist-200m", "model.bin"),
        ],
    )
    cfg_t1 = Settings(
        offline_mode=True,
        models_dir=str(models_t1),
        model_manifest_path=str(manifest_t1),
    )
    t1 = HardwareProfiler.detect(override_tier="tier1", gpu_backend_override="cpu", vram_gb_override=0.0)
    mgr_t1 = ModelManager(manifest_path=manifest_t1, models_dir=models_t1, offline_mode=True)

    translators_t1: dict[str, _FakeCT2Translator] = {}

    def _factory_t1(_dir, mid, backend):
        assert backend == "ctranslate2"
        tr = _FakeCT2Translator(mid)
        translators_t1[mid] = tr
        return tr

    p_t1 = IndicTrans2Provider(
        model_manager=mgr_t1,
        hardware_profile=t1,
        app_settings=cfg_t1,
        translator_factory=_factory_t1,
        tokenizer_factory=lambda _dir, _mid: _FakeCT2Tokenizer(),
    )

    batch_out = await p_t1.translate_batch(["नमस्ते", "   ", "धन्यवाद"], "hi", "or")
    assert len(batch_out) == 3
    assert batch_out[1] == "   "
    assert "indictrans2-indic-en-dist-200m" in batch_out[0]
    assert "indictrans2-en-indic-dist-200m" in batch_out[0]
    # Single batched call per hop
    assert len(translators_t1["indictrans2-indic-en-dist-200m"].batch_calls) == 1
    assert len(translators_t1["indictrans2-en-indic-dist-200m"].batch_calls[0]) == 2

    # Tier 2: direct indic -> indic via 1B model
    t2_dir = tmp_path / "t2"
    manifest_t2, models_t2 = _build_mt_manifest(
        t2_dir,
        [("indictrans2-indic-indic-1b", "model.bin")],
    )
    cfg_t2 = Settings(
        offline_mode=True,
        models_dir=str(models_t2),
        model_manifest_path=str(manifest_t2),
    )
    t2 = HardwareProfiler.detect(override_tier="tier2", gpu_backend_override="cuda", vram_gb_override=6.0)
    mgr_t2 = ModelManager(manifest_path=manifest_t2, models_dir=models_t2, offline_mode=True)
    p_t2 = IndicTrans2Provider(
        model_manager=mgr_t2,
        hardware_profile=t2,
        app_settings=cfg_t2,
        translator_factory=lambda _dir, mid, _backend: _FakeCT2Translator(mid),
        tokenizer_factory=lambda _dir, _mid: _FakeCT2Tokenizer(),
    )

    direct_out = await p_t2.translate("नमस्ते", "hi", "or")
    assert "indictrans2-indic-indic-1b:hin_Deva->ory_Orya" in direct_out


@pytest.mark.asyncio
async def test_indictrans2_safetensors_backend_enforces_local_files_only(tmp_path):
    manifest_path, models_dir = _build_mt_manifest(
        tmp_path,
        [("indictrans2-en-indic-1b", "model.safetensors")],
    )
    cfg = Settings(
        offline_mode=True,
        models_dir=str(models_dir),
        model_manifest_path=str(manifest_path),
    )
    t2 = HardwareProfiler.detect(override_tier="tier2", gpu_backend_override="cuda", vram_gb_override=6.0)
    mgr = ModelManager(manifest_path=manifest_path, models_dir=models_dir, offline_mode=True)

    fake_model = MagicMock()
    fake_model.to.return_value = fake_model
    fake_model.generate.return_value = [[101, 102]]

    fake_tokenizer = MagicMock()
    fake_tokenizer.return_value = {"input_ids": MagicMock()}
    fake_tokenizer.batch_decode.return_value = ["ନମସ୍କାର"]

    provider = IndicTrans2Provider(
        model_manager=mgr,
        hardware_profile=t2,
        app_settings=cfg,
    )

    pytest.importorskip("transformers")
    with (
        patch(
            "transformers.AutoModelForSeq2SeqLM.from_pretrained",
            return_value=fake_model,
        ) as mock_model_load,
        patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=fake_tokenizer,
        ) as mock_tok_load,
    ):
        translated = await provider.translate("Hello", "en", "or")

    assert translated == "ନମସ୍କାର"
    _, model_kwargs = mock_model_load.call_args
    _, tok_kwargs = mock_tok_load.call_args
    assert model_kwargs["local_files_only"] is True
    assert model_kwargs["trust_remote_code"] is True
    assert tok_kwargs["local_files_only"] is True
    assert tok_kwargs["trust_remote_code"] is True


@pytest.mark.asyncio
async def test_indictrans2_uncached_or_unsupported_raises_translation_error(tmp_path):
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    empty_hf = tmp_path / "empty_hf"
    empty_hf.mkdir()
    cfg = Settings(
        offline_mode=True,
        models_dir=str(empty_models),
        model_manifest_path="models/manifest.json",
    )
    t1 = HardwareProfiler.detect(override_tier="tier1", gpu_backend_override="cpu", vram_gb_override=0.0)
    mgr = ModelManager(
        manifest_path="models/manifest.json",
        models_dir=empty_models,
        cache_dir=empty_hf,
        offline_mode=True,
    )
    provider = IndicTrans2Provider(model_manager=mgr, hardware_profile=t1, app_settings=cfg)

    assert await provider.health_check() is False

    with pytest.raises(TranslationError, match="does not support"):
        await provider.translate("Bonjour", "fr", "en")

    with pytest.raises(TranslationError, match="unavailable or failed SHA-256"):
        await provider.translate("Hello", "en", "hi")
