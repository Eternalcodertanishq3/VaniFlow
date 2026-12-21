"""
Unit tests for Phase 4 M1: config guards, enums, cost rates, manifest schema,
ModelManager verification/pull/cache, .tar.zst archive safety, and CLI.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path
from unittest.mock import patch

import pytest
import zstandard as zstd
from pydantic import ValidationError

from vaaniflow import cli
from vaaniflow.config import (
    Settings,
    apply_offline_env_guards,
    resolve_whisper_model_size,
)
from vaaniflow.cost import CostTracker
from vaaniflow.exceptions import ConfigurationError
from vaaniflow.models import (
    DubbingJobConfig,
    DubbingJobRequest,
    SupportedLanguage,
    TranscriptionProvider,
    TranslationProvider,
    TTSProvider,
)
from vaaniflow.models_manager import (
    ModelManager,
    ModelManifest,
    export_bundle,
    import_bundle,
)
from vaaniflow.runtime.hardware_profile import HardwareProfiler


def _write_test_file(path: Path, data: bytes) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {
        "path": path.name,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _make_manifest(models: list[dict]) -> dict:
    return {
        "schema_version": "1.0.0",
        "generated_at": "2026-12-19T00:00:00Z",
        "models": models,
    }


# ---------------------------------------------------------------------------
# Config, Enums & CostTracker Tests
# ---------------------------------------------------------------------------


def test_offline_mode_defaults_false_and_does_not_mutate_env(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    monkeypatch.delenv("HF_DATASETS_OFFLINE", raising=False)

    cfg = Settings()
    assert cfg.offline_mode is False
    apply_offline_env_guards(cfg)

    import os

    assert "HF_HUB_OFFLINE" not in os.environ
    assert "TRANSFORMERS_OFFLINE" not in os.environ
    assert "HF_DATASETS_OFFLINE" not in os.environ


def test_apply_offline_env_guards_sets_zero_egress_vars(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    monkeypatch.delenv("HF_DATASETS_OFFLINE", raising=False)
    monkeypatch.delenv("TORCH_HOME", raising=False)

    cfg = Settings(offline_mode=True, models_dir=str(tmp_path / "models"))
    apply_offline_env_guards(cfg)

    import os

    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert os.environ["HF_DATASETS_OFFLINE"] == "1"
    assert os.environ["TORCH_HOME"] == str(Path(cfg.models_dir) / "torch_cache")


def test_hardware_tier_validation_and_whisper_size_resolution(monkeypatch):
    monkeypatch.delenv("WHISPER_MODEL_SIZE", raising=False)

    assert Settings(hardware_tier="TIER2").hardware_tier == "tier2"
    with pytest.raises(ValidationError):
        Settings(hardware_tier="tier99")

    t1 = HardwareProfiler.detect(override_tier="tier1", gpu_backend_override="cpu", vram_gb_override=0.0)
    t2 = HardwareProfiler.detect(override_tier="tier2", gpu_backend_override="cuda", vram_gb_override=6.0)

    default_cfg = Settings()
    assert resolve_whisper_model_size(default_cfg, t1) == "small"
    assert resolve_whisper_model_size(default_cfg, t2) == "large-v3-turbo"

    explicit_base_cfg = Settings(whisper_model_size="base")
    assert resolve_whisper_model_size(explicit_base_cfg, t2) == "base"


def test_models_enums_preserve_defaults_and_add_local_providers():
    default_cfg = DubbingJobConfig(target_language=SupportedLanguage.HINDI)
    assert default_cfg.source_language == SupportedLanguage.AUTO
    assert default_cfg.tts_provider == TTSProvider.SARVAM
    assert default_cfg.translation_provider == TranslationProvider.SARVAM
    assert default_cfg.transcription_provider == TranscriptionProvider.WHISPER

    req = DubbingJobRequest(
        target_language=SupportedLanguage.HINDI,
        translation_provider=TranslationProvider.INDICTRANS2,
        transcription_provider=TranscriptionProvider.INDIC_CONFORMER,
        tts_provider=TTSProvider.INDIC_PARLER,
    )
    mapped = req.to_config()
    assert mapped.translation_provider == TranslationProvider.INDICTRANS2
    assert mapped.transcription_provider == TranscriptionProvider.INDIC_CONFORMER
    assert mapped.tts_provider == TTSProvider.INDIC_PARLER

    # Omitted optional fields still map to legacy defaults
    legacy_req = DubbingJobRequest(target_language=SupportedLanguage.TAMIL)
    legacy_cfg = legacy_req.to_config()
    assert legacy_cfg.translation_provider == TranslationProvider.SARVAM
    assert legacy_cfg.transcription_provider == TranscriptionProvider.WHISPER


def test_cost_tracker_reports_zero_for_local_providers():
    tracker = CostTracker.create_isolated()
    tracker.record_translation_call("indictrans2", 10)
    tracker.record_tts_call("indic_parler", 5)
    tracker.record_tts_call("kokoro", 3)
    tracker.record_tts_call("piper", 2)

    snap = tracker.get_snapshot()
    assert snap["cost_optimization"]["estimated_translation_spent_usd"] == 0.0
    assert snap["tts_costs"]["indic_parler"]["estimated_cost_usd"] == 0.0
    assert snap["tts_costs"]["kokoro"]["estimated_cost_usd"] == 0.0
    assert snap["tts_costs"]["piper"]["estimated_cost_usd"] == 0.0


# ---------------------------------------------------------------------------
# Manifest Schema & Security Tests
# ---------------------------------------------------------------------------


def test_repo_manifest_is_valid_commercial_safe_and_immutable():
    manifest_path = Path("models/manifest.json")
    assert manifest_path.is_file()

    mgr = ModelManager(manifest_path=manifest_path)
    manifest = mgr.load_manifest()
    assert len(manifest.models) >= 17

    for entry in manifest.models:
        assert entry.commercial_safe is True
        assert len(entry.revision) == 40
        assert entry.revision not in {"main", "master"}
        assert "nc" not in entry.license_spdx.lower().split("-")

    for uk_id in (
        "piper-en-gb-cori-medium",
        "piper-en-gb-alba-medium",
        "piper-en-gb-aru-medium",
    ):
        entry = manifest.get_model(uk_id)
        assert entry.commercial_safe is True
        assert entry.license_spdx == "CC-BY-4.0"
        paths = {f.path for f in entry.files}
        assert any(p.endswith(".onnx") for p in paths)
        assert any(p.endswith(".onnx.json") for p in paths)

    for it_id in (
        "indictrans2-en-indic-dist-200m",
        "indictrans2-indic-en-dist-200m",
        "indictrans2-en-indic-1b",
        "indictrans2-indic-en-1b",
        "indictrans2-indic-indic-1b",
    ):
        it_paths = {f.path for f in manifest.get_model(it_id).files}
        assert {
            "model.safetensors",
            "config.json",
            "generation_config.json",
            "tokenizer_config.json",
            "dict.SRC.json",
            "dict.TGT.json",
            "configuration_indictrans.py",
            "modeling_indictrans.py",
            "tokenization_indictrans.py",
        }.issubset(it_paths)

    ip_paths = {f.path for f in manifest.get_model("indic-parler-tts").files}
    assert {
        "model.safetensors",
        "tokenizer.model",
        "config.json",
        "generation_config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "preprocessor_config.json",
    }.issubset(ip_paths)


def test_verify_git_blob_sha1_detects_one_byte_corruption(tmp_path):
    models_dir = tmp_path / "models"
    cfg_path = models_dir / "gated-mt" / "config.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    payload = b'{"model_type": "indictrans"}'
    cfg_path.write_bytes(payload)
    blob_sha1 = hashlib.sha1(f"blob {len(payload)}\0".encode("ascii") + payload).hexdigest()

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            _make_manifest(
                [
                    {
                        "id": "gated-mt",
                        "source": "huggingface",
                        "repo_id": "ai4bharat/demo",
                        "revision": "5" * 40,
                        "files": [
                            {
                                "path": "config.json",
                                "bytes": len(payload),
                                "git_blob_sha1": blob_sha1,
                            }
                        ],
                        "format": "safetensors",
                        "license_spdx": "MIT",
                        "commercial_safe": True,
                        "tier": ["tier1"],
                        "languages": ["en", "hi"],
                        "role": "mt",
                    }
                ]
            )
        ),
        encoding="utf-8",
    )

    mgr = ModelManager(manifest_path=manifest_path, models_dir=models_dir)
    assert mgr.verify(require_present=True).passed is True

    # Flip 1 byte in config.json (same length) -> fails git_blob_sha1 check
    cfg_path.write_bytes(b'{"model_type": "indictranz"}')
    report = mgr.verify(require_present=True)
    assert report.passed is False
    assert "gated-mt" in report.failed_model_ids


@pytest.mark.parametrize(
    "bad_patch",
    [
        {"revision": "main"},
        {"revision": "abc123"},
        {"commercial_safe": False},
        {"license_spdx": "CC-BY-NC-4.0"},
        {"license_spdx": "CPML-NC"},
        {"license_spdx": "GPL-3.0"},
        {"license_spdx": "All Rights Reserved"},
        {"files": [{"path": "weights.pth", "bytes": 10, "sha256": "a" * 64}]},
        {"files": [{"path": "weights.pt", "bytes": 10, "sha256": "a" * 64}]},
        {"files": [{"path": "weights.pkl", "bytes": 10, "sha256": "a" * 64}]},
        {"files": [{"path": "pytorch_model.bin", "bytes": 10, "sha256": "a" * 64}]},
        {"files": [{"path": "../escape.safetensors", "bytes": 10, "sha256": "a" * 64}]},
    ],
)
def test_manifest_schema_rejects_unsafe_licenses_mutable_revs_and_pickles(bad_patch):
    base = {
        "id": "demo-model",
        "source": "huggingface",
        "repo_id": "org/demo",
        "revision": "a" * 40,
        "files": [{"path": "model.safetensors", "bytes": 128, "sha256": "b" * 64}],
        "format": "safetensors",
        "license_spdx": "MIT",
        "commercial_safe": True,
        "tier": ["tier1"],
        "languages": ["en", "hi"],
        "role": "mt",
    }
    base.update(bad_patch)
    with pytest.raises(ValidationError):
        ModelManifest.model_validate(_make_manifest([base]))


def test_manifest_schema_allows_ct2_bin_and_kokoro_voices_bin():
    ct2 = {
        "id": "faster-whisper-small",
        "source": "huggingface",
        "repo_id": "Systran/faster-whisper-small",
        "revision": "536b0662742c02347bc0e980a01041f333bce120",
        "files": [{"path": "model.bin", "bytes": 128, "sha256": "b" * 64}],
        "format": "ctranslate2",
        "license_spdx": "MIT",
        "commercial_safe": True,
        "tier": ["tier1"],
        "languages": ["en"],
        "role": "asr",
    }
    kokoro = {
        "id": "kokoro-82m-onnx",
        "source": "huggingface",
        "repo_id": "onnx-community/Kokoro-82M-v1.0-ONNX",
        "revision": "1939ad2a8e416c0acfeecc08a694d14ef25f2231",
        "files": [
            {"path": "onnx/model_quantized.onnx", "bytes": 256, "sha256": "c" * 64},
            {"path": "voices/af_heart.bin", "bytes": 64, "sha256": "d" * 64},
        ],
        "format": "onnx",
        "license_spdx": "Apache-2.0",
        "commercial_safe": True,
        "tier": ["tier1"],
        "languages": ["en", "hi"],
        "role": "tts",
    }
    manifest = ModelManifest.model_validate(_make_manifest([ct2, kokoro]))
    assert len(manifest.models) == 2


# ---------------------------------------------------------------------------
# Verification, Corruption Detection, Pull & Runtime Cache Tests
# ---------------------------------------------------------------------------


def test_verify_detects_one_byte_corruption_and_cli_exits_nonzero(tmp_path):
    models_dir = tmp_path / "models"
    weights_path = models_dir / "tiny-mt" / "model.safetensors"
    file_meta = _write_test_file(weights_path, b"valid-safetensors-payload-123456")

    manifest_path = tmp_path / "manifest.json"
    manifest_data = _make_manifest(
        [
            {
                "id": "tiny-mt",
                "source": "huggingface",
                "repo_id": "org/tiny-mt",
                "revision": "1" * 40,
                "files": [file_meta],
                "format": "safetensors",
                "license_spdx": "MIT",
                "commercial_safe": True,
                "tier": ["tier1"],
                "languages": ["en", "hi"],
                "role": "mt",
            }
        ]
    )
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")

    # Passes when valid
    assert (
        cli.main(
            [
                "models",
                "verify",
                "--manifest",
                str(manifest_path),
                "--models-dir",
                str(models_dir),
                "--strict",
            ]
        )
        == 0
    )
    assert (models_dir / "installed.lock").is_file()

    # Corrupt exactly 1 byte
    raw = bytearray(weights_path.read_bytes())
    raw[5] ^= 0x01
    weights_path.write_bytes(bytes(raw))

    mgr = ModelManager(manifest_path=manifest_path, models_dir=models_dir)
    report = mgr.verify(require_present=True)
    assert report.passed is False
    assert "tiny-mt" in report.failed_model_ids
    assert (
        cli.main(
            [
                "models",
                "verify",
                "--manifest",
                str(manifest_path),
                "--models-dir",
                str(models_dir),
            ]
        )
        == 1
    )


def test_verify_checks_hf_hub_cache_and_resolve_verified_path_fast_path(tmp_path):
    hf_cache = tmp_path / "hf_cache"
    models_dir = tmp_path / "models"
    rev = "2" * 40
    snap_dir = hf_cache / "models--org--cached-asr" / "snapshots" / rev
    payload = b"ctranslate2-weights-data"
    file_meta = _write_test_file(snap_dir / "model.bin", payload)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            _make_manifest(
                [
                    {
                        "id": "cached-asr",
                        "source": "huggingface",
                        "repo_id": "org/cached-asr",
                        "revision": rev,
                        "files": [file_meta],
                        "format": "ctranslate2",
                        "license_spdx": "MIT",
                        "commercial_safe": True,
                        "tier": ["tier1"],
                        "languages": ["en"],
                        "role": "asr",
                    }
                ]
            )
        ),
        encoding="utf-8",
    )

    mgr = ModelManager(
        manifest_path=manifest_path,
        models_dir=models_dir,
        cache_dir=hf_cache,
        offline_mode=True,
    )
    resolved = mgr.resolve_verified_path("cached-asr", offline_mode=True)
    assert resolved == snap_dir

    # Second call uses runtime stat cache without re-hashing
    with patch("vaaniflow.models_manager.manager.compute_sha256") as mock_hash:
        resolved_again = mgr.resolve_verified_path("cached-asr", offline_mode=True)
        assert resolved_again == snap_dir
        mock_hash.assert_not_called()

    # Fresh manager instance uses installed.lock without re-hashing when mtime+size unchanged
    fresh_mgr = ModelManager(
        manifest_path=manifest_path,
        models_dir=models_dir,
        cache_dir=hf_cache,
        offline_mode=True,
    )
    with patch("vaaniflow.models_manager.manager.compute_sha256") as mock_hash:
        assert fresh_mgr.resolve_verified_path("cached-asr", offline_mode=True) == snap_dir
        mock_hash.assert_not_called()

    # Corrupt 1 byte in HF cache -> verify() fails
    (snap_dir / "model.bin").write_bytes(b"X" + payload[1:])
    assert mgr.verify(require_present=False).passed is False


def test_pull_blocked_offline_and_converts_htdemucs_safetensors(tmp_path):
    import torch

    buf = io.BytesIO()
    torch.save({"encoder.weight": torch.ones(2, 2)}, buf)
    th_bytes = buf.getvalue()

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            _make_manifest(
                [
                    {
                        "id": "htdemucs",
                        "source": "direct",
                        "repo_id": "facebookresearch/demucs",
                        "download_url": "https://example.com/htdemucs.th",
                        "revision": "3" * 40,
                        "files": [
                            {
                                "path": "955717e8-8726e21a.th",
                                "bytes": len(th_bytes),
                                "sha256": hashlib.sha256(th_bytes).hexdigest(),
                            }
                        ],
                        "format": "safetensors",
                        "license_spdx": "MIT",
                        "commercial_safe": True,
                        "tier": ["tier1"],
                        "languages": ["en"],
                        "role": "separation",
                        "isolated_weights_only": True,
                    }
                ]
            )
        ),
        encoding="utf-8",
    )

    offline_mgr = ModelManager(
        manifest_path=manifest_path, models_dir=tmp_path / "models", offline_mode=True
    )
    with pytest.raises(ConfigurationError, match="OFFLINE_MODE=true"):
        offline_mgr.pull(tier="tier1")

    online_mgr = ModelManager(
        manifest_path=manifest_path, models_dir=tmp_path / "models", offline_mode=False
    )

    class _FakeStreamResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_bytes(self, chunk_size=1024):
            yield th_bytes

    with patch("vaaniflow.models_manager.manager.httpx.stream", return_value=_FakeStreamResp()):
        pulled = online_mgr.pull(tier="tier1")

    assert len(pulled) == 1
    assert (tmp_path / "models" / "htdemucs" / "htdemucs.safetensors").is_file()


# ---------------------------------------------------------------------------
# Bundle Export / Import & CWE-22 Traversal Protection Tests
# ---------------------------------------------------------------------------


def test_export_and_import_bundle_roundtrip(tmp_path):
    src_models = tmp_path / "src_models"
    meta = _write_test_file(src_models / "kokoro-82m-onnx" / "onnx" / "model_quantized.onnx", b"onnx-bytes")
    meta["path"] = "onnx/model_quantized.onnx"

    manifest = ModelManifest.model_validate(
        _make_manifest(
            [
                {
                    "id": "kokoro-82m-onnx",
                    "source": "huggingface",
                    "repo_id": "onnx-community/Kokoro-82M-v1.0-ONNX",
                    "revision": "4" * 40,
                    "files": [meta],
                    "format": "onnx",
                    "license_spdx": "Apache-2.0",
                    "commercial_safe": True,
                    "tier": ["tier1"],
                    "languages": ["en", "hi"],
                    "role": "tts",
                }
            ]
        )
    )

    bundle_path = tmp_path / "bundle.tar.zst"
    export_bundle(manifest, src_models, bundle_path, tier="tier1")
    assert bundle_path.is_file()

    dst_models = tmp_path / "dst_models"
    report = import_bundle(bundle_path, dst_models)
    assert report.passed is True
    assert "kokoro-82m-onnx" in report.verified_model_ids
    assert (dst_models / "kokoro-82m-onnx" / "onnx" / "model_quantized.onnx").read_bytes() == b"onnx-bytes"


@pytest.mark.parametrize(
    "evil_name,is_symlink",
    [
        ("../../outside.txt", False),
        ("/etc/passwd", False),
        ("kokoro-82m-onnx/../../escape.bin", False),
        ("evil_link", True),
    ],
)
def test_import_bundle_blocks_cwe22_traversal_and_symlinks(tmp_path, evil_name, is_symlink):
    evil_bundle = tmp_path / "evil.tar.zst"
    cctx = zstd.ZstdCompressor()
    with evil_bundle.open("wb") as raw_out:
        with cctx.stream_writer(raw_out) as zst_out:
            with tarfile.open(fileobj=zst_out, mode="w|") as tar:
                info = tarfile.TarInfo(name=evil_name)
                if is_symlink:
                    info.type = tarfile.SYMTYPE
                    info.linkname = "/etc/passwd"
                    tar.addfile(info)
                else:
                    payload = b"pwned"
                    info.size = len(payload)
                    tar.addfile(info, io.BytesIO(payload))

    dst_models = tmp_path / "dst_models"
    with pytest.raises(ConfigurationError):
        import_bundle(evil_bundle, dst_models)
    assert not (tmp_path / "outside.txt").exists()
