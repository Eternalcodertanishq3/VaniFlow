"""Unit tests for vaaniflow-bench fixtures, runner guards, scoring, reporting, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
import soundfile as sf

from vaaniflow.bench.cli import main as bench_main
from vaaniflow.bench.fixtures import build_starter_manifest, generate_synthetic_separation_fixture
from vaaniflow.bench.report import aggregate_results, compare_profiles, render_json, render_markdown
from vaaniflow.bench.runners import (
    BenchmarkRunner,
    BenchRunOptions,
    capture_hardware_snapshot,
    detect_local_capabilities,
    score_prediction_records,
)
from vaaniflow.bench.schema import (
    BenchClipSpec,
    BenchDatasetManifest,
    BenchLanguage,
    BenchmarkReport,
    BenchProfile,
)
from vaaniflow.config import Settings


class TestFixturesAndManifest:
    def test_starter_manifest_covers_all_six_languages(self, tmp_path: Path) -> None:
        manifest_path = build_starter_manifest(tmp_path / "starter", include_synthetic_separation=True, duration_s=2.0)
        assert manifest_path.is_file()
        manifest = BenchDatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        langs = {c.language for c in manifest.clips}
        assert {
            BenchLanguage.EN,
            BenchLanguage.HI,
            BenchLanguage.TA,
            BenchLanguage.BN,
            BenchLanguage.OR,
            BenchLanguage.HINGLISH,
        }.issubset(langs)

        synth = [c for c in manifest.clips if c.is_synthetic_media]
        assert len(synth) == 2
        for clip in synth:
            assert clip.media_path is not None and (manifest_path.parent / clip.media_path).is_file()
            assert clip.clean_vocals_path is not None and (manifest_path.parent / clip.clean_vocals_path).is_file()
            assert clip.clean_ambient_path is not None and (manifest_path.parent / clip.clean_ambient_path).is_file()

    def test_synthetic_fixture_is_deterministic(self, tmp_path: Path) -> None:
        d1 = tmp_path / "a"
        d2 = tmp_path / "b"
        c1 = generate_synthetic_separation_fixture(d1, duration_s=1.0, sample_rate=16000, seed=7)
        c2 = generate_synthetic_separation_fixture(d2, duration_s=1.0, sample_rate=16000, seed=7)
        assert c1.is_synthetic_media is True
        a1, sr1 = sf.read(str(d1 / str(c1.media_path)))
        a2, sr2 = sf.read(str(d2 / str(c2.media_path)))
        assert sr1 == sr2 == 16000
        assert np.array_equal(a1, a2)


class TestSecurityAndHardwareSnapshot:
    def test_hardware_snapshot_never_exposes_secret_values(self, monkeypatch: pytest.MonkeyPatch) -> None:
        secret = "sk_live_SUPER_SECRET_BENCH_TOKEN_987654"
        monkeypatch.setenv("SARVAM_API_KEY", secret)
        cfg = Settings(_env_file=None, sarvam_api_key=secret)
        snap = capture_hardware_snapshot(offline_mode_enforced=True, cloud_opt_in=False, cfg=cfg)
        dumped = json.dumps(snap.model_dump(mode="json"))
        assert secret not in dumped
        assert snap.provider_keys_present["SARVAM_API_KEY"] is True

    def test_detect_local_capabilities_returns_expected_keys(self) -> None:
        caps = detect_local_capabilities(cfg=Settings(_env_file=None))
        assert "hardware" in caps
        assert "packages" in caps
        assert "hf_cache" in caps
        assert caps["packages"]["numpy"] is True


class TestRunnerBehavior:
    async def test_offline_run_spectral_and_timing_produces_strict_json(self, tmp_path: Path) -> None:
        manifest_path = build_starter_manifest(tmp_path / "ds", include_synthetic_separation=True, duration_s=1.5)
        manifest = BenchDatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        # Restrict to first synthetic clip for fast unit test
        manifest.clips = [manifest.clips[0]]

        runner = BenchmarkRunner(
            BenchRunOptions(
                profiles=[BenchProfile.OFFLINE],
                stages={"separation", "timing"},
                separator="spectral",
                offline_mode_enforced=True,
                allow_cloud=False,
                settings_override=Settings(_env_file=None, offline_mode=True),
            )
        )
        report = await runner.run_manifest(manifest, manifest_path=manifest_path)
        assert report.contains_synthetic_media is True
        assert len(report.results) == 1
        rec = report.results[0]
        assert rec.separator_backend == "spectral-stft"
        assert rec.sdr_vocals_db.status == "measured"
        assert rec.si_sdr_vocals_db.status == "measured"
        assert rec.sep_rtf.status == "measured"
        assert rec.timing_drift_ms.status == "measured"

        js = render_json(report)
        parsed = json.loads(js)
        assert parsed["schema_version"] == "1.0.0"

        md = render_markdown(report)
        assert "Synthetic Fixtures" in md
        assert "spectral-stft" in md

    async def test_odia_on_whisper_honestly_unavailable(self, tmp_path: Path) -> None:
        wav_path = tmp_path / "odia.wav"
        sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000)
        manifest = BenchDatasetManifest(
            name="odia-test",
            clips=[
                BenchClipSpec(
                    clip_id="or_1",
                    language=BenchLanguage.OR,
                    target_language="en",
                    media_path=wav_path.name,
                    reference_transcript="ଆଜି ଆମେ ଓଡ଼ିଆ ପରୀକ୍ଷା କରୁଛୁ।",
                )
            ],
        )
        runner = BenchmarkRunner(
            BenchRunOptions(
                profiles=[BenchProfile.OFFLINE],
                stages={"asr"},
                offline_mode_enforced=True,
                settings_override=Settings(_env_file=None, offline_mode=True),
            )
        )
        report = await runner.run_manifest(manifest, manifest_path=tmp_path / "manifest.json")
        rec = report.results[0]
        assert rec.wer.status == "unavailable"
        assert rec.wer.reason is not None and "Odia" in rec.wer.reason

    async def test_offline_guard_blocks_cloud_mt_even_when_key_set(self, tmp_path: Path) -> None:
        manifest = BenchDatasetManifest(
            name="mt-guard",
            clips=[
                BenchClipSpec(
                    clip_id="en_1",
                    language=BenchLanguage.EN,
                    target_language="hi",
                    reference_transcript="Hello world",
                    reference_translation="नमस्ते दुनिया",
                )
            ],
        )
        cfg = Settings(
            _env_file=None,
            offline_mode=True,
            sarvam_api_key="dummy-key-never-used",
            models_dir=str(tmp_path / "empty_models"),
        )
        runner = BenchmarkRunner(
            BenchRunOptions(
                profiles=[BenchProfile.HYBRID],
                stages={"mt"},
                offline_mode_enforced=True,
                allow_cloud=False,
                settings_override=cfg,
            )
        )
        with patch("vaaniflow.providers.translation.sarvam_provider.SarvamTranslationProvider") as mock_sarvam:
            report = await runner.run_manifest(manifest)
            mock_sarvam.assert_not_called()
        assert report.results[0].chrf_pp.status == "unavailable"
        assert "dummy-key-never-used" not in render_json(report)

    async def test_cloud_opt_in_mt_scores_chrf_and_redacts_errors(self, tmp_path: Path) -> None:
        manifest = BenchDatasetManifest(
            name="mt-cloud-mock",
            clips=[
                BenchClipSpec(
                    clip_id="en_1",
                    language=BenchLanguage.EN,
                    target_language="hi",
                    reference_transcript="Hello world",
                    reference_translation="नमस्ते दुनिया",
                )
            ],
        )
        cfg = Settings(_env_file=None, offline_mode=False, sarvam_api_key="sk_test_fake_key_value")
        runner = BenchmarkRunner(
            BenchRunOptions(
                profiles=[BenchProfile.HYBRID],
                stages={"mt"},
                offline_mode_enforced=False,
                allow_cloud=True,
                settings_override=cfg,
            )
        )
        mock_instance = AsyncMock()
        mock_instance.supports_language = lambda _c: True
        mock_instance.translate.return_value = "नमस्ते दुनिया"
        with patch(
            "vaaniflow.providers.translation.sarvam_provider.SarvamTranslationProvider",
            return_value=mock_instance,
        ):
            report = await runner.run_manifest(manifest)
        rec = report.results[0]
        assert rec.mt_provider == "sarvam:mayura:v1"
        assert rec.chrf_pp.status == "measured"
        assert rec.chrf_pp.value == pytest.approx(100.0)


class TestScoringAndComparison:
    def test_score_prediction_records_computes_all_metrics_and_deltas(self, tmp_path: Path) -> None:
        ref_v = tmp_path / "ref_v.wav"
        est_v = tmp_path / "est_v.wav"
        rng = np.random.default_rng(11)
        sig = (rng.standard_normal(16000) * 0.2).astype(np.float32)
        sf.write(str(ref_v), sig, 16000)
        sf.write(str(est_v), np.clip(sig + rng.standard_normal(16000).astype(np.float32) * 0.02, -1, 1), 16000)

        records = [
            {
                "clip_id": "c1",
                "profile": "offline",
                "language": "hi",
                "audio_duration_s": 1.0,
                "ref_text": "यह एक परीक्षण है।",
                "hyp_text": "यह एक परीक्षा है",
                "ref_translation": "This is a test.",
                "hyp_translation": "This is test.",
                "ref_vocals_path": str(ref_v),
                "est_vocals_path": str(est_v),
                "sep_latency_s": 0.4,
                "expected_duration_ms": 1000.0,
                "actual_duration_ms": 1050.0,
                "asr_latency_s": 0.5,
                "end_to_end_latency_s": 1.2,
            },
            {
                "clip_id": "c1",
                "profile": "hybrid",
                "language": "hi",
                "audio_duration_s": 1.0,
                "ref_text": "यह एक परीक्षण है।",
                "hyp_text": "यह एक परीक्षण है",
                "ref_translation": "This is a test.",
                "hyp_translation": "This is a test.",
                "expected_duration_ms": 1000.0,
                "actual_duration_ms": 1010.0,
                "asr_latency_s": 0.3,
                "end_to_end_latency_s": 0.8,
            },
        ]
        report = score_prediction_records(records)
        aggs = aggregate_results(report.results)
        assert len(aggs) == 2
        comps = compare_profiles(aggs)
        wer_comp = next(c for c in comps if c.metric == "wer" and c.language == BenchLanguage.HI)
        assert wer_comp.status == "compared"
        assert wer_comp.delta is not None and wer_comp.delta < 0.0  # hybrid improved WER
        md = render_markdown(report)
        assert "Profile Comparison (Measured Deltas)" in md


class TestCliCommands:
    def test_cli_env_check_and_init_and_score_and_compare(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert bench_main(["env-check"]) == 0
        env_json = json.loads(capsys.readouterr().out)
        assert "hardware" in env_json

        ds_dir = tmp_path / "ds"
        assert bench_main(["init-manifest", "--out-dir", str(ds_dir), "--duration", "1.0"]) == 0
        capsys.readouterr()
        assert (ds_dir / "manifest.json").is_file()

        out_json = tmp_path / "run.json"
        out_md = tmp_path / "run.md"
        assert (
            bench_main(
                [
                    "run",
                    "--manifest",
                    str(ds_dir / "manifest.json"),
                    "--profiles",
                    "offline",
                    "--stages",
                    "separation,timing",
                    "--separator",
                    "spectral",
                    "--max-clips",
                    "1",
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                ]
            )
            == 0
        )
        capsys.readouterr()
        assert out_json.is_file() and out_md.is_file()
        loaded = BenchmarkReport.model_validate_json(out_json.read_text(encoding="utf-8"))
        assert loaded.contains_synthetic_media is True

        preds_jsonl = tmp_path / "preds.jsonl"
        preds_jsonl.write_text(
            json.dumps(
                {
                    "clip_id": "p1",
                    "profile": "offline",
                    "language": "en",
                    "ref_text": "hello world",
                    "hyp_text": "hello world",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        scored_json = tmp_path / "scored.json"
        assert bench_main(["score", "--predictions", str(preds_jsonl), "--out-json", str(scored_json)]) == 0
        capsys.readouterr()
        assert scored_json.is_file()

        cmp_md = tmp_path / "cmp.md"
        assert (
            bench_main(["compare", "--baseline", str(out_json), "--candidate", str(out_json), "--out-md", str(cmp_md)])
            == 0
        )
        capsys.readouterr()
        assert cmp_md.is_file()

    def test_cli_score_json_dict_and_error_paths(self, tmp_path: Path) -> None:
        pred_json = tmp_path / "preds.json"
        pred_json.write_text(
            json.dumps(
                {
                    "records": [
                        {
                            "clip_id": "d1",
                            "profile": "offline",
                            "language": "ta",
                            "audio_duration_s": 2.0,
                            "ref_text": "வணக்கம் தமிழ்",
                            "hyp_text": "வணக்கம் தமிழ்",
                            "ref_translation": "Hello Tamil",
                            "hyp_translation": "Hello Tamil",
                            "mt_latency_s": 0.2,
                            "sep_latency_s": 0.3,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        assert bench_main(["score", "--predictions", str(pred_json)]) == 0

        bad_json = tmp_path / "bad.json"
        bad_json.write_text('{"unexpected": true}', encoding="utf-8")
        assert bench_main(["score", "--predictions", str(bad_json)]) == 1

    def test_cli_compare_no_shared_languages(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        r1 = score_prediction_records([{"clip_id": "a", "profile": "offline", "language": "en"}])
        r2 = score_prediction_records([{"clip_id": "b", "profile": "offline", "language": "bn"}])
        p1 = tmp_path / "r1.json"
        p2 = tmp_path / "r2.json"
        p1.write_text(render_json(r1), encoding="utf-8")
        p2.write_text(render_json(r2), encoding="utf-8")
        assert bench_main(["compare", "--baseline", str(p1), "--candidate", str(p2)]) == 0
        assert "no shared languages" in capsys.readouterr().out


class TestRunnerEdgeCases:
    async def test_whisper_mocked_transcription_and_missing_ref(self, tmp_path: Path) -> None:
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        wav_path = tmp_path / "clip.wav"
        sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000)

        fake_model = MagicMock()
        fake_model.transcribe.return_value = ([SimpleNamespace(text="hello world")], SimpleNamespace())

        manifest = BenchDatasetManifest(
            name="whisper-mock",
            clips=[
                BenchClipSpec(
                    clip_id="w1",
                    language=BenchLanguage.EN,
                    target_language="hi",
                    media_path=wav_path.name,
                    reference_transcript="hello world",
                ),
                BenchClipSpec(
                    clip_id="w2",
                    language=BenchLanguage.HINGLISH,
                    target_language="en",
                    media_path=wav_path.name,
                    reference_transcript=None,
                ),
            ],
        )
        runner = BenchmarkRunner(
            BenchRunOptions(
                profiles=[BenchProfile.OFFLINE],
                stages={"asr"},
                offline_mode_enforced=True,
                settings_override=Settings(_env_file=None, offline_mode=True),
            )
        )
        with patch.object(runner, "_get_whisper_model", return_value=(fake_model, "mock/cpu/int8", None)):
            report = await runner.run_manifest(manifest, manifest_path=tmp_path / "manifest.json")

        assert report.results[0].wer.status == "measured"
        assert report.results[0].wer.value == 0.0
        assert report.results[0].asr_rtf.status == "measured"
        assert report.results[1].wer.status == "skipped"
        assert report.results[1].asr_hypothesis == "hello world"

    async def test_whisper_unavailable_and_error_paths(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock

        wav_path = tmp_path / "clip.wav"
        sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000)
        manifest = BenchDatasetManifest(
            name="whisper-err",
            clips=[
                BenchClipSpec(
                    clip_id="w1",
                    language=BenchLanguage.HI,
                    media_path=wav_path.name,
                    reference_transcript="नमस्ते",
                ),
                BenchClipSpec(
                    clip_id="w2",
                    language=BenchLanguage.HI,
                    media_path=None,
                ),
            ],
        )
        runner = BenchmarkRunner(
            BenchRunOptions(
                profiles=[BenchProfile.OFFLINE],
                stages={"asr", "mt", "separation", "timing"},
                separator="demucs",
                offline_mode_enforced=True,
                settings_override=Settings(_env_file=None, offline_mode=True),
            )
        )
        with (
            patch.object(runner, "_get_whisper_model", return_value=(None, None, "missing model")),
            patch.object(runner, "_get_demucs_preserver", return_value=(None, None, "no weights")),
        ):
            report = await runner.run_manifest(manifest, manifest_path=tmp_path / "manifest.json")
        assert report.results[0].wer.status == "unavailable"
        assert report.results[0].sdr_vocals_db.status == "unavailable"
        assert report.results[1].wer.status == "skipped"

        boom_model = MagicMock()
        boom_model.transcribe.side_effect = RuntimeError("decode boom")
        with patch.object(runner, "_get_whisper_model", return_value=(boom_model, "boom/cpu/int8", None)):
            err_report = await runner.run_manifest(
                BenchDatasetManifest(name="err", clips=[manifest.clips[0]]),
                manifest_path=tmp_path / "manifest.json",
            )
        assert err_report.results[0].wer.status == "error"
        assert err_report.results[0].errors

    async def test_score_records_with_ambient_and_resample(self, tmp_path: Path) -> None:
        ref_a = tmp_path / "ref_a.wav"
        est_a = tmp_path / "est_a.wav"
        t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
        sig16 = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        t8 = np.linspace(0, 1.0, 8000, endpoint=False, dtype=np.float32)
        sig8 = (0.3 * np.sin(2.0 * np.pi * 220.0 * t8)).astype(np.float32)
        sf.write(str(ref_a), sig16, 16000)
        sf.write(str(est_a), sig8, 8000)

        report = score_prediction_records(
            [
                {
                    "clip_id": "amb1",
                    "profile": "offline",
                    "language": "bn",
                    "audio_duration_s": 1.0,
                    "ref_ambient_path": str(ref_a),
                    "est_ambient_path": str(est_a),
                    "sep_latency_s": 0.25,
                }
            ]
        )
        assert report.results[0].sdr_ambient_db.status == "measured"
        assert report.results[0].si_sdr_ambient_db.status == "measured"
        assert report.results[0].sep_rtf.status == "measured"

    def test_empty_report_markdown_renders_cleanly(self) -> None:
        report = score_prediction_records([])
        md = render_markdown(report)
        assert "## Aggregate Results by Profile & Language" in md
        assert "| — | — | 0 |" in md

    async def test_no_duplicate_rows_for_missing_media_and_synth_skips_asr(self, tmp_path: Path) -> None:
        synth = generate_synthetic_separation_fixture(tmp_path / "ds", duration_s=1.0, sample_rate=16000)
        placeholder = BenchClipSpec(clip_id="placeholder_ta", language=BenchLanguage.TA, media_path=None)
        manifest = BenchDatasetManifest(name="dedup-test", clips=[synth, placeholder])
        runner = BenchmarkRunner(
            BenchRunOptions(
                profiles=[BenchProfile.OFFLINE],
                stages={"asr", "separation"},
                separator="both",
                offline_mode_enforced=True,
                settings_override=Settings(_env_file=None, offline_mode=True),
            )
        )
        with (
            patch.object(runner, "_get_demucs_preserver", return_value=(None, None, "no weights")),
            patch.object(runner, "_get_whisper_model") as mock_whisper,
        ):
            report = await runner.run_manifest(manifest, manifest_path=tmp_path / "ds" / "manifest.json")
            mock_whisper.assert_not_called()

        ids = [r.clip_id for r in report.results]
        # 2 rows for synth (spectral + demucs), ONLY 1 row for missing-media placeholder!
        assert len(ids) == 3
        assert "placeholder_ta" in ids
        assert "placeholder_ta__demucs" not in ids
        synth_primary = next(r for r in report.results if r.clip_id.endswith("__spectral"))
        assert synth_primary.wer.status == "skipped"
        assert "synthetic" in (synth_primary.wer.reason or "")
        md = render_markdown(report)
        assert "## Separation Backend Breakdown" in md


class TestReviewRegressions:
    def test_compare_reports_preserves_multi_profile_and_filters(self) -> None:
        from vaaniflow.bench.report import compare_reports

        r_multi = score_prediction_records(
            [
                {"clip_id": "c1", "profile": "offline", "language": "hi", "ref_text": "a b", "hyp_text": "a c"},
                {"clip_id": "c1", "profile": "hybrid", "language": "hi", "ref_text": "a b", "hyp_text": "a b"},
            ]
        )
        r_cand = score_prediction_records(
            [
                {"clip_id": "c1", "profile": "offline", "language": "hi", "ref_text": "a b", "hyp_text": "a b"},
                {"clip_id": "c1", "profile": "hybrid", "language": "hi", "ref_text": "a b", "hyp_text": "a d"},
            ]
        )
        all_cmps = [c for c in compare_reports(r_multi, r_cand) if c.metric == "wer"]
        assert len(all_cmps) == 2
        by_base = {c.baseline_profile.split(":")[1]: c for c in all_cmps}
        assert by_base["offline"].baseline_value == pytest.approx(0.5)
        assert by_base["offline"].candidate_value == pytest.approx(0.0)
        assert by_base["hybrid"].baseline_value == pytest.approx(0.0)
        assert by_base["hybrid"].candidate_value == pytest.approx(0.5)

        filtered = [
            c
            for c in compare_reports(
                r_multi, r_cand, baseline_profile=BenchProfile.HYBRID, candidate_profile=BenchProfile.OFFLINE
            )
            if c.metric == "wer"
        ]
        assert len(filtered) == 1
        assert filtered[0].baseline_value == pytest.approx(0.0)
        assert filtered[0].candidate_value == pytest.approx(0.0)

    def test_compare_profiles_supports_offline_vs_cloud(self) -> None:
        report = score_prediction_records(
            [
                {"clip_id": "c1", "profile": "offline", "language": "en", "ref_text": "a b", "hyp_text": "a c"},
                {"clip_id": "c1", "profile": "cloud", "language": "en", "ref_text": "a b", "hyp_text": "a b"},
            ]
        )
        wer_cmp = next(c for c in report.comparisons if c.metric == "wer")
        assert wer_cmp.baseline_profile == "offline"
        assert wer_cmp.candidate_profile == "cloud"
        assert wer_cmp.delta == pytest.approx(-0.5)

    def test_markdown_no_pooled_sdr_and_includes_sdr_only_backend(self) -> None:
        from vaaniflow.bench.schema import ClipBenchmarkResult, MetricValue

        r1 = ClipBenchmarkResult(
            clip_id="s1__spectral",
            profile=BenchProfile.OFFLINE,
            language=BenchLanguage.EN,
            separator_backend="spectral-stft",
            sdr_vocals_db=MetricValue.measured(20.0, "dB"),
            tts_provider="timing-clamp-probe(1.65x)",
            notes=["long reason " * 15 + "TAIL_MARKER"],
        )
        r2 = ClipBenchmarkResult(
            clip_id="s1__demucs",
            profile=BenchProfile.OFFLINE,
            language=BenchLanguage.EN,
            separator_backend="htdemucs",
            sdr_vocals_db=MetricValue.measured(4.0, "dB"),
        )
        base = score_prediction_records([])
        rep = base.model_copy(update={"results": [r1, r2], "aggregates": aggregate_results([r1, r2])})
        md = render_markdown(rep)
        assert "## Separation Backend Breakdown" in md
        assert "`htdemucs`" in md
        assert "`spectral-stft`" in md
        assert "see breakdown" in md
        assert "Timing Probe" in md
        assert "TAIL_MARKER" in md

    async def test_sarvam_uses_cfg_override_key_and_rejects_unsupported_pair(self) -> None:
        from unittest.mock import MagicMock

        cfg = Settings(_env_file=None, offline_mode=False, sarvam_api_key="BENCH_OVERRIDE_KEY_123")
        runner = BenchmarkRunner(
            BenchRunOptions(
                profiles=[BenchProfile.HYBRID],
                stages={"mt"},
                offline_mode_enforced=False,
                allow_cloud=True,
                settings_override=cfg,
            )
        )
        fake_provider = MagicMock()
        fake_provider.api_key = "WRONG_GLOBAL_KEY"
        fake_provider.supports_language.side_effect = lambda code: code in {"en", "hi"}
        fake_provider.translate = AsyncMock(return_value="नमस्ते")
        fake_provider.close = AsyncMock()

        manifest = BenchDatasetManifest(
            name="sarvam-key-test",
            clips=[
                BenchClipSpec(
                    clip_id="ok_pair",
                    language=BenchLanguage.EN,
                    target_language="hi",
                    reference_transcript="hello",
                    reference_translation="नमस्ते",
                ),
                BenchClipSpec(
                    clip_id="bad_pair",
                    language=BenchLanguage.EN,
                    target_language="hi-en",
                    reference_transcript="hello",
                    reference_translation="hello",
                ),
            ],
        )
        with patch(
            "vaaniflow.providers.translation.sarvam_provider.SarvamTranslationProvider",
            return_value=fake_provider,
        ):
            rep = await runner.run_manifest(manifest)

        assert fake_provider.api_key == "BENCH_OVERRIDE_KEY_123"
        assert rep.results[0].chrf_pp.status == "measured"
        assert rep.results[1].chrf_pp.status == "unavailable"
        assert fake_provider.translate.await_count == 1

    async def test_indictrans2_direction_aware_and_invokes_provider(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "models" / "indictrans2-indic-en-dist-200m"
        model_dir.mkdir(parents=True)
        (model_dir / "model.bin").write_bytes(b"stub")

        cfg = Settings(_env_file=None, offline_mode=True, models_dir=str(tmp_path / "models"))
        runner = BenchmarkRunner(
            BenchRunOptions(
                profiles=[BenchProfile.OFFLINE],
                stages={"mt"},
                offline_mode_enforced=True,
                settings_override=cfg,
            )
        )
        manifest = BenchDatasetManifest(
            name="it2-dir-test",
            clips=[
                BenchClipSpec(
                    clip_id="hi_en",
                    language=BenchLanguage.HI,
                    target_language="en",
                    reference_transcript="नमस्ते दुनिया",
                    reference_translation="Hello world",
                ),
                BenchClipSpec(
                    clip_id="en_hi_missing",
                    language=BenchLanguage.EN,
                    target_language="hi",
                    reference_transcript="Hello world",
                    reference_translation="नमस्ते दुनिया",
                ),
            ],
        )
        with (
            patch(
                "vaaniflow.providers.translation.indictrans2_provider.IndicTrans2Provider.translate",
                new=AsyncMock(return_value="Hello world"),
            ),
            patch(
                "vaaniflow.providers.translation.indictrans2_provider.IndicTrans2Provider._resolve_model_id_for_direction",
                side_effect=lambda s, t: (
                    "indictrans2-indic-en-dist-200m" if t == "en" else "indictrans2-en-indic-dist-200m"
                ),
            ),
        ):
            rep = await runner.run_manifest(manifest)

        assert rep.results[0].mt_provider == "indictrans2:indictrans2-indic-en-dist-200m"
        assert rep.results[0].chrf_pp.status == "measured"
        assert rep.results[0].chrf_pp.value == pytest.approx(100.0)
        assert rep.results[1].mt_provider == "indictrans2:indictrans2-en-indic-dist-200m"
        assert rep.results[1].chrf_pp.status == "unavailable"

    async def test_mixed_offline_and_hybrid_keeps_offline_strict(self, tmp_path: Path) -> None:
        cfg = Settings(
            _env_file=None,
            offline_mode=False,
            sarvam_api_key="DUMMY_CLOUD_KEY",
            models_dir=str(tmp_path / "empty"),
        )
        runner = BenchmarkRunner(
            BenchRunOptions(
                profiles=[BenchProfile.OFFLINE, BenchProfile.HYBRID],
                stages={"mt"},
                offline_mode_enforced=False,
                allow_cloud=True,
                settings_override=cfg,
            )
        )
        manifest = BenchDatasetManifest(
            name="mixed-guard",
            clips=[
                BenchClipSpec(
                    clip_id="c1",
                    language=BenchLanguage.EN,
                    target_language="hi",
                    reference_transcript="hello",
                    reference_translation="नमस्ते",
                )
            ],
        )
        fake_sarvam = AsyncMock()
        fake_sarvam.api_key = ""
        fake_sarvam.supports_language = lambda _c: True
        fake_sarvam.translate.return_value = "नमस्ते"
        with patch(
            "vaaniflow.providers.translation.sarvam_provider.SarvamTranslationProvider",
            return_value=fake_sarvam,
        ):
            rep = await runner.run_manifest(manifest)

        off_rec = next(r for r in rep.results if r.profile == BenchProfile.OFFLINE)
        hyb_rec = next(r for r in rep.results if r.profile == BenchProfile.HYBRID)
        assert off_rec.chrf_pp.status == "unavailable"
        assert hyb_rec.chrf_pp.status == "measured"
        assert fake_sarvam.translate.await_count == 1
        assert any("Mixed offline+cloud" in lim for lim in rep.limitations)

    def test_score_records_base_dir_and_missing_wav_does_not_crash(self, tmp_path: Path) -> None:
        sub = tmp_path / "preds_dir"
        sub.mkdir()
        ref = sub / "ref.wav"
        est = sub / "est.wav"
        sig = np.linspace(-0.2, 0.2, 8000, dtype=np.float32)
        sf.write(str(ref), sig, 8000)
        sf.write(str(est), sig, 8000)

        rep = score_prediction_records(
            [
                {"clip_id": "ok", "ref_vocals_path": "ref.wav", "est_vocals_path": "est.wav"},
                {"clip_id": "bad", "ref_vocals_path": "missing.wav", "est_vocals_path": "missing2.wav"},
            ],
            base_dir=sub,
        )
        assert rep.results[0].sdr_vocals_db.status == "measured"
        assert rep.results[1].sdr_vocals_db.status == "error"
        assert rep.results[1].errors

    async def test_timing_clamp_probe_exercises_bounds(self, tmp_path: Path) -> None:
        manifest_path = build_starter_manifest(tmp_path / "ds", include_synthetic_separation=True, duration_s=2.0)
        manifest = BenchDatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        # First clip is en->hi (1.65x clamped at 1.5x -> +10% drift); second is hi->en (0.65x clamped at 0.7x -> padded to 0)
        runner = BenchmarkRunner(
            BenchRunOptions(
                profiles=[BenchProfile.OFFLINE],
                stages={"timing"},
                offline_mode_enforced=True,
                settings_override=Settings(_env_file=None, offline_mode=True),
            )
        )
        rep = await runner.run_manifest(manifest, manifest_path=manifest_path)
        en_rec = next(r for r in rep.results if r.clip_id == "sep_synth_en_01")
        hi_rec = next(r for r in rep.results if r.clip_id == "sep_synth_hi_01")
        assert en_rec.tts_provider == "timing-clamp-probe(1.65x)"
        assert en_rec.timing_drift_pct.value == pytest.approx(10.0, abs=0.01)
        assert hi_rec.tts_provider == "timing-clamp-probe(0.65x)"
        assert hi_rec.timing_drift_ms.value == pytest.approx(0.0, abs=0.01)

    def test_ffprobe_fallback_and_cli_quoted_reproduce_cmd(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock

        from vaaniflow.bench.runners import _get_media_duration_s

        fake_mp4 = tmp_path / "sample.mp4"
        fake_mp4.write_bytes(b"not-a-wav")
        mock_proc = MagicMock(returncode=0, stdout="12.345\n")
        with (
            patch("vaaniflow.bench.runners.shutil.which", return_value="/usr/bin/ffprobe"),
            patch("vaaniflow.bench.runners.subprocess.run", return_value=mock_proc),
        ):
            assert _get_media_duration_s(fake_mp4) == pytest.approx(12.345)

        ds_dir = tmp_path / "ds"
        manifest_path = build_starter_manifest(ds_dir, include_synthetic_separation=True, duration_s=1.0)
        out_json = tmp_path / "q.json"
        assert (
            bench_main(
                [
                    "run",
                    "--manifest",
                    str(manifest_path),
                    "--stages",
                    "timing",
                    "--max-clips",
                    "1",
                    "--title",
                    "My Benchmark (CPU)",
                    "--out-json",
                    str(out_json),
                ]
            )
            == 0
        )
        loaded = BenchmarkReport.model_validate_json(out_json.read_text(encoding="utf-8"))
        assert loaded.reproduce_command is not None
        assert "'My Benchmark (CPU)'" in loaded.reproduce_command

    def test_demucs_preserver_passes_shifts_zero(self) -> None:
        from unittest.mock import MagicMock

        torch = pytest.importorskip("torch")
        from vaaniflow.audio.demucs_separator import DemucsAmbientPreserver

        preserver = DemucsAmbientPreserver(enabled=True, shifts=0)
        assert preserver.shifts == 0
        fake_model = MagicMock(sources=["drums", "bass", "other", "vocals"])
        wav = torch.zeros((2, 1024))
        with patch("demucs.apply.apply_model", return_value=torch.zeros((1, 4, 2, 1024))) as mock_apply:
            preserver._apply_model_chunked(fake_model, wav, sample_rate=44100)
        assert mock_apply.call_args.kwargs["shifts"] == 0

    def test_whisper_cache_reuses_local_model_across_offline_and_hybrid(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock

        snap = tmp_path / "snap"
        snap.mkdir()
        (snap / "model.bin").write_bytes(b"weights")

        runner = BenchmarkRunner(
            BenchRunOptions(
                profiles=[BenchProfile.OFFLINE, BenchProfile.HYBRID],
                stages={"asr"},
                whisper_model="medium",
                offline_mode_enforced=False,
                allow_cloud=True,
                settings_override=Settings(_env_file=None, offline_mode=False, whisper_device="cpu"),
            )
        )
        fake_whisper = MagicMock(return_value=MagicMock())
        with (
            patch("vaaniflow.bench.runners._find_cached_hf_snapshot", return_value=snap),
            patch("faster_whisper.WhisperModel", fake_whisper),
        ):
            m1, l1, e1 = runner._get_whisper_model("medium", offline=True)
            m2, l2, e2 = runner._get_whisper_model("medium", offline=False)

        assert e1 is None and e2 is None
        assert m1 is m2
        assert l1 == l2 == "medium/cpu/int8"
        assert fake_whisper.call_count == 1
        assert fake_whisper.call_args.kwargs["local_files_only"] is True

    async def test_whisper_runner_uses_production_decoding_and_vad_fallback(self, tmp_path: Path) -> None:
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        wav_path = tmp_path / "bn.wav"
        sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000)

        fake_model = MagicMock()
        # First call (vad_filter=True) returns empty -> fallback (vad_filter=False) returns text
        fake_model.transcribe.side_effect = [
            ([], SimpleNamespace()),
            ([SimpleNamespace(text="বাংলা পরীক্ষা")], SimpleNamespace()),
        ]
        manifest = BenchDatasetManifest(
            name="whisper-prod-params",
            clips=[
                BenchClipSpec(
                    clip_id="bn_1",
                    language=BenchLanguage.BN,
                    target_language="en",
                    media_path=wav_path.name,
                    reference_transcript="বাংলা পরীক্ষা",
                )
            ],
        )
        runner = BenchmarkRunner(
            BenchRunOptions(
                profiles=[BenchProfile.OFFLINE],
                stages={"asr"},
                offline_mode_enforced=True,
                settings_override=Settings(_env_file=None, offline_mode=True),
            )
        )
        with patch.object(runner, "_get_whisper_model", return_value=(fake_model, "mock/cuda/float16", None)):
            rep = await runner.run_manifest(manifest, manifest_path=tmp_path / "manifest.json")

        assert fake_model.transcribe.call_count == 2
        first_kw = fake_model.transcribe.call_args_list[0].kwargs
        second_kw = fake_model.transcribe.call_args_list[1].kwargs
        assert first_kw["beam_size"] == 5
        assert first_kw["condition_on_previous_text"] is False
        assert first_kw["vad_filter"] is True
        assert first_kw["initial_prompt"] and "বাংলা" in first_kw["initial_prompt"]
        assert second_kw["vad_filter"] is False
        assert rep.results[0].wer.value == 0.0

    def test_find_cached_whisper_snapshot_supports_large_v3_turbo(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from vaaniflow.bench.runners import _find_cached_whisper_snapshot

        monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
        snap = tmp_path / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo" / "snapshots" / "abc123"
        snap.mkdir(parents=True)
        (snap / "model.bin").write_bytes(b"weights")
        assert _find_cached_whisper_snapshot("large-v3-turbo") == snap
        assert _find_cached_whisper_snapshot("turbo") == snap

    async def test_warmup_and_reuse_identical_asr_across_profiles(self, tmp_path: Path) -> None:
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        wav_path = tmp_path / "en.wav"
        sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000)

        fake_model = MagicMock()
        fake_model.transcribe.side_effect = [
            ([SimpleNamespace(text="warmup")], SimpleNamespace()),
            ([SimpleNamespace(text="hello world")], SimpleNamespace()),
        ]
        manifest = BenchDatasetManifest(
            name="warmup-reuse-test",
            clips=[
                BenchClipSpec(
                    clip_id="en_1",
                    language=BenchLanguage.EN,
                    target_language="hi",
                    media_path=wav_path.name,
                    reference_transcript="hello world",
                )
            ],
        )
        runner = BenchmarkRunner(
            BenchRunOptions(
                profiles=[BenchProfile.OFFLINE, BenchProfile.HYBRID],
                stages={"asr"},
                warmup_asr=True,
                reuse_identical_asr=True,
                offline_mode_enforced=True,
                settings_override=Settings(_env_file=None, offline_mode=True),
            )
        )
        with patch.object(runner, "_get_whisper_model", return_value=(fake_model, "turbo/cuda/float16", None)):
            rep = await runner.run_manifest(manifest, manifest_path=tmp_path / "manifest.json")

        # Exactly 2 calls: 1 untimed warmup (beam_size=1) + 1 timed pass (beam_size=5); hybrid reused cache
        assert fake_model.transcribe.call_count == 2
        assert fake_model.transcribe.call_args_list[0].kwargs["beam_size"] == 1
        assert fake_model.transcribe.call_args_list[1].kwargs["beam_size"] == 5
        off_rec = next(r for r in rep.results if r.profile == BenchProfile.OFFLINE)
        hyb_rec = next(r for r in rep.results if r.profile == BenchProfile.HYBRID)
        assert off_rec.wer.value == hyb_rec.wer.value == 0.0
        assert off_rec.asr_latency_s == hyb_rec.asr_latency_s
        assert any("reused from identical local whisper checkpoint" in n for n in hyb_rec.notes)
        assert any("warmup_asr=True" in m for m in rep.methodology_notes)

    async def test_end_to_end_excludes_cold_load_warmup_and_includes_reused_asr(self, tmp_path: Path) -> None:
        import time
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        wav_path = tmp_path / "en.wav"
        sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000)

        def slow_load(*_args, **_kwargs):
            time.sleep(0.12)
            fake_model = MagicMock()

            def fake_transcribe(_path, *, beam_size, **_kw):
                if beam_size == 1:
                    time.sleep(0.12)  # simulated CUDA JIT warmup
                    return ([SimpleNamespace(text="warm")], SimpleNamespace())
                time.sleep(0.06)  # simulated real timed ASR pass
                return ([SimpleNamespace(text="hello world")], SimpleNamespace())

            fake_model.transcribe.side_effect = fake_transcribe
            return (fake_model, "turbo/cuda/float16", None)

        manifest = BenchDatasetManifest(
            name="e2e-timing-test",
            clips=[
                BenchClipSpec(
                    clip_id="en_1",
                    language=BenchLanguage.EN,
                    target_language="hi",
                    media_path=wav_path.name,
                    reference_transcript="hello world",
                )
            ],
        )
        runner = BenchmarkRunner(
            BenchRunOptions(
                profiles=[BenchProfile.OFFLINE, BenchProfile.HYBRID],
                stages={"asr"},
                warmup_asr=True,
                reuse_identical_asr=True,
                offline_mode_enforced=True,
                settings_override=Settings(_env_file=None, offline_mode=True),
            )
        )
        with patch.object(runner, "_get_whisper_model", side_effect=slow_load):
            rep = await runner.run_manifest(manifest, manifest_path=tmp_path / "manifest.json")

        off_rec = next(r for r in rep.results if r.profile == BenchProfile.OFFLINE)
        hyb_rec = next(r for r in rep.results if r.profile == BenchProfile.HYBRID)
        assert off_rec.asr_latency_s is not None and off_rec.end_to_end_latency_s is not None
        assert hyb_rec.asr_latency_s is not None and hyb_rec.end_to_end_latency_s is not None
        # Cold load (0.12s) + warmup (0.12s) must NOT inflate first clip's end_to_end_latency_s
        assert off_rec.end_to_end_latency_s < 0.16
        # Reused cached ASR latency MUST be included in hybrid's end_to_end_latency_s
        assert hyb_rec.end_to_end_latency_s >= off_rec.asr_latency_s
        assert hyb_rec.end_to_end_rtf.value is not None
        assert hyb_rec.asr_rtf.value is not None
        assert hyb_rec.end_to_end_rtf.value >= hyb_rec.asr_rtf.value

    def test_cli_reproduce_command_preserves_whisper_env_vars(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("WHISPER_DEVICE", "cuda")
        monkeypatch.setenv("WHISPER_COMPUTE_TYPE", "float16")
        ds_dir = tmp_path / "ds_env"
        manifest_path = build_starter_manifest(ds_dir, include_synthetic_separation=True, duration_s=1.0)
        out_json = tmp_path / "env_rep.json"
        assert (
            bench_main(
                [
                    "run",
                    "--manifest",
                    str(manifest_path),
                    "--stages",
                    "timing",
                    "--max-clips",
                    "1",
                    "--out-json",
                    str(out_json),
                ]
            )
            == 0
        )
        loaded = BenchmarkReport.model_validate_json(out_json.read_text(encoding="utf-8"))
        assert loaded.reproduce_command is not None
        assert "WHISPER_DEVICE=cuda" in loaded.reproduce_command
        assert "WHISPER_COMPUTE_TYPE=float16" in loaded.reproduce_command

    def test_bootstrap_ci_and_vram_provenance_markdown(self) -> None:
        from vaaniflow.bench.report import _summarize

        s_small = _summarize([0.1, 0.2, 0.3])
        assert s_small.std is not None and s_small.std > 0.0
        assert s_small.ci95_low is None and s_small.ci95_high is None

        s_five = _summarize([50.0, 52.0, 54.0, 56.0, 58.0])
        assert s_five.mean is not None and s_five.ci95_low is not None and s_five.ci95_high is not None
        assert s_five.ci95_low <= s_five.mean <= s_five.ci95_high

        rows = [
            {
                "clip_id": f"c_{i}",
                "profile": "hybrid",
                "language": "hi",
                "ref_translation": "a",
                "hyp_translation": "a",
            }
            for i in range(6)
        ]
        rep = score_prediction_records(rows)
        rep.hardware.peak_vram_allocated_gb = 2.45
        rep.hardware.nvidia_smi_used_mb = 3120.0
        md = render_markdown(rep)
        assert "Peak VRAM / GPU Mem" in md
        assert "3120 MiB" in md
        assert "Bootstrap 95% CI" in md
