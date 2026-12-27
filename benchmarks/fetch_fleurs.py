"""
Fetch a small, reproducible set of open-license parallel speech clips from Google FLEURS
(CC BY 4.0) for real-media English + Indic (hi, ta, bn, or) benchmarking.

Downloads `dev.tsv` metadata for all 5 locales, finds parallel sentence IDs shared across
all 5 languages, then stream-extracts only the first N matching WAV files per locale from
`dev.tar.gz` (stops early so only a few MB are transferred per language).

All audio files are written under `benchmarks/data/fleurs/` which is gitignored.
Do NOT commit downloaded audio files to Git.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf
from huggingface_hub import hf_hub_download

REPO_ID = "google/fleurs"
HF_BASE_URL = "https://huggingface.co/datasets/google/fleurs/resolve/main"

# (BenchLanguage value, FLEURS locale code, target language code)
LOCALE_SPECS: list[tuple[str, str, str]] = [
    ("en", "en_us", "hi"),
    ("hi", "hi_in", "en"),
    ("ta", "ta_in", "en"),
    ("bn", "bn_in", "en"),
    ("or", "or_in", "en"),
]


@dataclass(frozen=True)
class FleursRow:
    sentence_id: str
    file_name: str
    raw_transcription: str
    num_samples: int
    gender: str


def _load_dev_tsv(locale: str) -> tuple[dict[str, list[FleursRow]], dict[str, FleursRow]]:
    """Download/read `data/{locale}/dev.tsv` and index by sentence_id and file_name."""
    tsv_path = hf_hub_download(REPO_ID, f"data/{locale}/dev.tsv", repo_type="dataset")
    by_id: dict[str, list[FleursRow]] = {}
    by_file: dict[str, FleursRow] = {}
    with open(tsv_path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            sid, fname, raw_tr, _norm_tr, _words, num_samples_s, gender = parts[:7]
            try:
                num_samples = int(num_samples_s)
            except ValueError:
                continue
            row = FleursRow(
                sentence_id=sid.strip(),
                file_name=fname.strip(),
                raw_transcription=raw_tr.strip(),
                num_samples=num_samples,
                gender=gender.strip(),
            )
            by_id.setdefault(row.sentence_id, []).append(row)
            by_file[row.file_name] = row
    return by_id, by_file


def _stream_extract_clips(
    locale: str,
    lang_code: str,
    by_file: dict[str, FleursRow],
    eligible_ids: set[str],
    out_audio_dir: Path,
    *,
    max_clips: int,
    min_samples: int,
    max_samples: int,
) -> list[tuple[FleursRow, Path, float]]:
    """Stream `dev.tar.gz` and stop immediately once `max_clips` distinct eligible WAVs are saved."""
    if max_clips <= 0:
        return []
    out_audio_dir.mkdir(parents=True, exist_ok=True)
    url = f"{HF_BASE_URL}/data/{locale}/audio/dev.tar.gz"
    req = urllib.request.Request(url, headers={"User-Agent": "vaaniflow-bench/1.0"})

    saved: list[tuple[FleursRow, Path, float]] = []
    seen_sids: set[str] = set()
    scanned = 0

    with urllib.request.urlopen(req, timeout=60) as resp:
        with tarfile.open(fileobj=resp, mode="r|gz") as tf:
            for member in tf:
                if not member.isfile() or not member.name.lower().endswith(".wav"):
                    continue
                scanned += 1
                fname = Path(member.name).name
                row = by_file.get(fname)
                if row is None:
                    continue
                if row.sentence_id not in eligible_ids or row.sentence_id in seen_sids:
                    continue
                if not (min_samples <= row.num_samples <= max_samples):
                    continue
                if not row.raw_transcription:
                    continue

                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                wav_bytes = extracted.read()
                dest = out_audio_dir / f"fleurs_{lang_code}_{row.sentence_id}.wav"
                dest.write_bytes(wav_bytes)
                try:
                    info = sf.info(str(dest))
                    dur_s = float(info.frames) / float(info.samplerate) if info.samplerate > 0 else 0.0
                except Exception:
                    dest.unlink(missing_ok=True)
                    continue
                if dur_s <= 0.0:
                    dest.unlink(missing_ok=True)
                    continue

                seen_sids.add(row.sentence_id)
                saved.append((row, dest, dur_s))
                print(
                    f"  [{lang_code}] {len(saved)}/{max_clips} saved {dest.name} "
                    f"({dur_s:.2f}s, sid={row.sentence_id}, scanned={scanned})",
                    flush=True,
                )
                if len(saved) >= max_clips:
                    break
    return saved


def _write_attribution(out_dir: Path) -> None:
    text = (
        "# Google FLEURS Audio Fixtures — Attribution & License\n\n"
        "- **Dataset:** `google/fleurs` (`dev` split, locales: `en_us`, `hi_in`, `ta_in`, `bn_in`, `or_in`)\n"
        "- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)\n"
        "- **Citation:** Conneau et al. (2022), *FLEURS: Few-shot Learning Evaluation of Universal "
        "Representations of Speech*, IEEE SLT 2022.\n"
        "- **Modifications:** Unmodified 16 kHz WAV clips stream-extracted as short parallel subsets; "
        "reference transcripts taken verbatim from `raw_transcription` in `dev.tsv`, and reference "
        "translations paired by matching FLEURS sentence `id` across locales.\n"
        "- **Git Safety:** Stored under `benchmarks/data/` which is gitignored; do not commit raw audio.\n"
    )
    (out_dir / "LICENSE_AND_ATTRIBUTION.md").write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch real parallel CC BY 4.0 FLEURS speech clips.")
    parser.add_argument(
        "--out-dir",
        default="benchmarks/data/fleurs",
        help="Output directory (default: benchmarks/data/fleurs, gitignored)",
    )
    parser.add_argument("--clips-per-lang", type=int, default=5, help="Number of distinct clips per language")
    parser.add_argument("--min-seconds", type=float, default=3.0, help="Minimum clip duration in seconds")
    parser.add_argument("--max-seconds", type=float, default=18.0, help="Maximum clip duration in seconds")
    args = parser.parse_args(argv)
    if args.clips_per_lang < 1:
        parser.error("--clips-per-lang must be >= 1")
    if args.min_seconds < 0 or args.max_seconds <= args.min_seconds:
        parser.error("--min-seconds must be >= 0 and strictly less than --max-seconds")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    min_samples = int(args.min_seconds * 16000)
    max_samples = int(args.max_seconds * 16000)

    print("Loading FLEURS dev.tsv metadata for en, hi, ta, bn, or...", flush=True)
    by_id_map: dict[str, dict[str, list[FleursRow]]] = {}
    by_file_map: dict[str, dict[str, FleursRow]] = {}
    for lang_code, locale, _tgt in LOCALE_SPECS:
        by_id, by_file = _load_dev_tsv(locale)
        by_id_map[lang_code] = by_id
        by_file_map[lang_code] = by_file

    common_ids = set.intersection(*(set(by_id_map[lc].keys()) for lc, _, _ in LOCALE_SPECS))
    print(f"Found {len(common_ids)} parallel sentence IDs shared across all 5 locales.", flush=True)

    # First pick reference text per (lang_code, sentence_id)
    ref_text: dict[tuple[str, str], str] = {}
    for lang_code, _locale, _tgt in LOCALE_SPECS:
        for sid in common_ids:
            ref_text[(lang_code, sid)] = by_id_map[lang_code][sid][0].raw_transcription

    clips: list[dict] = []
    for lang_code, locale, tgt_code in LOCALE_SPECS:
        print(f"Streaming {locale}/audio/dev.tar.gz for up to {args.clips_per_lang} clips...", flush=True)
        saved = _stream_extract_clips(
            locale,
            lang_code,
            by_file_map[lang_code],
            common_ids,
            out_dir / "audio" / lang_code,
            max_clips=args.clips_per_lang,
            min_samples=min_samples,
            max_samples=max_samples,
        )
        if not saved:
            print(f"WARNING: no clips extracted for {locale}", file=sys.stderr)
        for row, dest, dur_s in saved:
            rel_media = dest.relative_to(out_dir).as_posix()
            ref_mt = ref_text.get((tgt_code, row.sentence_id))
            clips.append(
                {
                    "clip_id": f"fleurs_{lang_code}_{row.sentence_id}",
                    "language": lang_code,
                    "target_language": tgt_code,
                    "media_path": rel_media,
                    "reference_transcript": row.raw_transcription,
                    "reference_translation": ref_mt,
                    "expected_duration_ms": round(dur_s * 1000.0, 2),
                    "speaker_count": 1,
                    "is_synthetic_media": False,
                    "license": "CC BY 4.0",
                    "source_corpus": f"google/fleurs (dev, {locale})",
                    "tags": ["real-speech", "fleurs", "parallel", lang_code, f"sid:{row.sentence_id}"],
                }
            )

    manifest = {
        "schema_version": "1.0.0",
        "name": "fleurs-indic-5lang-dev-subset",
        "description": (
            f"Real human speech subset ({len(clips)} clips across en, hi, ta, bn, or) "
            "stream-extracted from google/fleurs (dev split, CC BY 4.0) with verbatim transcripts "
            "and parallel human reference translations (en->hi; hi/ta/bn/or->en)."
        ),
        "license": "CC BY 4.0 (Google FLEURS, Conneau et al. 2022)",
        "clips": clips,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_attribution(out_dir)
    print(f"[DONE] Wrote {len(clips)} real clip specs to {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
