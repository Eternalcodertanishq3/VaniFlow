"""
BackTranslationQualityScorer — semantic quality verification for translations.

Algorithm:
  1. Translate: English -> Hindi (primary translation)
  2. Back-translate: Hindi -> English (using same provider)
  3. Compute BLEU score: back-translated English vs original English
  4. If BLEU < threshold -> flag segment -> retry with alternate provider

This catches:
  - Hallucinated translations (provider makes up content)
  - Meaning-destroying translations (words correct, meaning wrong)
  - Numeric errors (1000 becomes 100 in the Hindi version)

BLEU score interpretation for short segments:
  > 0.5  = High quality, preserve
  0.3-0.5 = Acceptable, note warning
  < 0.3  = Fail, retry with alternate provider
"""

import asyncio
from collections import Counter
from dataclasses import dataclass
from enum import Enum

import structlog

from vaaniflow.models import SupportedLanguage
from vaaniflow.quality.embedding_scorer import EmbeddingQualityScorer

log = structlog.get_logger(__name__)


def _ngram_fscore(
    ref_items: list[str],
    hyp_items: list[str],
    max_order: int,
    beta: float = 2.0,
) -> float:
    if not ref_items or not hyp_items or max_order <= 0:
        return 0.0
    beta_sq = beta * beta
    precisions: list[float] = []
    recalls: list[float] = []
    for order in range(1, max_order + 1):
        if len(ref_items) < order or len(hyp_items) < order:
            continue
        ref_ng = Counter(tuple(ref_items[i : i + order]) for i in range(len(ref_items) - order + 1))
        hyp_ng = Counter(tuple(hyp_items[i : i + order]) for i in range(len(hyp_items) - order + 1))
        overlap = sum((ref_ng & hyp_ng).values())
        hyp_total = sum(hyp_ng.values())
        ref_total = sum(ref_ng.values())
        if hyp_total == 0 or ref_total == 0:
            continue
        precisions.append(overlap / float(hyp_total))
        recalls.append(overlap / float(ref_total))
    if not precisions or not recalls:
        return 0.0
    avg_p = sum(precisions) / float(len(precisions))
    avg_r = sum(recalls) / float(len(recalls))
    denom = beta_sq * avg_p + avg_r
    if denom <= 0.0:
        return 0.0
    return (1.0 + beta_sq) * avg_p * avg_r / denom


def compute_chrf_plus_plus(
    reference: str,
    hypothesis: str,
    *,
    char_order: int = 6,
    word_order: int = 2,
    beta: float = 2.0,
) -> float:
    """
    Pure-Python chrF++ (Popovic 2015) returning score in [0.0, 1.0].
    Better suited for agglutinative Dravidian & Indic scripts than whitespace BLEU.
    """
    ref_norm = " ".join(reference.lower().split())
    hyp_norm = " ".join(hypothesis.lower().split())
    if not ref_norm or not hyp_norm:
        return 0.0
    ref_chars = list(ref_norm.replace(" ", ""))
    hyp_chars = list(hyp_norm.replace(" ", ""))
    char_f = _ngram_fscore(ref_chars, hyp_chars, char_order, beta=beta)
    word_f = _ngram_fscore(ref_norm.split(), hyp_norm.split(), word_order, beta=beta)
    if word_order <= 0:
        return float(char_f)
    total_orders = char_order + word_order
    return float((char_order * char_f + word_order * word_f) / float(total_orders))


@dataclass
class BackTranslationScore:
    original_text: str
    translated_text: str
    back_translated_text: str
    bleu_score: float  # 0.0 - 1.0
    passed: bool  # True if quality is acceptable
    should_retry: bool
    embedding_similarity: float = 1.0
    embedding_model_used: str = "disabled"
    chrf_score: float = 0.0


class BackTranslationQualityScorer:
    """
    Validates translation quality using back-translation + BLEU scoring.

    Usage:
        scorer = BackTranslationQualityScorer(threshold=0.30)
        result = await scorer.score(
            original="Hello, how are you?",
            translated="namaste, aap kaise hain?",
            source_lang="en", target_lang="hi",
            translation_provider=provider
        )
        if not result.passed:
            # retry with alternate provider
    """

    def __init__(
        self,
        threshold: float = 0.30,
        enabled: bool = True,
        embedding_enabled: bool = True,
        embedding_threshold: float = 0.75,
    ):
        self.threshold = threshold
        self.enabled = enabled
        self._nltk_ready = False
        self.embedding_scorer = EmbeddingQualityScorer(
            threshold=embedding_threshold, enabled=embedding_enabled
        )

    async def _ensure_nltk(self) -> None:
        """Harmless local-only no-op retained for backward-compatible test patching."""
        self._nltk_ready = True

    async def score(
        self,
        original_text: str,
        translated_text: str,
        source_lang: SupportedLanguage | str,
        target_lang: SupportedLanguage | str,
        translation_provider,
    ) -> BackTranslationScore:
        """
        Score a translation using back-translation.
        Returns immediately with score=1.0 if disabled or text is very short.
        """
        if not self.enabled or len(original_text.split()) < 4:
            return BackTranslationScore(
                original_text=original_text,
                translated_text=translated_text,
                back_translated_text="",
                bleu_score=1.0,
                passed=True,
                should_retry=False,
            )

        try:
            await self._ensure_nltk()

            source_code = (
                source_lang.value if isinstance(source_lang, Enum) else str(source_lang)
            )
            target_code = (
                target_lang.value if isinstance(target_lang, Enum) else str(target_lang)
            )

            # Back-translate: target_lang -> source_lang
            back_translated = await translation_provider.translate(
                text=translated_text,
                source_language=target_code,
                target_language=source_code,
            )

            # Compute BLEU and chrF++ scores
            bleu = await self._compute_bleu(original_text, back_translated)
            chrf = await asyncio.to_thread(compute_chrf_plus_plus, original_text, back_translated)

            embedding_result = await self.embedding_scorer.score(original_text, back_translated)
            passed = (
                (bleu >= self.threshold)
                or (chrf >= max(self.threshold, 0.45))
                or embedding_result.passed
            )

            log.info(
                "back_translation_scored",
                bleu=round(bleu, 3),
                chrf=round(chrf, 3),
                embedding_similarity=round(embedding_result.cosine_similarity, 3),
                passed=passed,
                original_preview=original_text[:50],
                back_translated_preview=back_translated[:50],
            )

            return BackTranslationScore(
                original_text=original_text,
                translated_text=translated_text,
                back_translated_text=back_translated,
                bleu_score=bleu,
                chrf_score=chrf,
                embedding_similarity=embedding_result.cosine_similarity,
                embedding_model_used=embedding_result.model_used,
                passed=passed,
                should_retry=not passed,
            )

        except Exception as e:
            log.warning("back_translation_scoring_failed", error=str(e))
            return BackTranslationScore(
                original_text=original_text,
                translated_text=translated_text,
                back_translated_text="",
                bleu_score=0.5,
                passed=True,
                should_retry=False,
            )

    async def score_direct(
        self,
        original_text: str,
        translated_text: str,
        source_lang: SupportedLanguage | str,
        target_lang: SupportedLanguage | str,
    ) -> BackTranslationScore:
        """
        Zero-roundtrip direct cross-lingual semantic QE using multilingual embeddings
        (`multilingual-e5-small` / `bge-m3`) + non-empty/script sanity checks.
        Avoids double-cost online back-translation API calls across all 10 Indic languages.
        """
        _ = (source_lang, target_lang)
        if not self.enabled or not original_text.strip():
            return BackTranslationScore(
                original_text=original_text,
                translated_text=translated_text,
                back_translated_text="",
                bleu_score=1.0,
                chrf_score=1.0,
                passed=True,
                should_retry=False,
            )
        if not translated_text or not translated_text.strip():
            return BackTranslationScore(
                original_text=original_text,
                translated_text=translated_text,
                back_translated_text="",
                bleu_score=0.0,
                chrf_score=0.0,
                embedding_similarity=0.0,
                embedding_model_used="empty_check",
                passed=False,
                should_retry=True,
            )
        embedding_result = await self.embedding_scorer.score_cross_lingual(
            original_text, translated_text
        )
        if embedding_result.model_used in ("unavailable", "disabled", "error_fallback"):
            return BackTranslationScore(
                original_text=original_text,
                translated_text=translated_text,
                back_translated_text="",
                bleu_score=0.5,
                chrf_score=0.5,
                embedding_similarity=0.0,
                embedding_model_used=embedding_result.model_used,
                passed=True,
                should_retry=False,
            )
        return BackTranslationScore(
            original_text=original_text,
            translated_text=translated_text,
            back_translated_text="",
            bleu_score=embedding_result.cosine_similarity,
            chrf_score=embedding_result.cosine_similarity,
            embedding_similarity=embedding_result.cosine_similarity,
            embedding_model_used=embedding_result.model_used,
            passed=embedding_result.passed,
            should_retry=not embedding_result.passed,
        )

    async def score_direct_batch(
        self,
        pairs: list[tuple[str, str]],
        source_lang: SupportedLanguage | str,
        target_lang: SupportedLanguage | str,
        batch_size: int = 64,
    ) -> list[BackTranslationScore]:
        """
        Batch zero-roundtrip direct cross-lingual semantic QE using a single
        `embedding_scorer.score_batch()` encoder pass.
        """
        _ = (source_lang, target_lang)
        if not pairs:
            return []
        if not self.enabled:
            return [
                BackTranslationScore(
                    original_text=orig,
                    translated_text=trans,
                    back_translated_text="",
                    bleu_score=1.0,
                    chrf_score=1.0,
                    passed=True,
                    should_retry=False,
                )
                for orig, trans in pairs
            ]

        results: list[BackTranslationScore | None] = [None] * len(pairs)
        to_score_indices: list[int] = []
        to_score_pairs: list[tuple[str, str]] = []
        for idx, (orig, trans) in enumerate(pairs):
            if not orig.strip():
                results[idx] = BackTranslationScore(
                    original_text=orig,
                    translated_text=trans,
                    back_translated_text="",
                    bleu_score=1.0,
                    chrf_score=1.0,
                    passed=True,
                    should_retry=False,
                )
            elif not trans or not trans.strip():
                results[idx] = BackTranslationScore(
                    original_text=orig,
                    translated_text=trans,
                    back_translated_text="",
                    bleu_score=0.0,
                    chrf_score=0.0,
                    embedding_similarity=0.0,
                    embedding_model_used="empty_check",
                    passed=False,
                    should_retry=True,
                )
            else:
                to_score_indices.append(idx)
                to_score_pairs.append((orig, trans))

        if to_score_pairs:
            score_batch_fn = getattr(self.embedding_scorer, "score_batch", None)
            if callable(score_batch_fn):
                emb_results = await score_batch_fn(to_score_pairs, batch_size=batch_size)
            else:
                emb_results = [
                    await self.embedding_scorer.score_cross_lingual(o, t)
                    for o, t in to_score_pairs
                ]
            for idx, (orig, trans), emb_res in zip(to_score_indices, to_score_pairs, emb_results):
                if emb_res.model_used in ("unavailable", "disabled", "error_fallback"):
                    results[idx] = BackTranslationScore(
                        original_text=orig,
                        translated_text=trans,
                        back_translated_text="",
                        bleu_score=0.5,
                        chrf_score=0.5,
                        embedding_similarity=0.0,
                        embedding_model_used=emb_res.model_used,
                        passed=True,
                        should_retry=False,
                    )
                else:
                    results[idx] = BackTranslationScore(
                        original_text=orig,
                        translated_text=trans,
                        back_translated_text="",
                        bleu_score=emb_res.cosine_similarity,
                        chrf_score=emb_res.cosine_similarity,
                        embedding_similarity=emb_res.cosine_similarity,
                        embedding_model_used=emb_res.model_used,
                        passed=emb_res.passed,
                        should_retry=not emb_res.passed,
                    )

        return [r for r in results if r is not None]

    async def _compute_bleu(self, reference: str, hypothesis: str) -> float:
        """Compute BLEU score between reference and hypothesis."""
        return await asyncio.to_thread(self._bleu_sync, reference, hypothesis)

    def _bleu_sync(self, reference: str, hypothesis: str) -> float:
        try:
            from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

            ref_tokens = reference.lower().split()
            hyp_tokens = hypothesis.lower().split()

            if not ref_tokens or not hyp_tokens:
                return 0.0

            smoother = SmoothingFunction().method1
            score = sentence_bleu(
                [ref_tokens],
                hyp_tokens,
                smoothing_function=smoother,
                weights=(0.5, 0.5, 0.0, 0.0),  # unigram + bigram only for short text
            )
            return float(score)
        except Exception:
            # Fallback: simple word overlap ratio
            ref_set = set(reference.lower().split())
            hyp_set = set(hypothesis.lower().split())
            if not ref_set:
                return 0.0
            overlap = len(ref_set & hyp_set) / len(ref_set)
            return overlap
