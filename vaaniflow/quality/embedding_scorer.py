"""
EmbeddingQualityScorer — semantic similarity scoring for translation QA.

Upgrades BackTranslationQualityScorer's BLEU-only approach with a
multilingual sentence-embedding cosine similarity score, which better
captures meaning-preservation than n-gram overlap.

Model: paraphrase-multilingual-MiniLM-L12-v2
  - 118MB, CPU-friendly, ~50ms per sentence pair on CPU
  - Trained on 50+ languages including Hindi, Tamil, Bengali, etc.
  - Far more robust to valid paraphrasing than BLEU

Runs ALONGSIDE BLEU, not instead of it — BackTranslationScore now reports
both, with passing EITHER metric being sufficient (they catch different
failure modes: BLEU catches lexical/numeric errors, embeddings catch
meaning-preserving paraphrases that BLEU wrongly penalizes).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import structlog

from vaaniflow.config import settings
from vaaniflow.models_manager import ModelManager

log = structlog.get_logger(__name__)


@dataclass
class EmbeddingScore:
    cosine_similarity: float  # 0.0 - 1.0
    passed: bool
    model_used: str


class EmbeddingQualityScorer:
    """
    Scores translation quality using multilingual sentence embeddings.
    Prefers commercial-safe Indic-inclusive models (`multilingual-e5-small` MIT or
    `bge-m3` MIT covering all 10 Indian languages including or, pa, ta, te),
    falling back to `paraphrase-multilingual-MiniLM-L12-v2` if already cached.
    """

    MODEL_NAME = "intfloat/multilingual-e5-small"
    MANIFEST_MODEL_ID = "multilingual-e5-small"
    FALLBACK_MODEL_ID = "paraphrase-multilingual-minilm-l12-v2"
    FALLBACK_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(
        self,
        threshold: float = 0.75,
        enabled: bool = True,
        model_manager: ModelManager | None = None,
        offline_mode: bool | None = None,
        model_id: str | None = None,
    ):
        self.threshold = threshold
        self.enabled = enabled
        self._model: Any = None
        self._model_load_failed = False
        self._load_lock = asyncio.Lock()
        self._model_manager = model_manager
        self._offline_mode = offline_mode
        self._active_model_name = self.MODEL_NAME
        if model_id:
            self.MANIFEST_MODEL_ID = model_id
            self._active_model_name = model_id

    def _get_model(self) -> Any:
        if self._model is None and not self._model_load_failed:
            is_offline = (
                bool(settings.offline_mode)
                if self._offline_mode is None
                else bool(self._offline_mode)
            )
            try:
                from sentence_transformers import SentenceTransformer

                model_target = self._active_model_name
                manager = self._model_manager or ModelManager(
                    manifest_path=settings.model_manifest_path,
                    models_dir=settings.models_dir,
                    offline_mode=is_offline,
                )
                candidates = [
                    (self.MANIFEST_MODEL_ID, self._active_model_name),
                    (self.FALLBACK_MODEL_ID, self.FALLBACK_MODEL_NAME),
                ]
                chosen_id, chosen_name = candidates[0]
                try:
                    manifest = manager.load_manifest()
                    manifest_ids = {m.id for m in manifest.models}
                    for cand_id, cand_name in candidates:
                        if cand_id in manifest_ids:
                            chosen_id, chosen_name = cand_id, cand_name
                            break
                except Exception:
                    pass

                resolved_target: str | None = None
                try:
                    resolved = manager.resolve_verified_path(
                        chosen_id, offline_mode=is_offline
                    )
                    if resolved.exists():
                        resolved_target = str(resolved)
                        self._active_model_name = chosen_name
                except Exception as resolve_err:
                    log.debug(
                        "embedding_manifest_resolve_skipped",
                        model=chosen_id,
                        offline_mode=is_offline,
                        reason=str(resolve_err),
                    )
                if resolved_target is not None:
                    model_target = resolved_target
                elif is_offline:
                    self._active_model_name = chosen_name
                    model_target = chosen_name

                self._model = SentenceTransformer(
                    model_target,
                    local_files_only=is_offline,
                )
                log.info(
                    "embedding_model_loaded",
                    model=self._active_model_name,
                    source=model_target,
                    offline_mode=is_offline,
                )
            except Exception as e:
                log.warning(
                    "embedding_model_load_failed",
                    error=str(e),
                    fallback="embedding scoring disabled, BLEU/chrF++ only",
                )
                self._model_load_failed = True
        return self._model

    async def _ensure_model(self) -> Any:
        if self._model is not None or self._model_load_failed:
            return self._model
        async with self._load_lock:
            if self._model is None and not self._model_load_failed:
                return await asyncio.to_thread(self._get_model)
            return self._model

    async def score_cross_lingual(self, source_text: str, target_text: str) -> EmbeddingScore:
        """Directly score cross-lingual semantic equivalence without back-translation roundtrip."""
        return await self.score(source_text, target_text)

    @staticmethod
    def _compute_batch_similarity_sync(
        model: Any, texts_a: list[str], texts_b: list[str], batch_size: int = 64
    ) -> list[float]:
        import numpy as np

        bs = max(1, min(batch_size, len(texts_a)))
        emb_a = model.encode(texts_a, normalize_embeddings=True, batch_size=bs)
        emb_b = model.encode(texts_b, normalize_embeddings=True, batch_size=bs)
        dots = np.sum(np.asarray(emb_a) * np.asarray(emb_b), axis=-1)
        return [float(max(0.0, min(1.0, float(v)))) for v in dots]

    async def score_batch(
        self, pairs: list[tuple[str, str]], batch_size: int = 64
    ) -> list[EmbeddingScore]:
        """Score a batch of text pairs using batched encoder inference."""
        if not pairs:
            return []
        if not self.enabled:
            return [
                EmbeddingScore(cosine_similarity=0.0, passed=False, model_used="disabled")
                for _ in pairs
            ]
        model = await self._ensure_model()
        if model is None:
            return [
                EmbeddingScore(cosine_similarity=0.0, passed=False, model_used="unavailable")
                for _ in pairs
            ]

        is_e5 = "e5" in self._active_model_name.lower()
        effective_threshold = max(self.threshold, 0.85) if is_e5 else self.threshold
        texts_a = [f"passage: {a}" if is_e5 else a for a, _ in pairs]
        texts_b = [f"passage: {b}" if is_e5 else b for _, b in pairs]
        sims = await asyncio.to_thread(
            self._compute_batch_similarity_sync, model, texts_a, texts_b, batch_size
        )
        return [
            EmbeddingScore(
                cosine_similarity=s,
                passed=(bool(a.strip() and b.strip()) and s >= effective_threshold),
                model_used=self._active_model_name,
            )
            for (a, b), s in zip(pairs, sims)
        ]

    async def score(self, original_text: str, back_translated_text: str) -> EmbeddingScore:
        if not self.enabled:
            return EmbeddingScore(cosine_similarity=0.0, passed=False, model_used="disabled")

        model = await self._ensure_model()
        if model is None:
            return EmbeddingScore(cosine_similarity=0.0, passed=False, model_used="unavailable")

        if not original_text.strip() or not back_translated_text.strip():
            return EmbeddingScore(
                cosine_similarity=0.0, passed=False, model_used=self._active_model_name
            )

        try:
            model_name_lower = self._active_model_name.lower()
            is_e5 = "e5" in model_name_lower
            effective_threshold = max(self.threshold, 0.85) if is_e5 else self.threshold
            enc_a = f"passage: {original_text}" if is_e5 else original_text
            enc_b = f"passage: {back_translated_text}" if is_e5 else back_translated_text

            similarity = await asyncio.to_thread(
                self._compute_similarity_sync, model, enc_a, enc_b
            )
            passed = similarity >= effective_threshold
            log.debug(
                "embedding_similarity_scored",
                similarity=round(similarity, 3),
                threshold=effective_threshold,
                passed=passed,
                model=self._active_model_name,
            )
            return EmbeddingScore(
                cosine_similarity=similarity,
                passed=passed,
                model_used=self._active_model_name,
            )
        except Exception as e:
            log.warning("embedding_scoring_failed", error=str(e))
            return EmbeddingScore(cosine_similarity=0.0, passed=False, model_used="error_fallback")

    def _compute_similarity_sync(self, model: Any, text_a: str, text_b: str) -> float:
        import numpy as np

        embeddings = model.encode([text_a, text_b], convert_to_numpy=True)
        a, b = embeddings[0], embeddings[1]
        norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        cosine_sim = float(np.dot(a, b) / (norm_a * norm_b))
        return max(0.0, min(1.0, cosine_sim))
