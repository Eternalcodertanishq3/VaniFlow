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
    """Scores translation quality using multilingual sentence embeddings."""

    MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
    MANIFEST_MODEL_ID = "paraphrase-multilingual-minilm-l12-v2"

    def __init__(
        self,
        threshold: float = 0.75,
        enabled: bool = True,
        model_manager: ModelManager | None = None,
        offline_mode: bool | None = None,
    ):
        self.threshold = threshold
        self.enabled = enabled
        self._model: Any = None
        self._model_load_failed = False
        self._load_lock = asyncio.Lock()
        self._model_manager = model_manager
        self._offline_mode = offline_mode

    def _get_model(self) -> Any:
        if self._model is None and not self._model_load_failed:
            is_offline = (
                bool(settings.offline_mode)
                if self._offline_mode is None
                else bool(self._offline_mode)
            )
            try:
                from sentence_transformers import SentenceTransformer

                model_target = self.MODEL_NAME
                manager = self._model_manager or ModelManager(
                    manifest_path=settings.model_manifest_path,
                    models_dir=settings.models_dir,
                    offline_mode=is_offline,
                )
                try:
                    resolved = manager.resolve_verified_path(
                        self.MANIFEST_MODEL_ID, offline_mode=is_offline
                    )
                    if resolved.exists():
                        model_target = str(resolved)
                except Exception as resolve_err:
                    log.debug(
                        "embedding_manifest_resolve_skipped",
                        model=self.MANIFEST_MODEL_ID,
                        offline_mode=is_offline,
                        reason=str(resolve_err),
                    )

                self._model = SentenceTransformer(
                    model_target,
                    local_files_only=is_offline,
                )
                log.info(
                    "embedding_model_loaded",
                    model=self.MODEL_NAME,
                    source=model_target,
                    offline_mode=is_offline,
                )
            except Exception as e:
                log.warning(
                    "embedding_model_load_failed",
                    error=str(e),
                    fallback="embedding scoring disabled, BLEU-only",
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

    async def score(self, original_text: str, back_translated_text: str) -> EmbeddingScore:
        if not self.enabled:
            return EmbeddingScore(cosine_similarity=0.0, passed=False, model_used="disabled")

        model = await self._ensure_model()
        if model is None:
            return EmbeddingScore(cosine_similarity=0.0, passed=False, model_used="unavailable")

        if not original_text.strip() or not back_translated_text.strip():
            return EmbeddingScore(cosine_similarity=0.0, passed=False, model_used=self.MODEL_NAME)

        try:
            similarity = await asyncio.to_thread(
                self._compute_similarity_sync, model, original_text, back_translated_text
            )
            passed = similarity >= self.threshold
            log.debug(
                "embedding_similarity_scored",
                similarity=round(similarity, 3),
                threshold=self.threshold,
                passed=passed,
            )
            return EmbeddingScore(
                cosine_similarity=similarity, passed=passed, model_used=self.MODEL_NAME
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
