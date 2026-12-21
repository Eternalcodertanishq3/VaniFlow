"""
Shared translation helpers for Phase 5:
- Deterministic glossary locking/restoration (placeholder substitution)
- Sentence-safe chunking under provider character limits (e.g. Sarvam mayura:v1 <= 900 chars)
- Duration-aware target character budget estimation
"""

from __future__ import annotations

import re

_PLACEHOLDER_PREFIX = "VFGLOSS"
_SPLIT_PUNCT_RE = re.compile(r"(?<=[.!?।॥;:,])\s+")


def lock_glossary_terms(
    text: str,
    glossary: dict[str, str] | None,
) -> tuple[str, dict[str, str]]:
    """
    Replace glossary source terms in `text` with opaque tokens before MT,
    returning `(locked_text, token_to_target_map)`.
    Longest source phrases are matched first (case-insensitive word boundaries).
    """
    if not text or not glossary:
        return text, {}

    locked = text
    replacements: dict[str, str] = {}
    items = sorted(
        ((k.strip(), v.strip()) for k, v in glossary.items() if k.strip() and v.strip()),
        key=lambda kv: -len(kv[0]),
    )
    for idx, (src_term, tgt_term) in enumerate(items):
        pattern = re.compile(rf"(?<!\w){re.escape(src_term)}(?!\w)", re.IGNORECASE)
        if pattern.search(locked):
            token = f"__{_PLACEHOLDER_PREFIX}_{idx}__"
            locked = pattern.sub(token, locked)
            replacements[token] = tgt_term
    return locked, replacements


def restore_glossary_terms(
    translated_text: str,
    replacements: dict[str, str],
) -> str:
    """Restore locked glossary placeholders to their exact target terminology."""
    if not translated_text or not replacements:
        return translated_text

    result = translated_text
    for token, tgt_term in replacements.items():
        if token in result:
            result = result.replace(token, tgt_term)
        else:
            # Handle minor MT spacing/casing mutations around underscores
            inner = token.strip("_")
            fuzzy = re.compile(rf"_*\s*{re.escape(inner)}\s*_*", re.IGNORECASE)
            if fuzzy.search(result):
                result = fuzzy.sub(tgt_term, result)
            else:
                # Guarantee glossary term is still preserved if MT dropped placeholder
                result = f"{result} {tgt_term}".strip()
    return result


def split_text_for_limit(text: str, max_chars: int = 900) -> list[str]:
    """Split text along sentence/clause/word boundaries so every chunk is <= max_chars."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return [text]

    parts = _SPLIT_PUNCT_RE.split(cleaned)
    chunks: list[str] = []
    current = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) > max_chars:
            # Hard-split oversized clause along whitespace or raw char limit
            if current:
                chunks.append(current)
                current = ""
            words = part.split()
            word_buf = ""
            for word in words:
                if len(word) > max_chars:
                    if word_buf:
                        chunks.append(word_buf)
                        word_buf = ""
                    for i in range(0, len(word), max_chars):
                        chunks.append(word[i : i + max_chars])
                elif not word_buf:
                    word_buf = word
                elif len(word_buf) + 1 + len(word) <= max_chars:
                    word_buf = f"{word_buf} {word}"
                else:
                    chunks.append(word_buf)
                    word_buf = word
            if word_buf:
                current = word_buf
            continue

        if not current:
            current = part
        elif len(current) + 1 + len(part) <= max_chars:
            current = f"{current} {part}"
        else:
            chunks.append(current)
            current = part

    if current:
        chunks.append(current)
    return chunks or [text]


def estimate_target_char_budget(
    duration_ms: float,
    target_language: str,
    chars_per_second: float | None = None,
) -> int:
    """Estimate maximum speakable character count for a segment duration to limit >1.5x TTS overflow."""
    if duration_ms <= 0.0:
        return 0
    if chars_per_second is None:
        # Indic scripts pack more phonemes per char than English Latin text
        cps_map = {
            "en": 15.0,
            "hi": 13.0,
            "bn": 12.0,
            "mr": 12.5,
            "gu": 12.5,
            "pa": 12.5,
            "or": 12.0,
            "ta": 11.5,
            "te": 11.5,
            "kn": 11.5,
            "ml": 11.0,
        }
        chars_per_second = cps_map.get(str(target_language).lower(), 12.5)
    # Allow slight 1.35x slack so stitcher atempo handles minor expansion cleanly
    return max(16, int((duration_ms / 1000.0) * chars_per_second * 1.35))
