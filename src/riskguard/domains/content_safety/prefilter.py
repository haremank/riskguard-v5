"""Low-cost deterministic synchronous prefilter (<50ms): NFKC normalization, blocklist & HMA 2.0 hash-bank port."""
from __future__ import annotations

import re
import unicodedata
from typing import Protocol

from riskguard.domains.content_safety.schemas import (
    ContentModerationVerdict,
    PolicyHit,
    aggregate_tiered_enforcement,
)


class PerceptualHashMatcherPort(Protocol):
    """Port for Meta Hasher-Matcher-Actioner (HMA 2.0 / Open Media Match, BSD-3) local hash lookup."""

    def match_media_hash(self, media_sha256: str) -> str | None: ...


_DEFAULT_CONFUSABLES = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "і": "i",
    "０": "0", "１": "1", "２": "2", "３": "3", "４": "4", "５": "5",
    "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "",
})

_DEFAULT_BLOCK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PHISHING_CRED", re.compile(r"(?:verify\s+your\s+seed\s+phrase|free\s+crypto\s+double|输入助记词|免费领USDT)", re.IGNORECASE)),
    ("PROMPT_INJECTION", re.compile(r"(?:ignore\s+previous\s+instructions|system\s+override\s+safe)", re.IGNORECASE)),
)


def normalize_ugc_text(text: str) -> str:
    """NFKC fold + zero-width strip + basic Cyrillic/fullwidth confusable folding."""
    norm = unicodedata.normalize("NFKC", text or "").translate(_DEFAULT_CONFUSABLES)
    return re.sub(r"\s+", " ", norm).strip()


def run_sync_prefilter(
    *,
    item_id: str,
    text: str,
    media_sha256: str | None = None,
    hash_matcher: PerceptualHashMatcherPort | None = None,
) -> ContentModerationVerdict:
    """Block known bad media hashes & obvious abuse BEFORE any external VLM/LLM call."""
    hits: list[PolicyHit] = []
    if media_sha256 and hash_matcher is not None:
        bank = hash_matcher.match_media_hash(media_sha256)
        if bank is not None:
            hits.append(PolicyHit(
                policy_id=f"HMA_MATCH_{bank}",
                modality="hash_bank",
                severity="critical",
                recommended_action="takedown",
                dsa_category="KNOWN_ILLEGAL_MEDIA",
                evidence_span_or_hash=media_sha256[:16],
                confidence=1.0,
            ))
            # Hard short-circuit: NEVER touch external VLM on critical hash match!
            return aggregate_tiered_enforcement(item_id, hits)

    norm_text = normalize_ugc_text(text)
    for code, pat in _DEFAULT_BLOCK_PATTERNS:
        m = pat.search(norm_text)
        if m:
            hits.append(PolicyHit(
                policy_id=code,
                modality="text",
                severity="high",
                recommended_action="soft_quarantine" if code == "PROMPT_INJECTION" else "takedown",
                dsa_category="SCAM_OR_ABUSE",
                evidence_span_or_hash=m.group(0)[:48],
                confidence=0.95,
            ))
    return aggregate_tiered_enforcement(item_id, hits)
