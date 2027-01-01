"""Strict Pydantic v2 schema for bounded Multimodal / Appeal Triage verdicts."""
from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EvidenceDirection = Literal["mitigating", "aggravating", "contradictory", "insufficient"]
EvidenceReasonCode = Literal[
    "VERIFIED_INCOME_MATCH",
    "TRAVEL_NOTICE_CONFIRMED",
    "CROSS_FIELD_CONTRADICTION",
    "STOLEN_IDENTITY_INDICATOR",
    "FABRICATED_DOCUMENT_CLUE",
    "NO_ACTIONABLE_SIGNAL",
]


class TriageEvidenceVerdict(BaseModel):
    """Constrained verdict forbidding raw action overrides; only bounded log-odds delta in [-1.5, +1.5]."""

    model_config = ConfigDict(extra="forbid", strict=False)

    evidence_direction: EvidenceDirection
    log_odds_delta: float = Field(ge=-1.5, le=1.5)
    reason_code: EvidenceReasonCode
    confidence: float = Field(ge=0.0, le=1.0)
    contradiction_fields: list[str] = Field(default_factory=list, max_length=6)


def apply_bounded_log_odds(
    base_prob: float,
    log_odds_delta: float,
    *,
    max_abs_delta: float = 1.5,
    eps: float = 1e-6,
) -> float:
    """Compute p_post = sigmoid(logit(p_gbdt) + clamp(delta, -max_abs_delta, +max_abs_delta))."""
    p = min(max(float(base_prob), eps), 1.0 - eps)
    delta = float(log_odds_delta)
    if not math.isfinite(delta):
        delta = 0.0
    delta = min(max(delta, -abs(max_abs_delta)), abs(max_abs_delta))
    logit_p = math.log(p / (1.0 - p))
    z = min(max(logit_p + delta, -30.0), 30.0)
    return float(1.0 / (1.0 + math.exp(-z)))
