"""Strict multi-label content moderation verdict, Tiered Enforcement Matrix & EU DSA Art. 17 Statement of Reasons.

Unlike credit fraud's 4-tier linear action & +/-1.5 log-odds delta, content safety supports:
- Multi-label policy_hits[]
- Cross-modal max-severity override (benign text + severe image MUST trigger takedown immediately!)
- Non-binary tiered actions (throttle / label / demote / geo_block / quarantine / takedown / suspend / ban)
- Standardized EU DSA Art. 17 Statement of Reasons & fresh-moderator appeals
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TieredAction = Literal[
    "pass",
    "friction_captcha",
    "shadow_throttle",
    "label_warning",
    "demote",
    "geo_block",
    "soft_quarantine",
    "takedown",
    "account_suspend",
    "account_ban",
]

SeverityTier = Literal["none", "low", "medium", "high", "critical"]
_SEVERITY_RANK: dict[SeverityTier, int] = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
_ACTION_RANK: dict[TieredAction, int] = {
    "pass": 0, "friction_captcha": 1, "label_warning": 2, "shadow_throttle": 3,
    "demote": 4, "geo_block": 5, "soft_quarantine": 6, "takedown": 7,
    "account_suspend": 8, "account_ban": 9,
}


class PolicyHit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    policy_id: str
    modality: Literal["text", "image", "video", "audio", "account_graph", "hash_bank"]
    severity: SeverityTier
    recommended_action: TieredAction
    dsa_category: str = "POLICY_VIOLATION"
    evidence_span_or_hash: str = ""
    confidence: float = Field(ge=0.0, le=1.0)


class ContentModerationVerdict(BaseModel):
    """Multi-label strict verdict replacing binary credit actions & bounded +/-1.5 log-odds."""

    model_config = ConfigDict(extra="forbid", strict=True)

    item_id: str
    policy_hits: list[PolicyHit] = Field(default_factory=list)
    final_actions: list[TieredAction] = Field(default_factory=list)
    max_severity: SeverityTier = "none"
    send_to_external_vlm: bool = False
    route_to_human_appeal_queue: bool = False
    fresh_moderator_required: bool = True
    needs_secondary_eval: bool = False


def aggregate_tiered_enforcement(item_id: str, hits: list[PolicyHit]) -> ContentModerationVerdict:
    """Cross-modal max-severity override: critical image/hash hit overrides benign text immediately."""
    if not hits:
        # Decouple prefilter-miss from punitive soft_quarantine: flag for async secondary classification.
        return ContentModerationVerdict(
            item_id=item_id,
            final_actions=["pass"],
            max_severity="none",
            send_to_external_vlm=False,
            route_to_human_appeal_queue=False,
            needs_secondary_eval=True,
        )

    max_sev = max((h.severity for h in hits), key=lambda s: _SEVERITY_RANK[s])
    actions = sorted({h.recommended_action for h in hits}, key=lambda a: _ACTION_RANK[a], reverse=True)
    # Critical media/hash bank hits MUST NEVER be forwarded to third-party VLM APIs!
    has_hash_or_critical = any(h.modality == "hash_bank" or h.severity == "critical" for h in hits)
    return ContentModerationVerdict(
        item_id=item_id,
        policy_hits=hits,
        final_actions=actions,
        max_severity=max_sev,
        send_to_external_vlm=(not has_hash_or_critical and max_sev in ("low", "medium")),
        route_to_human_appeal_queue=(max_sev in ("medium", "high")),
        fresh_moderator_required=True,
    )


def build_dsa_statement_of_reasons(
    *,
    verdict: ContentModerationVerdict,
    automated_detection: bool,
    automated_decision: bool,
    territorial_scope: str = "EU",
    legal_or_tos_ground: str = "TOS_VIOLATION",
) -> dict[str, object]:
    """Generate EU DSA Art. 17 / Art. 24(5) Transparency Database compatible Statement of Reasons."""
    return {
        "schema": "eu-dsa-sor/1.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "item_id": verdict.item_id,
        "decision_visibility_actions": verdict.final_actions,
        "decision_ground": legal_or_tos_ground,
        "categories": sorted({h.dsa_category for h in verdict.policy_hits}) or ["NONE"],
        "territorial_scope": territorial_scope,
        "automated_detection": automated_detection,
        "automated_decision": automated_decision,
        "redress_possibilities": ["INTERNAL_COMPLAINT_HANDLING_FRESH_REVIEWER", "OUT_OF_COURT_DISPUTE_SETTLEMENT"],
    }
