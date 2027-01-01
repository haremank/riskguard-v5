"""Read-only tools for the Within-Case Triage Agent (zero write/approve/deploy privileges)."""
from __future__ import annotations

import json
import sqlite3
from typing import Any

from riskguard.config import load_yaml
from riskguard.modeling.challenger import MonotoneLightGBMChallenger
from riskguard.modeling.scorecard import PDOScorecard

_POLICY_CACHE: dict[str, Any] | None = None


def _get_policy_clauses() -> dict[str, dict[str, Any]]:
    global _POLICY_CACHE
    if _POLICY_CACHE is None:
        raw = load_yaml("configs/policy_clauses.yaml")
        _POLICY_CACHE = {str(c["code"]): c for c in (raw.get("clauses") or [])}
    return _POLICY_CACHE


def tool_get_decision_context(decision_id: str, conn: sqlite3.Connection) -> dict[str, Any]:
    """Read-only Tool 1: Fetch immutable decision snapshot (features redacted/canonical)."""
    row = conn.execute("SELECT * FROM decisions WHERE decision_id = ?", (decision_id,)).fetchone()
    if row is None:
        return {"found": False, "decision_id": decision_id}
    return {
        "found": True,
        "decision_id": row["decision_id"],
        "request_month": row["request_month"],
        "feature_sha256": row["feature_sha256"],
        "model_version": row["model_version"],
        "rule_version": row["rule_version"],
        "policy_version": row["policy_version"],
        "champion_score": float(row["champion_score"]),
        "challenger_prob": float(row["challenger_prob"]) if row["challenger_prob"] is not None else None,
        "conformal_set": row["conformal_set"],
        "action": row["action"],
        "limit_multiplier": float(row["limit_multiplier"]),
        "reason_codes": json.loads(row["reason_codes_json"]),
        "kill_switch_mode": row["kill_switch_mode"],
        "features": json.loads(row["features_json"]),
    }


def tool_get_model_attributions(
    features: dict[str, Any],
    champion: PDOScorecard,
    challenger: MonotoneLightGBMChallenger,
    *,
    top_k: int = 3,
) -> dict[str, Any]:
    """Read-only Tool 2: Compute non-sensitive Champion negative points & Challenger TreeSHAP Top-3."""
    champ_out = champion.predict_single(features, top_k_reasons=top_k)
    chall_out = challenger.predict_single(features, include_shap=True, top_k_reasons=top_k)
    return {
        "champion_score": round(champ_out["score"], 4),
        "champion_prob": round(champ_out["prob"], 6),
        "champion_top_negative_factors": champ_out["reason_factors"],
        "challenger_prob": round(chall_out["prob"], 6),
        "challenger_top_shap_factors": chall_out["shap_top_factors"],
    }


def tool_lookup_policy_clauses(reason_codes: list[str]) -> list[dict[str, Any]]:
    """Read-only Tool 3: Deterministic YAML registry mapping reason codes -> regulatory principles."""
    registry = _get_policy_clauses()
    results: list[dict[str, Any]] = []
    for code in reason_codes:
        entry = registry.get(str(code))
        if entry is not None:
            results.append(dict(entry))
    return results


def tool_get_similar_resolved_stats(
    action: str, conformal_set: str, conn: sqlite3.Connection
) -> dict[str, Any]:
    """Read-only Tool 4: Aggregate historical human_overrides for similar action/conformal cohorts."""
    rows = conn.execute(
        """
        SELECT o.new_action, COUNT(*) AS cnt
        FROM human_overrides o
        JOIN decisions d ON o.decision_id = d.decision_id
        WHERE d.action = ? AND d.conformal_set = ?
        GROUP BY o.new_action
        """,
        (action, conformal_set),
    ).fetchall()
    counts = {str(r["new_action"]): int(r["cnt"]) for r in rows}
    total = sum(counts.values())
    return {
        "cohort_action": action,
        "cohort_conformal_set": conformal_set,
        "override_total": total,
        "override_distribution": counts,
    }


TOOL_REGISTRY_NAMES: tuple[str, ...] = (
    "get_decision_context",
    "get_model_attributions",
    "lookup_policy_clauses",
    "get_similar_resolved_stats",
)
