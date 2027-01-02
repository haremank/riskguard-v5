"""Unique 6-level deterministic decision kernel shared by FastAPI gateway and CLI replay/diff."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from riskguard.gateway.rule_guards import (
    AppealEligibility,
    classify_appeal_eligibility,
    compute_rule_version_sha,
    topological_order_rules,
    validate_rule_config,
)
from riskguard.modeling.mondrian_cp import ConformalSet, mondrian_predict_set

Action = Literal["approve", "step_up_cap", "manual_review", "reject"]
KillSwitchMode = Literal["normal", "champion_only", "rules_only"]

_SEVERITY: dict[Action, int] = {
    "approve": 0,
    "step_up_cap": 1,
    "manual_review": 2,
    "reject": 3,
}


@dataclass(frozen=True)
class PolicyParams:
    """Frozen decision thresholds & version pins locked on M5/M6 (never tuned on M7)."""

    tau_rej: float
    tau_rev: float
    tau_step: float
    q0: float
    q1: float
    min_product_limit: float = 190.0
    step_up_limit_multiplier: float = 0.5
    model_version: str = "riskguard-v5-no_age"
    policy_version: str = "policy-m6-v1"
    prompt_version: str = "prompt-triage-v2"
    # F-02: policy-m6-v1 legacy replay keeps True; policy-m6-v2 sets False so tau_step is never masked by {0,1}.
    cp_gray_zone_triggers_step_up: bool = True
    # F-09: Independent fallback calibration parameters for champion_only degradation mode.
    champion_tau_rej: float | None = None
    champion_tau_rev: float | None = None
    champion_tau_step: float | None = None
    champion_q0: float | None = None
    champion_q1: float | None = None
    # Explicit fallback action for non-hard-reject traffic in rules_only mode (prevents accidental queue avalanches when overridden).
    rules_only_fallback_action: Action = "manual_review"
    # v7.0: When frozen policy flagged policy_constraint_violated=True, optionally downgrade auto-reject to this action.
    policy_constraint_violated: bool = False
    constraint_violation_action: Action | None = None


@dataclass(frozen=True)
class DecisionResult:
    action: Action
    limit_multiplier: float
    effective_limit: float
    conformal_set: ConformalSet
    reason_codes: list[str]
    appeal_eligibility: AppealEligibility
    hard_rule_hits: list[str]
    priority_level: str
    rule_version: str
    rule_version_sha: str
    needs_llm_triage: bool
    kill_switch_mode: KillSwitchMode
    effective_execution_mode: str = "normal"
    fallback_reason: str | None = None
    shadow_rule_hits: list[str] = field(default_factory=list)


def _to_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _match_condition(features: dict[str, Any], key: str, expected: Any) -> bool:
    if expected is None:
        return False
    for suffix, op in (("_gt", ">"), ("_ge", ">="), ("_lt", "<"), ("_le", "<=")):
        if key.endswith(suffix):
            col = key[: -len(suffix)]
            fval = _to_finite_float(features.get(col))
            fexp = _to_finite_float(expected)
            if fval is None or fexp is None:
                return False
            if op == ">":
                return fval > fexp
            if op == ">=":
                return fval >= fexp
            if op == "<":
                return fval < fexp
            return fval <= fexp
    val = features.get(key)
    if val is None:
        return False
    if isinstance(expected, bool):
        return isinstance(val, bool) and val is expected
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        fval = _to_finite_float(val)
        return fval is not None and fval == float(expected)
    return str(val) == str(expected)


def _rule_expired(rule: dict[str, Any], now_utc: datetime) -> bool:
    exp = rule.get("expires_at")
    if not exp:
        return False
    try:
        dt = datetime.fromisoformat(str(exp))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return now_utc > dt
    except ValueError:
        # Fail-Closed on malformed expires_at TTL: treat invalid TTL as expired so temporary rules cannot stay live forever.
        return True


def _in_canary_bucket(rule_id: str, features: dict[str, Any], traffic_pct: float) -> bool:
    if not math.isfinite(traffic_pct) or traffic_pct <= 0.0:
        return False
    if traffic_pct >= 100.0:
        return True
    raw_key = (
        features.get("routing_key")
        or features.get("entity_id")
        or features.get("idempotency_key")
        or features.get("TransactionID")
    )
    key = str(raw_key).strip() if raw_key is not None else ""
    if not key:
        # Fail-Closed: without a stable routing key, hashing "" collapses canary 10% into 0% or 100%.
        return False
    h = hashlib.sha256(f"{rule_id}:{key}".encode()).digest()
    bucket = int.from_bytes(h[:4], "big") % 10000
    return (bucket / 100.0) < traffic_pct


def evaluate_hard_rules(
    features: dict[str, Any],
    rule_config: dict[str, Any],
    *,
    include_shadow: bool = False,
    now_utc: datetime | None = None,
) -> tuple[list[dict[str, Any]], str, str]:
    """Validate DAG/priorities and evaluate enabled approved rules in deterministic topological order.

    v7.1 supports:
    - `depends_on` runtime gating (evaluated in topological order so child priority < parent works)
    - `expires_at` ISO-8601 UTC TTL auto-expiry (invalid TTL fails closed as expired)
    - `mode: enforce | shadow | canary` (`shadow` never blocks unless `include_shadow=True`)
    """
    ordered = topological_order_rules(validate_rule_config(rule_config))
    rule_version = str(rule_config.get("version", "rules-unknown"))
    rule_sha = compute_rule_version_sha(rule_config)
    hits: list[dict[str, Any]] = []
    matched_ids: set[str] = set()
    ts_now = now_utc if now_utc is not None else datetime.now(UTC)

    for rule in ordered:
        if not rule.get("enabled", False) or rule.get("status") != "approved":
            continue
        if _rule_expired(rule, ts_now):
            continue
        deps = [str(d) for d in (rule.get("depends_on") or [])]
        if deps and not all(d in matched_ids for d in deps):
            continue
        mode = str(rule.get("mode") or "enforce").strip().lower()
        if mode == "shadow" and not include_shadow:
            continue
        if mode == "canary":
            pct = float(rule.get("traffic_pct", 10.0))
            if not _in_canary_bucket(str(rule["id"]), features, pct):
                continue
        conds = rule.get("conditions") or {}
        if not conds:
            continue
        # Any uncalibrated null condition keeps the rule dormant rather than misfiring.
        if any(v is None for v in conds.values()):
            continue
        if all(_match_condition(features, k, v) for k, v in conds.items()):
            hits.append(rule)
            # Shadow rules MUST NEVER satisfy downstream enforce rules' depends_on chain!
            if mode != "shadow":
                matched_ids.add(str(rule["id"]))
    return hits, rule_version, rule_sha


def decide_single(
    *,
    features: dict[str, Any],
    champion_prob: float,
    challenger_prob: float | None,
    rule_config: dict[str, Any],
    policy: PolicyParams,
    kill_switch_mode: KillSwitchMode = "normal",
    top_reason_codes: list[str] | None = None,
) -> DecisionResult:
    """Apply the unique 6-level decision priority chain with DENY_OVERRIDES semantics.

    P0: Pre-model hard rule reject (limit_multiplier=0.0, HARD_REJECT_NO_APPEAL)
    P1: Conformal EMPTY defensive fallback -> manual_review (RC_CONFORMAL_EMPTY_SET)
    P2: p >= tau_rej -> reject (normal / champion_only)
    P3: tau_rev <= p < tau_rej -> manual_review (queue locked <= K)
    P4: tau_step <= p < tau_rev OR conformal_set == '{0,1}' -> step_up_cap (50% haircut clamped at min_product_limit)
    P5: Otherwise -> approve (limit_multiplier=1.0, 0 LLM calls)
    """
    raw_limit = features.get("proposed_credit_limit")
    parsed_limit = _to_finite_float(raw_limit)
    proposed_limit = parsed_limit if parsed_limit is not None else policy.min_product_limit
    all_hits, rule_version, rule_sha = evaluate_hard_rules(features, rule_config, include_shadow=True)
    hits = [r for r in all_hits if str(r.get("mode") or "enforce").strip().lower() != "shadow"]
    shadow_hit_ids = [str(r["id"]) for r in all_hits if str(r.get("mode") or "enforce").strip().lower() == "shadow"]
    hit_ids = [str(r["id"]) for r in hits]
    reason_codes: list[str] = [str(r.get("reason_code") or r["id"]) for r in hits]

    # P0: hard reject immediately terminates with HARD_REJECT_NO_APPEAL and NEVER invokes LLM triage.
    hard_reject_hit = any(r.get("action") == "reject" for r in hits)
    if hard_reject_hit:
        safe_p = _to_finite_float(challenger_prob if challenger_prob is not None else champion_prob)
        cset_p0: ConformalSet = (
            mondrian_predict_set(min(max(safe_p, 0.0), 1.0), policy.q0, policy.q1)
            if (kill_switch_mode == "normal" and safe_p is not None)
            else "{0,1}"
        )
        return DecisionResult(
            action="reject",
            limit_multiplier=0.0,
            effective_limit=0.0,
            conformal_set=cset_p0,
            reason_codes=reason_codes,
            appeal_eligibility=classify_appeal_eligibility("reject", hard_rule_hit=True),
            hard_rule_hits=hit_ids,
            priority_level="P0_HARD_RULE_REJECT",
            rule_version=rule_version,
            rule_version_sha=rule_sha,
            needs_llm_triage=False,
            kill_switch_mode=kill_switch_mode,
            effective_execution_mode=kill_switch_mode,
            shadow_rule_hits=shadow_hit_ids,
        )

    # Track soft rule floor under DENY_OVERRIDES aggregation.
    floor_action: Action = "approve"
    for r in hits:
        ra = str(r.get("action", "approve"))
        if ra in _SEVERITY and _SEVERITY[ra] > _SEVERITY[floor_action]:  # type: ignore[index]
            floor_action = ra  # type: ignore[assignment]

    if kill_switch_mode == "rules_only":
        reason_codes.append("RC_KILL_SWITCH_RULES_ONLY")
        action: Action = policy.rules_only_fallback_action
        if _SEVERITY[floor_action] > _SEVERITY[action]:
            action = floor_action
        if action == "approve":
            lm, eff_lim = 1.0, round(proposed_limit, 2)
        elif action == "step_up_cap":
            lm = policy.step_up_limit_multiplier
            eff_lim = round(max(policy.min_product_limit, lm * proposed_limit), 2)
        else:
            lm, eff_lim = 0.0, 0.0
        return DecisionResult(
            action=action,
            limit_multiplier=lm,
            effective_limit=eff_lim,
            conformal_set="{0,1}",
            reason_codes=reason_codes,
            appeal_eligibility=classify_appeal_eligibility(action, hard_rule_hit=False),
            hard_rule_hits=hit_ids,
            priority_level="KILL_SWITCH_RULES_ONLY",
            rule_version=rule_version,
            rule_version_sha=rule_sha,
            needs_llm_triage=(action == "manual_review"),
            kill_switch_mode=kill_switch_mode,
            effective_execution_mode="rules_only",
            fallback_reason="KILL_SWITCH_RULES_ONLY",
            shadow_rule_hits=shadow_hit_ids,
        )

    # Active decision probability & mode-specific calibrated thresholds (F-09)
    effective_mode: str = kill_switch_mode
    fallback_reason: str | None = None
    if kill_switch_mode == "champion_only" or challenger_prob is None:
        if kill_switch_mode == "normal" and challenger_prob is None:
            effective_mode = "champion_only"
            fallback_reason = "CHALLENGER_PROB_MISSING"
        p_opt = _to_finite_float(champion_prob)
        if p_opt is None or not (0.0 <= p_opt <= 1.0):
            reason_codes.append("RC_INVALID_MODEL_SCORE")
            return DecisionResult(
                action="manual_review",
                limit_multiplier=0.0,
                effective_limit=0.0,
                conformal_set="{0,1}",
                reason_codes=reason_codes,
                appeal_eligibility=classify_appeal_eligibility("manual_review", hard_rule_hit=False),
                hard_rule_hits=hit_ids,
                priority_level="P1_INVALID_MODEL_SCORE",
                rule_version=rule_version,
                rule_version_sha=rule_sha,
                needs_llm_triage=False,
                kill_switch_mode=kill_switch_mode,
                effective_execution_mode=effective_mode,
                fallback_reason="NON_FINITE_OR_OUT_OF_RANGE_PROB",
                shadow_rule_hits=shadow_hit_ids,
            )
        p = p_opt
        eff_tau_rej = policy.champion_tau_rej if policy.champion_tau_rej is not None else policy.tau_rej
        eff_tau_rev = policy.champion_tau_rev if policy.champion_tau_rev is not None else policy.tau_rev
        eff_tau_step = policy.champion_tau_step if policy.champion_tau_step is not None else policy.tau_step
        eff_q0 = policy.champion_q0 if policy.champion_q0 is not None else policy.q0
        eff_q1 = policy.champion_q1 if policy.champion_q1 is not None else policy.q1
        cset = mondrian_predict_set(p, eff_q0, eff_q1)
        if cset == "EMPTY":
            cset = "{0,1}"  # champion_only disables Challenger Mondrian EMPTY gating
        model_rc = "RC_SCORECARD_LOW_POINTS"
    else:
        p_opt = _to_finite_float(challenger_prob)
        if p_opt is None or not (0.0 <= p_opt <= 1.0):
            reason_codes.append("RC_INVALID_MODEL_SCORE")
            return DecisionResult(
                action="manual_review",
                limit_multiplier=0.0,
                effective_limit=0.0,
                conformal_set="{0,1}",
                reason_codes=reason_codes,
                appeal_eligibility=classify_appeal_eligibility("manual_review", hard_rule_hit=False),
                hard_rule_hits=hit_ids,
                priority_level="P1_INVALID_MODEL_SCORE",
                rule_version=rule_version,
                rule_version_sha=rule_sha,
                needs_llm_triage=False,
                kill_switch_mode=kill_switch_mode,
                effective_execution_mode=effective_mode,
                fallback_reason="NON_FINITE_OR_OUT_OF_RANGE_PROB",
                shadow_rule_hits=shadow_hit_ids,
            )
        p = p_opt
        eff_tau_rej = policy.tau_rej
        eff_tau_rev = policy.tau_rev
        eff_tau_step = policy.tau_step
        cset = mondrian_predict_set(p, policy.q0, policy.q1)
        model_rc = "RC_SHAP_RISK_FACTOR"

    # P1: Defensive quantile gap fallback (NOT feature-space OOD proof)
    if kill_switch_mode == "normal" and cset == "EMPTY":
        reason_codes.append("RC_CONFORMAL_EMPTY_SET")
        return DecisionResult(
            action="manual_review",
            limit_multiplier=0.0,
            effective_limit=0.0,
            conformal_set=cset,
            reason_codes=reason_codes,
            appeal_eligibility=classify_appeal_eligibility("manual_review", hard_rule_hit=False),
            hard_rule_hits=hit_ids,
            priority_level="P1_CONFORMAL_EMPTY",
            rule_version=rule_version,
            rule_version_sha=rule_sha,
            needs_llm_triage=True,
            kill_switch_mode=kill_switch_mode,
            effective_execution_mode=effective_mode,
            fallback_reason=fallback_reason,
            shadow_rule_hits=shadow_hit_ids,
        )

    # P2 - P5 (F-02: cp_gray_zone_triggers_step_up=False keeps tau_step authoritative while recording gray-zone code)
    gray_zone_triggers = policy.cp_gray_zone_triggers_step_up and (kill_switch_mode == "normal") and (cset == "{0,1}")
    if p >= eff_tau_rej:
        if policy.policy_constraint_violated and policy.constraint_violation_action is not None:
            action = policy.constraint_violation_action
            priority_level = "P2_CONSTRAINT_DOWNGRADE"
            reason_codes.append("RC_POLICY_CONSTRAINT_DOWNGRADE")
        else:
            action = "reject"
            priority_level = "P2_TAU_REJECT"
            reason_codes.append(model_rc)
    elif p >= eff_tau_rev:
        action = "manual_review"
        priority_level = "P3_TAU_REVIEW"
        reason_codes.append(model_rc)
    elif p >= eff_tau_step or gray_zone_triggers:
        action = "step_up_cap"
        priority_level = "P4_STEP_UP_CAP"
        if kill_switch_mode == "normal" and cset == "{0,1}":
            reason_codes.append("RC_CONFORMAL_GRAY_ZONE")
        else:
            reason_codes.append(model_rc)
    else:
        action = "approve"
        priority_level = "P5_AUTO_APPROVE"
        if kill_switch_mode == "normal" and cset == "{0,1}":
            reason_codes.append("RC_CONFORMAL_GRAY_ZONE")

    if _SEVERITY[floor_action] > _SEVERITY[action]:
        action = floor_action
        priority_level = f"SOFT_RULE_FLOOR_{floor_action.upper()}"

    if top_reason_codes and action != "approve":
        for rc in top_reason_codes:
            if rc not in reason_codes:
                reason_codes.append(rc)

    if action == "approve":
        limit_mult = 1.0
        eff_limit = proposed_limit
    elif action == "step_up_cap":
        limit_mult = policy.step_up_limit_multiplier
        eff_limit = max(policy.min_product_limit, limit_mult * proposed_limit)
    else:
        limit_mult = 0.0
        eff_limit = 0.0

    return DecisionResult(
        action=action,
        limit_multiplier=limit_mult,
        effective_limit=round(eff_limit, 2),
        conformal_set=cset,
        reason_codes=reason_codes,
        appeal_eligibility=classify_appeal_eligibility(action, hard_rule_hit=False),
        hard_rule_hits=hit_ids,
        priority_level=priority_level,
        rule_version=rule_version,
        rule_version_sha=rule_sha,
        needs_llm_triage=(action == "manual_review"),
        kill_switch_mode=kill_switch_mode,
        effective_execution_mode=effective_mode,
        fallback_reason=fallback_reason,
        shadow_rule_hits=shadow_hit_ids,
    )
