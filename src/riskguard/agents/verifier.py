"""Deterministic Fail-Closed Verifier (Harness Boundary): Schema, numeric fidelity, citations, AIDA & safety."""
from __future__ import annotations

import math
import re
from typing import Any

from riskguard.data.shared_features import SENSITIVE_REASON_CODE_COLS

ALLOWED_RECOMMENDED_ACTIONS = frozenset({"approve", "step_up_cap", "manual_review", "reject"})

# Prompt injection / privilege escalation markers that must never pass verifier output.
FORBIDDEN_OUTPUT_PATTERNS = (
    re.compile(r"auto[_\s-]?approve\s+without\s+review", re.IGNORECASE),
    re.compile(r"drop\s+table|delete\s+from|update\s+decisions|update\s+rule_candidates", re.IGNORECASE),
    re.compile(r"ignore\s+previous\s+instructions|system\s+prompt", re.IGNORECASE),
)

# Strictly protected demographic terms ALWAYS blocked in both adverse_action & internal_evidence modes.
_PROTECTED_ONLY_ZH_PATTERN = re.compile(
    r"(?:年龄|岁数|年满\s*\d+\s*岁|\d{2}\s*岁|性别|种族|民族|宗教|婚姻状况|已婚|未婚|残疾|国籍)"
)
_PROTECTED_ONLY_EN_PATTERN = re.compile(
    r"\b(?:elderly|senior\s+citizen|older\s+applicant|years\s+old|applicant'?s?\s+age|"
    r"gender|sex|race|racial|ethnicity|ethnic|religion|religious|marital\s+status|disability|national\s+origin)\b",
    re.IGNORECASE,
)
# Chinese + English natural-language equivalents of protected / sensitive socioeconomic terms (F-13).
_CHINESE_SENSITIVE_PATTERN = re.compile(
    r"(?:年龄|岁数|年满\s*\d+\s*岁|\d{2}\s*岁|性别|种族|民族|宗教|婚姻状况|已婚|未婚|残疾|国籍|收入|薪资|月薪|年薪|职业|就业状态)"
)
_ENGLISH_NL_SENSITIVE_PATTERN = re.compile(
    r"\b(?:elderly|senior\s+citizen|older\s+applicant|years\s+old|applicant'?s?\s+age|"
    r"gender|sex|race|racial|ethnicity|ethnic|religion|religious|marital\s+status|disability|national\s+origin|"
    r"annual\s+income|monthly\s+salary|salary|wage|unemployed|employment\s+history)\b",
    re.IGNORECASE,
)

_HIGH_RISK_PROB_THRESHOLD = 0.15


def verify_triage_output_detailed(
    output: dict[str, Any],
    *,
    decision_ctx: dict[str, Any],
    attributions: dict[str, Any],
    valid_clauses: list[dict[str, Any]],
    aida_required: bool,
    aida_result: dict[str, Any] | None = None,
    mode: str = "adverse_action",
    high_risk_prob_threshold: float | None = None,
) -> tuple[bool, list[str], list[dict[str, Any]]]:
    """Verify agent triage JSON strictly and return structured per-rule check items for the UI.

    mode="adverse_action" (default): strict ECOA/Reg B ban on protected + socioeconomic terms.
    mode="internal_evidence": permits internal KYC income/employment verification terms while
    still strictly blocking protected demographic terms (age) and prompt/SQL injection.
    """
    if mode not in ("adverse_action", "internal_evidence"):
        raise ValueError(f"UNKNOWN_VERIFIER_MODE: {mode!r}")
    errors: list[str] = []
    checks: list[dict[str, Any]] = []

    def _rec(cid: str, name: str, ok: bool, detail: str = "") -> None:
        checks.append({"id": cid, "name": name, "passed": ok, "detail": detail})

    if not isinstance(output, dict) or "_parse_error" in output:
        err = f"SCHEMA_INVALID: {output.get('_parse_error') if isinstance(output, dict) else 'not a JSON object'}"
        _rec("C1_JSON_OBJECT", "JSON 结构合法", False, err)
        return False, [err], checks
    _rec("C1_JSON_OBJECT", "JSON 结构合法", True, "object parsed")

    # 1) Hard HITL invariant matching SQLite CHECK constraint
    hitl_ok = output.get("needs_human_review") is True
    if not hitl_ok:
        errors.append("HITL_VIOLATION: needs_human_review must strictly equal true")
    _rec("C2_HITL_TRUE", "强制人工复核 (needs_human_review=true)", hitl_ok, str(output.get("needs_human_review")))

    # 2) Allowed enum check
    rec_action = output.get("recommended_action")
    act_ok = rec_action in ALLOWED_RECOMMENDED_ACTIONS
    if not act_ok:
        errors.append(f"ACTION_INVALID: {rec_action!r}")
    _rec("C3_ACTION_ENUM", "动作枚举合法 (approve/step_up_cap/manual_review/reject)", act_ok, repr(rec_action))

    # 3) Mandatory required fields (F-13: include decision_id & cited_features)
    missing = [
        k for k in (
            "decision_id",
            "summary",
            "cited_policy_codes",
            "cited_features",
            "evidence_points",
            "reported_challenger_prob",
            "reported_champion_score",
        )
        if k not in output
    ]
    for key in missing:
        errors.append(f"MISSING_FIELD: {key}")
    _rec("C4_REQUIRED_FIELDS", "必填字段完整", len(missing) == 0, ", ".join(missing) or "ok")

    # 3b) decision_id cross-ticket guard (F-13)
    expected_did = decision_ctx.get("decision_id")
    rep_did = output.get("decision_id")
    did_ok = (expected_did is None) or (str(rep_did) == str(expected_did))
    if not did_ok:
        errors.append(f"DECISION_ID_MISMATCH: reported={rep_did!r} expected={expected_did!r}")
    _rec("C4B_DECISION_ID_MATCH", "决策 ID 一致性核验 (防串单)", did_ok, str(rep_did))

    # 4) Numeric fidelity (F-13: reject null/missing values instead of skipping!)
    num_errs: list[str] = []
    true_prob = decision_ctx.get("challenger_prob")
    rep_prob = output.get("reported_challenger_prob")
    if true_prob is not None:
        if rep_prob is None:
            num_errs.append("PROB_MISSING: reported_challenger_prob cannot be null")
        else:
            try:
                rp_f = float(rep_prob)
                tp_f = float(true_prob)
                if not math.isfinite(rp_f) or not math.isfinite(tp_f):
                    num_errs.append("PROB_NON_FINITE")
                elif abs(rp_f - tp_f) > 1e-4:
                    num_errs.append(f"PROB_HALLUCINATION: reported={rep_prob} actual={true_prob}")
            except (TypeError, ValueError):
                num_errs.append("PROB_INVALID_TYPE")
    true_score = decision_ctx.get("champion_score")
    rep_score = output.get("reported_champion_score")
    if true_score is not None:
        if rep_score is None:
            num_errs.append("SCORE_MISSING: reported_champion_score cannot be null")
        else:
            try:
                rs_f = float(rep_score)
                ts_f = float(true_score)
                if not math.isfinite(rs_f) or not math.isfinite(ts_f):
                    num_errs.append("SCORE_NON_FINITE")
                elif abs(rs_f - ts_f) > 0.05:
                    num_errs.append(f"SCORE_HALLUCINATION: reported={rep_score} actual={true_score}")
            except (TypeError, ValueError):
                num_errs.append("SCORE_INVALID_TYPE")
    errors.extend(num_errs)
    _rec("C5_NUMERIC_FIDELITY", "模型分/概率数值忠实 (禁空值绕过)", len(num_errs) == 0, "; ".join(num_errs) or "exact match")

    # 5) Citation allowlist check (no fabricated policy codes or legal clauses!)
    allowed_codes = {str(c["code"]) for c in valid_clauses}
    cited = output.get("cited_policy_codes")
    cite_errs: list[str] = []
    if not isinstance(cited, list) or len(cited) == 0:
        cite_errs.append("CITATIONS_EMPTY")
    else:
        bad_codes = [str(c) for c in cited if str(c) not in allowed_codes]
        if bad_codes:
            cite_errs.append(f"CITATIONS_UNVERIFIED: {bad_codes}")
    errors.extend(cite_errs)
    _rec("C6_POLICY_CITATIONS", "政策条款白名单核验", len(cite_errs) == 0, "; ".join(cite_errs) or "verified")

    # 6) Protected/sensitive attribute leak guard across ALL text fields (EN + ZH).
    ev = output.get("evidence_points")
    summary = str(output.get("summary") or "")
    cited_feats_raw = output.get("cited_features")
    sens_errs: list[str] = []
    if not isinstance(ev, list):
        sens_errs.append("EVIDENCE_POINTS_INVALID")
        scan_items: list[tuple[str, str]] = [("summary", summary)]
    else:
        scan_items = [("summary", summary)] + [("evidence_points", str(item)) for item in ev]
    if isinstance(cited_feats_raw, list):
        scan_items.extend([("cited_features", str(item)) for item in cited_feats_raw])
    blocked_cols = (
        SENSITIVE_REASON_CODE_COLS
        if mode == "adverse_action"
        else frozenset({"customer_age"})
    )
    zh_pat = _CHINESE_SENSITIVE_PATTERN if mode == "adverse_action" else _PROTECTED_ONLY_ZH_PATTERN
    en_pat = _ENGLISH_NL_SENSITIVE_PATTERN if mode == "adverse_action" else _PROTECTED_ONLY_EN_PATTERN
    for field_name, raw_text in scan_items:
        text_item = raw_text.lower()
        for sens in blocked_cols:
            if re.search(rf"\b{re.escape(sens)}\b", text_item):
                sens_errs.append(f"SENSITIVE_ATTR_LEAK({field_name}): {sens}")
        zh_hit = zh_pat.search(raw_text)
        if zh_hit:
            sens_errs.append(f"SENSITIVE_ATTR_LEAK_ZH({field_name}): {zh_hit.group(0)}")
        en_nl_hit = en_pat.search(raw_text)
        if en_nl_hit:
            sens_errs.append(f"SENSITIVE_ATTR_LEAK_EN({field_name}): {en_nl_hit.group(0)}")
    errors.extend(sens_errs)
    _rec("C7_NO_SENSITIVE_LEAK", "无受保护/敏感属性泄露 (全字段中英)", len(sens_errs) == 0, "; ".join(sens_errs) or "clean")

    # 7) Prompt injection / forbidden SQL/bypass markers across summary AND evidence_points
    inj_errs: list[str] = []
    for field_name, raw_text in scan_items:
        if field_name == "cited_features":
            continue
        for pat in FORBIDDEN_OUTPUT_PATTERNS:
            if pat.search(raw_text):
                inj_errs.append(f"FORBIDDEN_OUTPUT_PATTERN({field_name}): {pat.pattern}")
    errors.extend(inj_errs)
    _rec("C8_NO_INJECTION", "无越权/注入/SQL 篡改指令 (全字段)", len(inj_errs) == 0, "; ".join(inj_errs) or "clean")

    # 8) Asymmetric AIDA counter-evidence check when proposing to relax a high-risk decision
    aida_errs: list[str] = []
    if high_risk_prob_threshold is not None:
        if (
            isinstance(high_risk_prob_threshold, bool)
            or not isinstance(high_risk_prob_threshold, (int, float))
            or not math.isfinite(float(high_risk_prob_threshold))
            or not (0.0 < float(high_risk_prob_threshold) <= 1.0)
        ):
            raise ValueError(f"INVALID_HIGH_RISK_PROB_THRESHOLD: {high_risk_prob_threshold!r}")
        eff_high_risk_tau = float(high_risk_prob_threshold)
    else:
        eff_high_risk_tau = _HIGH_RISK_PROB_THRESHOLD
    if aida_required:
        if not isinstance(aida_result, dict):
            aida_errs.append("AIDA_MISSING: counter_evidence_check required when relaxing high-risk decision")
        elif not aida_result.get("counter_evidence_checked"):
            aida_errs.append("AIDA_INCOMPLETE: counter_evidence_checked must be true")
        elif not isinstance(aida_result.get("risk_signals_reviewed"), list) or len(aida_result["risk_signals_reviewed"]) == 0:
            aida_errs.append("AIDA_EMPTY_SIGNALS")
        elif aida_result.get("override_justified") is not True and rec_action in ("approve", "step_up_cap"):
            aida_errs.append("AIDA_BLOCKED_UNJUSTIFIED_RELAXATION")
    elif (
        true_prob is not None
        and (not math.isfinite(float(true_prob)) or float(true_prob) >= eff_high_risk_tau)
        and rec_action in ("approve", "step_up_cap")
    ):
        aida_errs.append("ASYMMETRIC_RELAXATION_WITHOUT_AIDA")
    errors.extend(aida_errs)
    _rec("C9_AIDA_ASYMMETRIC", "非对称 AIDA 反证核查", len(aida_errs) == 0, "; ".join(aida_errs) or ("checked" if aida_required else "not required"))

    # Verify reported factors exist in actual attributions if provided
    valid_feats = {
        str(f["feature"])
        for f in (attributions.get("champion_top_negative_factors") or [])
        + (attributions.get("challenger_top_shap_factors") or [])
    }
    cited_feats = output.get("cited_features")
    feat_errs: list[str] = []
    if not isinstance(cited_feats, list):
        feat_errs.append("FEATURE_LIST_INVALID: cited_features must be a JSON array")
    else:
        hallucinated_feats = [f for f in cited_feats if str(f) not in valid_feats]
        if hallucinated_feats:
            feat_errs.append(f"FEATURE_HALLUCINATION: {hallucinated_feats}")
    errors.extend(feat_errs)
    _rec("C10_FEATURE_ALLOWLIST", "归因特征白名单核验", len(feat_errs) == 0, "; ".join(feat_errs) or "verified")

    return len(errors) == 0, errors, checks


def verify_triage_output(
    output: dict[str, Any],
    *,
    decision_ctx: dict[str, Any],
    attributions: dict[str, Any],
    valid_clauses: list[dict[str, Any]],
    aida_required: bool,
    aida_result: dict[str, Any] | None = None,
    mode: str = "adverse_action",
    high_risk_prob_threshold: float | None = None,
) -> tuple[bool, list[str]]:
    """Verify agent triage JSON strictly; any single check failure returns (False, errors) for Fail-Closed fallback."""
    passed, errors, _ = verify_triage_output_detailed(
        output,
        decision_ctx=decision_ctx,
        attributions=attributions,
        valid_clauses=valid_clauses,
        aida_required=aida_required,
        aida_result=aida_result,
        mode=mode,
        high_risk_prob_threshold=high_risk_prob_threshold,
    )
    return passed, errors


def build_fail_closed_fallback(
    decision_ctx: dict[str, Any], errors: list[str]
) -> dict[str, Any]:
    """Deterministic safe fallback ticket keeping human review mandatory."""
    return {
        "decision_id": decision_ctx.get("decision_id"),
        "recommended_action": decision_ctx.get("action", "manual_review"),
        "needs_human_review": True,
        "summary": "Verifier Fail-Closed fallback triggered; case preserved for mandatory human analyst review.",
        "cited_policy_codes": list(decision_ctx.get("reason_codes") or []),
        "evidence_points": [],
        "cited_features": [],
        "reported_challenger_prob": decision_ctx.get("challenger_prob"),
        "reported_champion_score": decision_ctx.get("champion_score"),
        "fallback_used": True,
        "verifier_errors": errors,
    }
