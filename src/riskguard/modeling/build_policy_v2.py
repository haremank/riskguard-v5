"""Build policy-m6-v2 strictly on M0-M6 (NEVER touches or overwrites sealed m7_blind_test_result.json).

Fixes:
- F-02: Sets cp_gray_zone_triggers_step_up=False so tau_step is authoritative (no {0,1} masking).
- F-08: Accounts for enabled soft/escalation rules inside K=2% manual_review budget and flags min_precision_reject miss.
- F-09: Independently calibrates champion_only fallback (tau_*, q0, q1) on M5/M6.
- Adds feature-level PSI Top-N drift diagnosis (M6 vs M0-M3) for actionable monitoring.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from riskguard.config import REPO_ROOT, load_yaml
from riskguard.data.shared_features import extract_features_and_label, split_baf_months
from riskguard.gateway.decision_core import PolicyParams, _match_condition
from riskguard.gateway.rule_guards import compute_rule_version_sha, validate_rule_config
from riskguard.modeling.challenger import MonotoneLightGBMChallenger
from riskguard.modeling.eval_frontier import (
    apply_policy_batch,
    compute_funnel_and_friction,
    compute_psi,
    lock_three_thresholds_on_m6,
)
from riskguard.modeling.mondrian_cp import fit_mondrian_quantiles
from riskguard.modeling.scorecard import PDOScorecard


def _build_rule_masks(X: pd.DataFrame, rule_config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    n = len(X)
    hard_rej = np.zeros(n, dtype=bool)
    soft_rev = np.zeros(n, dtype=bool)
    for rule in validate_rule_config(rule_config):
        if not rule.get("enabled", False) or rule.get("status") != "approved":
            continue
        conds = rule.get("conditions") or {}
        if not conds or any(v is None for v in conds.values()):
            continue
        mask = np.ones(n, dtype=bool)
        for key, exp in conds.items():
            if key.endswith(("_gt", "_ge", "_lt", "_le")):
                col = key[:-3]
                vals = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=np.float64)
                if key.endswith("_gt"):
                    mask &= (~np.isnan(vals)) & (vals > float(exp))
                elif key.endswith("_ge"):
                    mask &= (~np.isnan(vals)) & (vals >= float(exp))
                elif key.endswith("_lt"):
                    mask &= (~np.isnan(vals)) & (vals < float(exp))
                else:
                    mask &= (~np.isnan(vals)) & (vals <= float(exp))
            else:
                # Fallback exact match
                mask &= np.array([_match_condition({key: v}, key, exp) for v in X[key].tolist()], dtype=bool)
        act = str(rule.get("action", "approve"))
        if act == "reject":
            hard_rej |= mask
        elif act == "manual_review":
            soft_rev |= mask
    return hard_rej, soft_rev


def compute_feature_psi_top_n(
    X_ref: pd.DataFrame, X_cur: pd.DataFrame, *, top_n: int = 10
) -> list[dict[str, Any]]:
    """Compute numeric feature-level PSI rankings for root-cause drift diagnosis."""
    rows: list[dict[str, Any]] = []
    for col in X_ref.columns:
        if X_ref[col].dtype == object or str(X_ref[col].dtype) == "category":
            continue
        ref_arr = pd.to_numeric(X_ref[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        cur_arr = pd.to_numeric(X_cur[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if ref_arr.size < 100 or cur_arr.size < 100:
            continue
        psi = compute_psi(ref_arr, cur_arr, n_bins=10)
        miss_ref = float(pd.to_numeric(X_ref[col], errors="coerce").isna().mean())
        miss_cur = float(pd.to_numeric(X_cur[col], errors="coerce").isna().mean())
        rows.append({
            "feature": col,
            "psi": round(psi, 6),
            "missing_rate_ref": round(miss_ref, 4),
            "missing_rate_cur": round(miss_cur, 4),
            "missing_delta_pp": round((miss_cur - miss_ref) * 100.0, 2),
        })
    rows.sort(key=lambda r: -r["psi"])
    return rows[:top_n]


def build_policy_v2() -> dict[str, Any]:
    policy_cfg = load_yaml("configs/split_policy.yaml")
    rule_cfg = load_yaml("configs/hard_rules_v1.yaml")
    eda_rep = json.loads((REPO_ROOT / "reports" / "day1_eda_audit.json").read_text(encoding="utf-8"))
    min_product_limit = float(eda_rep["proposed_credit_limit"]["min_tier"])
    rule_sha = compute_rule_version_sha(rule_cfg)

    pq = REPO_ROOT / policy_cfg["dataset"]["path"]
    # Physical firewall: STRICTLY months 0..6 only! M7 stays sealed.
    df_s2 = pl.read_parquet(pq).filter(pl.col("month").is_in([0, 1, 2, 3, 4, 5, 6]))
    splits = split_baf_months(
        df_s2,
        train_months=tuple(policy_cfg["splits"]["train_months"]),
        val_month=int(policy_cfg["splits"]["val_platt_month"]),
        cal_month=int(policy_cfg["splits"]["conformal_attr_month"]),
        sandbox_month=int(policy_cfg["splits"]["rule_select_lock_month"]),
    )

    art_dir = REPO_ROOT / "reports" / "artifacts"
    champ = PDOScorecard.load(art_dir / "champion_no_age.json")
    chall = MonotoneLightGBMChallenger.load(art_dir / "challenger_no_age")
    mq_info = json.loads((art_dir / "mondrian_m5_no_age.json").read_text(encoding="utf-8"))
    q0, q1 = float(mq_info["q0"]), float(mq_info["q1"])

    X_tr, _ = extract_features_and_label(splits["train_m0_m3"], include_protected=False)
    X_m5, y_m5 = extract_features_and_label(splits["cal_m5"], include_protected=False)
    X_m6, y_m6 = extract_features_and_label(splits["sandbox_m6"], include_protected=False)
    limits_m6 = splits["sandbox_m6"].select("proposed_credit_limit").to_numpy().ravel().astype(np.float64)

    p_champ_m5 = champ.predict_proba_batch(X_m5)
    p_champ_m6 = champ.predict_proba_batch(X_m6)
    p_chall_m6 = chall.predict_proba_batch(X_m6)

    # Independent Champion Mondrian quantiles on M5 (F-09)
    mq_champ = fit_mondrian_quantiles(
        y_m5,
        p_champ_m5,
        alpha_0=float(policy_cfg["mondrian_conformal"]["alpha_0"]),
        alpha_1=float(policy_cfg["mondrian_conformal"]["alpha_1"]),
        min_positives=int(policy_cfg["splits"]["min_m5_positives"]),
    )

    hard_rej_m6, soft_rev_m6 = _build_rule_masks(X_m6, rule_cfg)

    # Challenger v2 thresholds (F-02 + F-08)
    thr_chall = lock_three_thresholds_on_m6(
        y_m6,
        p_chall_m6,
        q0,
        q1,
        policy_cfg,
        rule_review_mask=soft_rev_m6,
        rule_reject_mask=hard_rej_m6,
        include_gray_zone_in_step_up=False,
    )
    # Champion independent fallback thresholds (F-09)
    thr_champ = lock_three_thresholds_on_m6(
        y_m6,
        p_champ_m6,
        mq_champ.q0,
        mq_champ.q1,
        policy_cfg,
        rule_review_mask=soft_rev_m6,
        rule_reject_mask=hard_rej_m6,
        include_gray_zone_in_step_up=False,
    )

    policy_v2 = PolicyParams(
        tau_rej=thr_chall["tau_rej"],
        tau_rev=thr_chall["tau_rev"],
        tau_step=thr_chall["tau_step"],
        q0=q0,
        q1=q1,
        min_product_limit=min_product_limit,
        step_up_limit_multiplier=float(policy_cfg["thresholds"]["step_up_limit_multiplier"]),
        model_version="riskguard-v5-no_age",
        policy_version="policy-m6-v2",
        prompt_version="prompt-triage-v2",
        cp_gray_zone_triggers_step_up=False,
        champion_tau_rej=thr_champ["tau_rej"],
        champion_tau_rev=thr_champ["tau_rev"],
        champion_tau_step=thr_champ["tau_step"],
        champion_q0=mq_champ.q0,
        champion_q1=mq_champ.q1,
    )

    actions_m6_v2, _, _ = apply_policy_batch(X_m6, p_champ_m6, p_chall_m6, rule_cfg, policy_v2)
    grid_cfg = policy_cfg["friction_sensitivity_grid"]
    funnel_m6_v2 = compute_funnel_and_friction(
        actions_m6_v2,
        y_m6,
        limits_m6,
        min_product_limit=min_product_limit,
        step_up_multiplier=policy_v2.step_up_limit_multiplier,
        good_dropoffs=tuple(float(v) for v in grid_cfg["good_dropoff_rates"]),
        fraud_deterrences=tuple(float(v) for v in grid_cfg["fraud_kyc_deterrence_rates"]),
    )

    # Compare vs legacy v1 funnel on M6
    old_fp = json.loads((REPO_ROOT / "reports" / "frozen_policy_m6.json").read_text(encoding="utf-8"))
    policy_v1 = PolicyParams(
        tau_rej=float(old_fp["tau_rej"]),
        tau_rev=float(old_fp["tau_rev"]),
        tau_step=float(old_fp["tau_step"]),
        q0=float(old_fp["q0"]),
        q1=float(old_fp["q1"]),
        min_product_limit=float(old_fp["min_product_limit"]),
        step_up_limit_multiplier=float(old_fp["step_up_limit_multiplier"]),
        cp_gray_zone_triggers_step_up=True,
    )
    actions_m6_v1, _, _ = apply_policy_batch(X_m6, p_champ_m6, p_chall_m6, rule_cfg, policy_v1)

    feature_psi_top10 = compute_feature_psi_top_n(X_tr, X_m6, top_n=10)

    frozen_v2 = {
        "locked_at": datetime.now(UTC).isoformat(),
        "locked_on_month": 6,
        "m7_touched": False,
        "supersedes": "policy-m6-v1",
        "tau_rej": policy_v2.tau_rej,
        "tau_rev": policy_v2.tau_rev,
        "tau_step": policy_v2.tau_step,
        "q0": policy_v2.q0,
        "q1": policy_v2.q1,
        "cp_gray_zone_triggers_step_up": False,
        "champion_tau_rej": policy_v2.champion_tau_rej,
        "champion_tau_rev": policy_v2.champion_tau_rev,
        "champion_tau_step": policy_v2.champion_tau_step,
        "champion_q0": policy_v2.champion_q0,
        "champion_q1": policy_v2.champion_q1,
        "min_product_limit": policy_v2.min_product_limit,
        "step_up_limit_multiplier": policy_v2.step_up_limit_multiplier,
        "model_version": policy_v2.model_version,
        "policy_version": policy_v2.policy_version,
        "prompt_version": policy_v2.prompt_version,
        "rule_version": rule_cfg["version"],
        "rule_version_sha": rule_sha,
        "policy_constraint_violated": thr_chall["policy_constraint_violated"],
        "rej_precision_target_met": thr_chall["rej_precision_target_met"],
        "champion_path": "reports/artifacts/champion_no_age.json",
        "challenger_dir": "reports/artifacts/challenger_no_age",
    }
    (REPO_ROOT / "reports" / "frozen_policy_m6_v2.json").write_text(
        json.dumps(frozen_v2, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    audit_v2 = {
        "generated_at": datetime.now(UTC).isoformat(),
        "m7_touched": False,
        "m7_v1_report_preserved": True,
        "frozen_policy_v2": frozen_v2,
        "thresholds_challenger_m6_v2": thr_chall,
        "thresholds_champion_fallback_m6_v2": thr_champ,
        "comparison_v1_vs_v2_on_m6": {
            "v1_action_shares": {
                t: round(float(np.mean(actions_m6_v1 == t)), 6)
                for t in ("approve", "step_up_cap", "manual_review", "reject")
            },
            "v2_action_shares": {
                t: round(float(np.mean(actions_m6_v2 == t)), 6)
                for t in ("approve", "step_up_cap", "manual_review", "reject")
            },
        },
        "funnel_and_friction_m6_v2": funnel_m6_v2,
        "feature_psi_m6_vs_m0_m3_top10": feature_psi_top10,
    }
    (REPO_ROOT / "reports" / "policy_v2_m6_audit.json").write_text(
        json.dumps(audit_v2, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return audit_v2


if __name__ == "__main__":
    rep = build_policy_v2()
    c = rep["comparison_v1_vs_v2_on_m6"]
    t = rep["thresholds_challenger_m6_v2"]
    print(
        f"POLICY_V2_OK m7_touched=False "
        f"total_rev_share={t['actual_m6_total_review_share']} (<=K=0.02) "
        f"v1_step={c['v1_action_shares']['step_up_cap']} -> v2_step={c['v2_action_shares']['step_up_cap']} "
        f"v1_rev={c['v1_action_shares']['manual_review']} -> v2_rev={c['v2_action_shares']['manual_review']} "
        f"rej_target_met={t['rej_precision_target_met']} "
        f"top_psi={rep['feature_psi_m6_vs_m0_m3_top10'][0]}"
    )
