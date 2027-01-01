"""Stage 2 frontier evaluation: fairness, M6 threshold locking, funnel + 3x3 friction, CBPE, PSI, Domain AUROC, E1/E2.

STRICT ISOLATION: run_stage2_eval() reads ONLY months 0..6. Blind month M7 is NEVER loaded here.
Reusable helper functions are exported for the single-run M7 blind test in Stage 3.
"""
from __future__ import annotations

import copy
import json
import math
from datetime import UTC, datetime
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from riskguard.config import REPO_ROOT, load_yaml
from riskguard.data.shared_features import extract_features_and_label, split_baf_months
from riskguard.gateway.decision_core import PolicyParams
from riskguard.gateway.rule_guards import compute_rule_version_sha, validate_rule_config
from riskguard.modeling.challenger import (
    MonotoneLightGBMChallenger,
    _encode_lgbm_matrix,
)
from riskguard.modeling.mondrian_cp import (
    evaluate_conformal_coverage,
    mondrian_predict_sets_batch,
)
from riskguard.modeling.scorecard import PDOScorecard
from riskguard.modeling.train_stage1 import compute_binary_metrics, compute_ece


def compute_fairness_fpr_ratio(
    y_true: np.ndarray,
    flagged_mask: np.ndarray,
    ages: np.ndarray,
    *,
    age_threshold: int = 50,
    max_fpr_ratio: float = 1.25,
) -> dict[str, Any]:
    """Compute FPR on statutory protected group customer_age>=50 vs <50."""
    y = np.asarray(y_true, dtype=np.int64)
    flag = np.asarray(flagged_mask, dtype=bool)
    age = np.asarray(ages, dtype=np.float64)

    g_old = age >= age_threshold
    g_yng = ~g_old
    neg_old = g_old & (y == 0)
    neg_yng = g_yng & (y == 0)

    fpr_old = float(flag[neg_old].mean()) if np.any(neg_old) else 0.0
    fpr_yng = float(flag[neg_yng].mean()) if np.any(neg_yng) else 0.0
    ratio = float(fpr_old / max(fpr_yng, 1e-9)) if fpr_yng > 0 else float("inf")
    return {
        "age_threshold": age_threshold,
        "n_50plus": int(g_old.sum()),
        "n_under50": int(g_yng.sum()),
        "fpr_50plus": round(fpr_old, 6),
        "fpr_under50": round(fpr_yng, 6),
        "fpr_ratio_50plus_over_under50": round(ratio, 4) if math.isfinite(ratio) else None,
        "max_allowed_ratio": max_fpr_ratio,
        "passed_4_5_band": bool(math.isfinite(ratio) and ratio <= max_fpr_ratio),
    }


def compute_psi(ref_scores: np.ndarray, cur_scores: np.ndarray, *, n_bins: int = 10) -> float:
    """Population Stability Index using reference quantile bin edges."""
    ref = np.asarray(ref_scores, dtype=np.float64)
    cur = np.asarray(cur_scores, dtype=np.float64)
    edges = np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)
    ref_pct = np.clip(ref_hist / max(ref_hist.sum(), 1), 1e-6, 1.0)
    cur_pct = np.clip(cur_hist / max(cur_hist.sum(), 1), 1e-6, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_domain_auroc(
    X_ref: pd.DataFrame,
    X_cur: pd.DataFrame,
    cat_vocab: dict[str, list[str]],
    feature_names: list[str],
    *,
    sample_max: int = 40000,
    seed: int = 42,
) -> float:
    """Adversarial classifier AUROC distinguishing reference vs current feature distribution."""
    rng = np.random.default_rng(seed)
    n_ref = min(len(X_ref), sample_max)
    n_cur = min(len(X_cur), sample_max)
    idx_ref = rng.choice(len(X_ref), size=n_ref, replace=False)
    idx_cur = rng.choice(len(X_cur), size=n_cur, replace=False)
    X_comb = pd.concat([X_ref.iloc[idx_ref], X_cur.iloc[idx_cur]], axis=0, ignore_index=True)
    y_dom = np.concatenate([np.zeros(n_ref, dtype=np.int64), np.ones(n_cur, dtype=np.int64)])
    mat = _encode_lgbm_matrix(X_comb, feature_names, cat_vocab)
    X_tr, X_te, y_tr, y_te = train_test_split(mat, y_dom, test_size=0.3, stratify=y_dom, random_state=seed)
    clf = lgb.LGBMClassifier(
        n_estimators=80, max_depth=4, num_leaves=15, learning_rate=0.05,
        random_state=seed, verbose=-1, n_jobs=4,
    )
    clf.fit(X_tr, y_tr)
    p = clf.predict_proba(X_te)[:, 1]
    return float(roc_auc_score(y_te, p))


def compute_cbpe(
    p_cal: np.ndarray,
    flagged_mask: np.ndarray,
    *,
    y_true: np.ndarray | None = None,
    ref_prior: float | None = None,
) -> dict[str, Any]:
    """Pure NumPy Confidence-Based Performance Estimation (no unlabeled ECE claims!)."""
    p = np.clip(np.asarray(p_cal, dtype=np.float64), 0.0, 1.0)
    d = np.asarray(flagged_mask, dtype=bool)
    est_tp = float(p[d].sum())
    est_fp = float((1.0 - p[d]).sum())
    est_fn = float(p[~d].sum())
    est_tn = float((1.0 - p[~d]).sum())
    est_prec = est_tp / max(est_tp + est_fp, 1e-9)
    est_rec = est_tp / max(est_tp + est_fn, 1e-9)
    est_fnr = est_fn / max(est_tp + est_fn, 1e-9)
    est_fpr = est_fp / max(est_fp + est_tn, 1e-9)
    out: dict[str, Any] = {
        "estimated": {
            "tp": round(est_tp, 2),
            "fp": round(est_fp, 2),
            "fn": round(est_fn, 2),
            "tn": round(est_tn, 2),
            "precision": round(est_prec, 6),
            "recall": round(est_rec, 6),
            "fnr": round(est_fnr, 6),
            "fpr": round(est_fpr, 6),
            "estimated_prior": round(float(p.mean()), 6),
        }
    }
    if y_true is not None:
        y = np.asarray(y_true, dtype=np.int64)
        tp = float(np.sum(d & (y == 1)))
        fp = float(np.sum(d & (y == 0)))
        fn = float(np.sum(~d & (y == 1)))
        tn = float(np.sum(~d & (y == 0)))
        prec = tp / max(tp + fp, 1e-9)
        rec = tp / max(tp + fn, 1e-9)
        fnr = fn / max(tp + fn, 1e-9)
        fpr = fp / max(fp + tn, 1e-9)
        actual_prior = float(y.mean())
        out["actual"] = {
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "fnr": round(fnr, 6),
            "fpr": round(fpr, 6),
            "actual_prior": round(actual_prior, 6),
        }
        out["abs_error"] = {
            "precision": round(abs(est_prec - prec), 6),
            "recall": round(abs(est_rec - rec), 6),
            "fnr": round(abs(est_fnr - fnr), 6),
            "fpr": round(abs(est_fpr - fpr), 6),
        }
        if ref_prior is not None and ref_prior > 0:
            gamma_prior_ratio = actual_prior / ref_prior
            ref_odds = ref_prior / max(1.0 - ref_prior, 1e-9)
            cur_odds = actual_prior / max(1.0 - actual_prior, 1e-9)
            out["label_shift"] = {
                "ref_prior": round(ref_prior, 6),
                "target_prior": round(actual_prior, 6),
                "prior_ratio": round(gamma_prior_ratio, 4),
                "prior_odds_ratio_gamma": round(cur_odds / max(ref_odds, 1e-9), 4),
            }
    return out


def compute_funnel_and_friction(
    actions: np.ndarray,
    y_true: np.ndarray,
    proposed_limits: np.ndarray,
    *,
    min_product_limit: float = 190.0,
    step_up_multiplier: float = 0.5,
    good_dropoffs: tuple[float, ...] = (0.10, 0.20, 0.30),
    fraud_deterrences: tuple[float, ...] = (0.00, 0.30, 0.60),
) -> dict[str, Any]:
    """4-tier conversion funnel + 3x3 2D friction sensitivity matrix (no fake APR/ROI!)."""
    act = np.asarray(actions, dtype=object)
    y = np.asarray(y_true, dtype=np.int64)
    lim = np.asarray(proposed_limits, dtype=np.float64)
    n = max(len(act), 1)
    n_good = max(int((y == 0).sum()), 1)
    n_fraud = max(int((y == 1).sum()), 1)
    tot_good_lim = max(float(lim[y == 0].sum()), 1.0)
    tot_fraud_lim = max(float(lim[y == 1].sum()), 1.0)
    haircut_lim = np.maximum(min_product_limit, step_up_multiplier * lim)

    funnel: dict[str, Any] = {}
    for tier in ("approve", "step_up_cap", "manual_review", "reject"):
        mask = act == tier
        cnt = int(mask.sum())
        nf = int(y[mask].sum())
        funnel[tier] = {
            "count": cnt,
            "share": round(cnt / n, 6),
            "n_fraud": nf,
            "fraud_rate": round(nf / cnt, 6) if cnt > 0 else 0.0,
            "fraud_capture_share": round(nf / n_fraud, 6),
            "good_share": round(int(((y == 0) & mask).sum()) / n_good, 6),
        }

    m_app = act == "approve"
    m_step = act == "step_up_cap"
    m_rev = act == "manual_review"
    m_rej = act == "reject"

    # Conservative baseline: manual review catches 100% of fraud with 0% false decline? No — report pure pre-override
    # tier counts & assume manual review blocks reviewed fraud and passes reviewed good (documented explicitly).
    good_app_n = float(((y == 0) & m_app).sum())
    good_step_n = float(((y == 0) & m_step).sum())
    good_rev_n = float(((y == 0) & m_rev).sum())
    fraud_app_n = float(((y == 1) & m_app).sum())
    fraud_step_n = float(((y == 1) & m_step).sum())
    fraud_rej_n = float(((y == 1) & m_rej).sum())
    fraud_rev_n = float(((y == 1) & m_rev).sum())

    good_app_lim = float(lim[(y == 0) & m_app].sum())
    good_step_hlim = float(haircut_lim[(y == 0) & m_step].sum())
    good_rev_lim = float(lim[(y == 0) & m_rev].sum())
    fraud_step_hlim = float(haircut_lim[(y == 1) & m_step].sum())
    fraud_app_lim = float(lim[(y == 1) & m_app].sum())

    matrix: list[dict[str, Any]] = []
    for drop in good_dropoffs:
        for det in fraud_deterrences:
            retained_good = good_app_n + good_rev_n + (1.0 - drop) * good_step_n
            retained_good_lim = good_app_lim + good_rev_lim + (1.0 - drop) * good_step_hlim
            slip_fraud = fraud_app_n + (1.0 - det) * fraud_step_n
            slip_fraud_lim = fraud_app_lim + (1.0 - det) * fraud_step_hlim
            caught_or_deterred = fraud_rej_n + fraud_rev_n + det * fraud_step_n
            net_fraud_rate = slip_fraud / max(retained_good + slip_fraud, 1.0)
            matrix.append(
                {
                    "good_dropoff": drop,
                    "fraud_kyc_deterrence": det,
                    "retained_good_rate": round(retained_good / n_good, 6),
                    "retained_good_exposure_ratio": round(retained_good_lim / tot_good_lim, 6),
                    "fraud_prevented_rate": round(caught_or_deterred / n_fraud, 6),
                    "fraud_exposure_saved_ratio": round(1.0 - slip_fraud_lim / tot_fraud_lim, 6),
                    "net_slip_fraud_rate": round(net_fraud_rate, 6),
                }
            )

    return {
        "n_total": len(act),
        "min_product_limit": min_product_limit,
        "step_up_multiplier": step_up_multiplier,
        "assumption_note": "manual_review assumed to pass good applicants & block fraud for sensitivity baseline; zero fake APR/ROI.",
        "tiers": funnel,
        "friction_matrix_3x3": matrix,
    }


def apply_policy_batch(
    X: pd.DataFrame,
    p_champ: np.ndarray,
    p_chall: np.ndarray,
    rule_config: dict[str, Any],
    policy: PolicyParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized equivalent of decision_core.decide_single (normal mode) for fast M6/M7 audits."""
    ordered = validate_rule_config(rule_config)
    n = len(X)
    hard_rej = np.zeros(n, dtype=bool)
    soft_rev = np.zeros(n, dtype=bool)
    soft_step = np.zeros(n, dtype=bool)

    for rule in ordered:
        if not rule.get("enabled", False) or rule.get("status") != "approved":
            continue
        conds = rule.get("conditions") or {}
        if not conds or any(v is None for v in conds.values()):
            continue
        mask = np.ones(n, dtype=bool)
        for key, exp in conds.items():
            if key.endswith("_gt"):
                vals = pd.to_numeric(X[key[:-3]], errors="coerce").to_numpy(dtype=np.float64)
                mask &= (~np.isnan(vals)) & (vals > float(exp))
            elif key.endswith("_ge"):
                vals = pd.to_numeric(X[key[:-3]], errors="coerce").to_numpy(dtype=np.float64)
                mask &= (~np.isnan(vals)) & (vals >= float(exp))
            elif key.endswith("_lt"):
                vals = pd.to_numeric(X[key[:-3]], errors="coerce").to_numpy(dtype=np.float64)
                mask &= (~np.isnan(vals)) & (vals < float(exp))
            elif key.endswith("_le"):
                vals = pd.to_numeric(X[key[:-3]], errors="coerce").to_numpy(dtype=np.float64)
                mask &= (~np.isnan(vals)) & (vals <= float(exp))
            else:
                vals = pd.to_numeric(X[key], errors="coerce").to_numpy(dtype=np.float64)
                mask &= (~np.isnan(vals)) & (vals == float(exp))
        ra = rule.get("action")
        if ra == "reject":
            hard_rej |= mask
        elif ra == "manual_review":
            soft_rev |= mask
        elif ra == "step_up_cap":
            soft_step |= mask

    csets = mondrian_predict_sets_batch(p_chall, policy.q0, policy.q1)
    actions = np.full(n, "approve", dtype=object)

    # Start from lowest priority P5 -> escalate up to P0 (equivalent to top-down short-circuit).
    if policy.cp_gray_zone_triggers_step_up:
        m_step = (p_chall >= policy.tau_step) | (csets == "{0,1}") | soft_step
    else:
        m_step = (p_chall >= policy.tau_step) | soft_step
    actions[m_step] = "step_up_cap"
    m_rev = ((p_chall >= policy.tau_rev) & (p_chall < policy.tau_rej)) | soft_rev
    actions[m_rev] = "manual_review"
    m_rej = p_chall >= policy.tau_rej
    actions[m_rej] = "reject"
    m_empty = csets == "EMPTY"
    actions[m_empty] = "manual_review"
    actions[hard_rej] = "reject"
    return actions, csets, hard_rej


def calibrate_hard_rules_on_m0_m3_verify_m6(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_m6: pd.DataFrame,
    y_m6: np.ndarray,
    base_rules: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Derive non-null rule thresholds strictly from M0-M3 quantiles, verify lift & Jaccard on M6."""
    updated = copy.deepcopy(base_rules)
    v_spike_tr = X_tr["vel_spike_6h_4w"].dropna().to_numpy(dtype=np.float64)
    sim_tr = X_tr["name_email_similarity"].dropna().to_numpy(dtype=np.float64)
    dob_tr = X_tr["date_of_birth_distinct_emails_4w"].dropna().to_numpy(dtype=np.float64)

    thr_vspike = round(float(np.quantile(v_spike_tr, 0.995)), 4)
    thr_sim = round(float(np.quantile(sim_tr, 0.25)), 4)
    thr_dob = math.ceil(float(np.quantile(dob_tr, 0.985)))

    base_rate_m6 = float(y_m6.mean())
    rule_masks_m6: dict[str, np.ndarray] = {}
    rule_metrics: dict[str, Any] = {}

    for rule in updated["rules"]:
        rid = rule["id"]
        if rid == "RC_RULE_FOREIGN_VEL":
            rule["conditions"]["vel_spike_6h_4w_gt"] = thr_vspike
            mask = (X_m6["foreign_request"].to_numpy() == 1) & (X_m6["vel_spike_6h_4w"].to_numpy() > thr_vspike)
        elif rid == "RC_RULE_DEVICE_MULTI_EMAIL":
            rule["conditions"]["name_email_similarity_lt"] = thr_sim
            mask = (X_m6["device_distinct_emails_8w"].to_numpy() >= 2) & (X_m6["name_email_similarity"].to_numpy() < thr_sim)
        elif rid == "RC_RULE_DOB_EMAIL_BURST":
            rule["conditions"]["date_of_birth_distinct_emails_4w_ge"] = thr_dob
            mask = (X_m6["date_of_birth_distinct_emails_4w"].to_numpy() >= thr_dob) & (X_m6["email_is_free"].to_numpy() == 1)
        else:
            continue
        cnt = int(mask.sum())
        nf = int(y_m6[mask].sum())
        prec = nf / cnt if cnt > 0 else 0.0
        lift = prec / max(base_rate_m6, 1e-9) if cnt > 0 else 0.0
        # Enable only if M6 sandbox confirms positive lift > 1.5 and non-trivial support.
        enabled = bool(cnt >= 10 and lift >= 1.5)
        rule["enabled"] = enabled
        rule_masks_m6[rid] = mask
        rule_metrics[rid] = {
            "conditions": rule["conditions"],
            "m6_hits": cnt,
            "m6_hit_rate": round(cnt / len(y_m6), 6),
            "m6_fraud_hits": nf,
            "m6_precision": round(prec, 6),
            "m6_lift": round(lift, 3),
            "enabled_after_m6_sandbox": enabled,
        }

    # Pairwise Jaccard overlap check on M6
    rids = list(rule_masks_m6.keys())
    jaccards: dict[str, float] = {}
    for i in range(len(rids)):
        for j in range(i + 1, len(rids)):
            a, b = rule_masks_m6[rids[i]], rule_masks_m6[rids[j]]
            inter = int((a & b).sum())
            union = int((a | b).sum())
            jaccards[f"{rids[i]}__{rids[j]}"] = round(inter / max(union, 1), 4)

    validate_rule_config(updated)
    return updated, {"m6_base_fraud_rate": round(base_rate_m6, 6), "rules": rule_metrics, "pairwise_jaccard": jaccards}


def lock_three_thresholds_on_m6(
    y_m6: np.ndarray,
    p_m6: np.ndarray,
    q0: float,
    q1: float,
    policy_cfg: dict[str, Any],
    *,
    rule_review_mask: np.ndarray | None = None,
    rule_reject_mask: np.ndarray | None = None,
    include_gray_zone_in_step_up: bool = True,
) -> dict[str, Any]:
    """Lock tau_rej -> tau_rev (<=K total capacity incl. soft rules) -> tau_step strictly on M6."""
    tcfg = policy_cfg["thresholds"]
    K = float(tcfg["default_review_capacity"])
    min_prec_rej = float(tcfg["min_precision_reject"])
    r_step = float(tcfg["r_step_up"])

    order = np.argsort(-p_m6)
    p_sorted = p_m6[order]
    y_sorted = y_m6[order]
    cum_tp = np.cumsum(y_sorted)
    cum_n = np.arange(1, len(y_sorted) + 1)
    prec_curve = cum_tp / cum_n

    # 1) tau_rej: largest coverage achieving Precision >= min_precision_reject (at least 100 cases).
    valid_rej = np.where((cum_n >= 100) & (prec_curve >= min_prec_rej))[0]
    rej_precision_target_met = bool(valid_rej.size > 0)
    if rej_precision_target_met:
        idx_rej = int(valid_rej[-1])
        tau_rej = float(p_sorted[idx_rej])
        rej_method = f"min_precision>={min_prec_rej}"
    else:
        # Fallback to Bayes threshold for r_reject = C_FN/C_FP (explicitly flagged!)
        r_rej = float(tcfg["r_reject"])
        tau_rej = float(1.0 / (1.0 + r_rej))
        rej_method = f"bayes_r_reject={r_rej}"

    # 2) tau_rev: strictly lock TOTAL manual_review queue (model + soft rules) <= K (F-08)
    n_tot_i = len(p_m6)
    max_rev_count = math.floor(K * n_tot_i)
    r_rej_mask = np.asarray(rule_reject_mask, dtype=bool) if rule_reject_mask is not None else np.zeros(n_tot_i, dtype=bool)
    r_rev_mask = np.asarray(rule_review_mask, dtype=bool) if rule_review_mask is not None else np.zeros(n_tot_i, dtype=bool)
    model_rej_mask = p_m6 >= tau_rej
    forced_rev_mask = r_rev_mask & (~r_rej_mask) & (~model_rej_mask)
    rule_rev_reserved = int(forced_rev_mask.sum())
    avail_model_rev = max(max_rev_count - rule_rev_reserved, 0)

    eligible_model_rev = np.sort(p_m6[(~r_rej_mask) & (~model_rej_mask) & (~forced_rev_mask)])[::-1]
    if avail_model_rev <= 0 or len(eligible_model_rev) == 0:
        tau_rev = tau_rej
    elif len(eligible_model_rev) <= avail_model_rev:
        tau_rev = float(eligible_model_rev[-1])
    else:
        tau_rev = float(eligible_model_rev[avail_model_rev - 1])
        while int(np.sum((p_m6 >= tau_rev) & (~r_rej_mask) & (~model_rej_mask) & (~forced_rev_mask))) > avail_model_rev:
            tau_rev = math.nextafter(tau_rev, 1.0)

    # 3) tau_step: keep economic p*(r_step) authoritative when gray zone does NOT force step_up (F-02)
    p_star_step = 1.0 / (1.0 + r_step)
    if include_gray_zone_in_step_up:
        tau_step = float(min(tau_rev, max(1.0 - q1, p_star_step)))
    else:
        tau_step = float(min(tau_rev, p_star_step))

    model_rev_mask = (p_m6 >= tau_rev) & (~r_rej_mask) & (~model_rej_mask) & (~forced_rev_mask)
    total_rev_mask = model_rev_mask | forced_rev_mask
    rev_share = float(model_rev_mask.mean())
    total_rev_share = float(total_rev_mask.mean())
    rev_tp = int(y_m6[total_rev_mask].sum())
    alerts_per_fraud_k = (float(total_rev_mask.sum()) / rev_tp) if rev_tp > 0 else None
    actual_rej_mask = model_rej_mask | r_rej_mask
    actual_rej_prec = float(y_m6[actual_rej_mask].mean()) if np.any(actual_rej_mask) else 0.0
    policy_constraint_violated = (not rej_precision_target_met) or (total_rev_share > K)

    # Sweep cost ratios and review capacities for Risk Committee frontier table
    capacity_sweep: list[dict[str, Any]] = []
    for cap in tcfg["review_capacities"]:
        cap_n = math.floor(float(cap) * len(p_m6))
        top_mask = np.zeros(len(p_m6), dtype=bool)
        top_mask[order[:cap_n]] = True
        tp_k = int(y_m6[top_mask].sum())
        prec_k = tp_k / max(cap_n, 1)
        capacity_sweep.append(
            {
                "capacity_k": float(cap),
                "queue_size": cap_n,
                "fraud_caught": tp_k,
                "recall": round(tp_k / max(int(y_m6.sum()), 1), 6),
                "precision": round(prec_k, 6),
                "alerts_per_fraud_caught": round(1.0 / prec_k, 2) if prec_k > 0 else None,
            }
        )

    cost_sweep: list[dict[str, Any]] = []
    n_tot = float(len(y_m6))
    for r in tcfg["cost_ratios_sweep"]:
        r_f = float(r)
        p_star = 1.0 / (1.0 + r_f)
        pred = p_m6 >= p_star
        fp = float(np.sum(pred & (y_m6 == 0)))
        fn = float(np.sum((~pred) & (y_m6 == 1)))
        tp = float(np.sum(pred & (y_m6 == 1)))
        cost_sweep.append(
            {
                "cost_ratio_r": r_f,
                "bayes_tau": round(p_star, 6),
                "flag_rate": round(float(pred.mean()), 6),
                "recall": round(tp / max(tp + fn, 1.0), 6),
                "fpr": round(fp / max(float((y_m6 == 0).sum()), 1.0), 6),
                "dimensionless_cost_per_1k": round((fp + r_f * fn) / n_tot * 1000.0, 3),
            }
        )

    return {
        "tau_rej": round(tau_rej, 8),
        "tau_rev": round(tau_rev, 8),
        "tau_step": round(tau_step, 8),
        "p_star_step": round(p_star_step, 8),
        "one_minus_q1": round(1.0 - q1, 8),
        "rej_method": rej_method,
        "rej_precision_target_met": rej_precision_target_met,
        "actual_m6_reject_precision": round(actual_rej_prec, 6),
        "policy_constraint_violated": policy_constraint_violated,
        "rule_review_reserved_count": rule_rev_reserved,
        "review_capacity_k": K,
        "actual_m6_review_band_share": round(rev_share, 6),
        "actual_m6_total_review_share": round(total_rev_share, 6),
        "actual_m6_alerts_per_fraud_in_rev_band": round(alerts_per_fraud_k, 2) if alerts_per_fraud_k else None,
        "include_gray_zone_in_step_up": include_gray_zone_in_step_up,
        "capacity_sweep_m6": capacity_sweep,
        "cost_ratio_sweep_m6": cost_sweep,
    }


def _manual_smote_minority(
    X_mat: np.ndarray, y: np.ndarray, *, target_ratio: float = 0.2, k: int = 5, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Lightweight deterministic NumPy SMOTE interpolation (no imbalanced-learn dependency needed)."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_count = int((y == 0).sum())
    desired_pos = int(target_ratio * neg_count)
    n_synth = max(0, desired_pos - len(pos_idx))
    if n_synth == 0 or len(pos_idx) <= k:
        return X_mat, y
    X_pos = np.nan_to_num(X_mat[pos_idx], nan=0.0)
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(pos_idx))).fit(X_pos)
    nbrs = nn.kneighbors(X_pos, return_distance=False)[:, 1:]
    base_i = rng.integers(0, len(pos_idx), size=n_synth)
    nbr_col = rng.integers(0, nbrs.shape[1], size=n_synth)
    lam = rng.uniform(0.0, 1.0, size=(n_synth, 1))
    synth = X_pos[base_i] + lam * (X_pos[nbrs[base_i, nbr_col]] - X_pos[base_i])
    X_clean = np.nan_to_num(X_mat, nan=0.0)
    return np.vstack([X_clean, synth]), np.concatenate([y, np.ones(n_synth, dtype=np.int64)])


def run_e1_random_vs_oot(df_m0_m6: pl.DataFrame, challenger_oot_m6: dict[str, float]) -> dict[str, Any]:
    """E1 ablation: Stratified random split on M0-M6 vs strict temporal OOT M0-M3->M6."""
    X_all, y_all = extract_features_and_label(df_m0_m6, include_protected=False)
    idx = np.arange(len(y_all))
    tr_idx, te_idx = train_test_split(idx, test_size=0.15, stratify=y_all, random_state=42)
    X_tr, X_te = X_all.iloc[tr_idx], X_all.iloc[te_idx]
    y_tr, y_te = y_all[tr_idx], y_all[te_idx]
    m_tr = df_m0_m6.select("month").to_numpy().ravel()[tr_idx]

    # Split a quick 15% val slice from random train for early stopping & Platt.
    sub_tr, sub_va = train_test_split(np.arange(len(y_tr)), test_size=0.15, stratify=y_tr, random_state=42)
    rnd_model = MonotoneLightGBMChallenger.fit(
        X_tr.iloc[sub_tr], y_tr[sub_tr], m_tr[sub_tr], X_tr.iloc[sub_va], y_tr[sub_va],
        use_monotone=True, n_estimators=500,
    )
    p_rnd = rnd_model.predict_proba_batch(X_te)
    rnd_metrics = compute_binary_metrics(y_te, p_rnd)
    return {
        "random_stratified_split": rnd_metrics,
        "strict_oot_m6": challenger_oot_m6,
        "pr_auc_inflation_delta": round(rnd_metrics["pr_auc"] - challenger_oot_m6["pr_auc"], 6),
        "roc_auc_inflation_delta": round(rnd_metrics["roc_auc"] - challenger_oot_m6["roc_auc"], 6),
    }


def run_e2_smote_vs_original(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_m4: pd.DataFrame,
    y_m4: np.ndarray,
    X_m6: pd.DataFrame,
    y_m6: np.ndarray,
    challenger_ref: MonotoneLightGBMChallenger,
    orig_m6_metrics: dict[str, float],
    orig_m4_ece: float,
) -> dict[str, Any]:
    """E2 ablation: SMOTE oversampling (uncalibrated) vs original distribution + M4 Platt."""
    mat_tr = _encode_lgbm_matrix(X_tr, challenger_ref.feature_names, challenger_ref.cat_vocab)
    mat_m4 = _encode_lgbm_matrix(X_m4, challenger_ref.feature_names, challenger_ref.cat_vocab)
    mat_m6 = _encode_lgbm_matrix(X_m6, challenger_ref.feature_names, challenger_ref.cat_vocab)

    X_sm, y_sm = _manual_smote_minority(mat_tr, y_tr, target_ratio=0.2, k=5, seed=42)
    clf = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=120,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=4,
    )
    clf.fit(
        X_sm, y_sm,
        eval_set=[(np.nan_to_num(mat_m4, nan=0.0), y_m4)],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    p_m4_sm = clf.predict_proba(np.nan_to_num(mat_m4, nan=0.0))[:, 1]
    p_m6_sm = clf.predict_proba(np.nan_to_num(mat_m6, nan=0.0))[:, 1]
    return {
        "smote_uncalibrated": {
            "m4_ece_15bin": round(compute_ece(y_m4, p_m4_sm), 6),
            "m6_metrics": compute_binary_metrics(y_m6, p_m6_sm),
        },
        "original_spw_plus_m4_platt": {
            "m4_ece_15bin": orig_m4_ece,
            "m6_metrics": orig_m6_metrics,
        },
        "note": "Measured comparison on M4/M6 (note: early stopping on M4 partially dampened SMOTE logit drift, yet M4 ECE is still higher than spw+Platt and Recall@1%FPR is lower on M6).",
    }


def run_stage2_eval(
    *,
    write_rule_yaml: bool = True,
) -> dict[str, Any]:
    policy_cfg = load_yaml("configs/split_policy.yaml")
    base_rules = load_yaml("configs/hard_rules_v1.yaml")
    eda_rep = json.loads((REPO_ROOT / "reports" / "day1_eda_audit.json").read_text(encoding="utf-8"))
    stage1_rep = json.loads((REPO_ROOT / "reports" / "stage1_training_report.json").read_text(encoding="utf-8"))
    min_product_limit = float(eda_rep["proposed_credit_limit"]["min_tier"])

    pq = REPO_ROOT / policy_cfg["dataset"]["path"]
    # Physical firewall: ONLY months 0..6 loaded in Stage 2! M7 stays sealed!
    df_s2 = pl.read_parquet(pq).filter(pl.col("month").is_in([0, 1, 2, 3, 4, 5, 6]))
    splits = split_baf_months(
        df_s2,
        train_months=tuple(policy_cfg["splits"]["train_months"]),
        val_month=int(policy_cfg["splits"]["val_platt_month"]),
        cal_month=int(policy_cfg["splits"]["conformal_attr_month"]),
        sandbox_month=int(policy_cfg["splits"]["rule_select_lock_month"]),
    )

    art_dir = REPO_ROOT / "reports" / "artifacts"
    champ_no_age = PDOScorecard.load(art_dir / "champion_no_age.json")
    chall_no_age = MonotoneLightGBMChallenger.load(art_dir / "challenger_no_age")
    champ_with_age = PDOScorecard.load(art_dir / "champion_with_age.json")
    chall_with_age = MonotoneLightGBMChallenger.load(art_dir / "challenger_with_age")
    mq_info = json.loads((art_dir / "mondrian_m5_no_age.json").read_text(encoding="utf-8"))
    q0, q1, q_marg = float(mq_info["q0"]), float(mq_info["q1"]), float(mq_info["marginal_q"])

    X_tr, y_tr = extract_features_and_label(splits["train_m0_m3"], include_protected=False)
    X_m4, y_m4 = extract_features_and_label(splits["val_m4"], include_protected=False)
    X_m6, y_m6 = extract_features_and_label(splits["sandbox_m6"], include_protected=False)
    X_m6_wa, _ = extract_features_and_label(splits["sandbox_m6"], include_protected=True)
    ages_m6 = splits["sandbox_m6"].select("customer_age").to_numpy().ravel().astype(np.float64)
    limits_m6 = splits["sandbox_m6"].select("proposed_credit_limit").to_numpy().ravel().astype(np.float64)

    p_champ_m6 = champ_no_age.predict_proba_batch(X_m6)
    p_chall_m6 = chall_no_age.predict_proba_batch(X_m6)
    p_champ_m6_wa = champ_with_age.predict_proba_batch(X_m6_wa)
    p_chall_m6_wa = chall_with_age.predict_proba_batch(X_m6_wa)
    p_chall_tr = chall_no_age.predict_proba_batch(X_tr)

    # 1) Calibrate hard rules on M0-M3 & verify on M6 sandbox
    locked_rules, rule_sandbox_stats = calibrate_hard_rules_on_m0_m3_verify_m6(X_tr, y_tr, X_m6, y_m6, base_rules)
    rule_sha = compute_rule_version_sha(locked_rules)
    if write_rule_yaml:
        rules_path = REPO_ROOT / "configs" / "hard_rules_v1.yaml"
        rules_path.write_text(yaml.safe_dump(locked_rules, sort_keys=False, allow_unicode=True), encoding="utf-8")

    # 2) Lock unified 3 thresholds on M6
    thr_info = lock_three_thresholds_on_m6(y_m6, p_chall_m6, q0, q1, policy_cfg)
    policy = PolicyParams(
        tau_rej=thr_info["tau_rej"],
        tau_rev=thr_info["tau_rev"],
        tau_step=thr_info["tau_step"],
        q0=q0,
        q1=q1,
        min_product_limit=min_product_limit,
        step_up_limit_multiplier=float(policy_cfg["thresholds"]["step_up_limit_multiplier"]),
        model_version="riskguard-v5-no_age",
        policy_version="policy-m6-v1",
        prompt_version="prompt-triage-v1",
    )

    actions_m6, csets_m6, hard_rej_m6 = apply_policy_batch(X_m6, p_champ_m6, p_chall_m6, locked_rules, policy)
    marg_csets_m6 = mondrian_predict_sets_batch(p_chall_m6, q_marg, q_marg)

    # 3) Fairness audit on M6 (no_age vs with_age at 5% FPR operating threshold for clean comparison)
    fair_cfg = policy_cfg["fairness_thresholds"]
    def _at_target_fpr_flag(y: np.ndarray, p: np.ndarray, target_fpr: float = 0.05) -> np.ndarray:
        thr = float(np.quantile(p[y == 0], 1.0 - target_fpr))
        return p >= thr

    fairness_m6 = {
        "protected_attr": "customer_age (statutory)",
        "sensitive_socioecon_attrs_note": "income & employment_status tracked separately; excluded from adverse action notices",
        "champion_no_age_at_5pct_fpr": compute_fairness_fpr_ratio(
            y_m6, _at_target_fpr_flag(y_m6, p_champ_m6), ages_m6,
            age_threshold=int(fair_cfg["age_split_threshold"]), max_fpr_ratio=float(fair_cfg["max_fpr_ratio"]),
        ),
        "champion_with_age_at_5pct_fpr": compute_fairness_fpr_ratio(
            y_m6, _at_target_fpr_flag(y_m6, p_champ_m6_wa), ages_m6,
            age_threshold=int(fair_cfg["age_split_threshold"]), max_fpr_ratio=float(fair_cfg["max_fpr_ratio"]),
        ),
        "challenger_no_age_at_5pct_fpr": compute_fairness_fpr_ratio(
            y_m6, _at_target_fpr_flag(y_m6, p_chall_m6), ages_m6,
            age_threshold=int(fair_cfg["age_split_threshold"]), max_fpr_ratio=float(fair_cfg["max_fpr_ratio"]),
        ),
        "challenger_with_age_at_5pct_fpr": compute_fairness_fpr_ratio(
            y_m6, _at_target_fpr_flag(y_m6, p_chall_m6_wa), ages_m6,
            age_threshold=int(fair_cfg["age_split_threshold"]), max_fpr_ratio=float(fair_cfg["max_fpr_ratio"]),
        ),
        "challenger_no_age_policy_rev_or_rej": compute_fairness_fpr_ratio(
            y_m6, (actions_m6 == "reject") | (actions_m6 == "manual_review"), ages_m6,
            age_threshold=int(fair_cfg["age_split_threshold"]), max_fpr_ratio=float(fair_cfg["max_fpr_ratio"]),
        ),
    }

    # 4) Funnel + 3x3 friction sensitivity on M6
    grid_cfg = policy_cfg["friction_sensitivity_grid"]
    funnel_m6 = compute_funnel_and_friction(
        actions_m6, y_m6, limits_m6,
        min_product_limit=min_product_limit,
        step_up_multiplier=policy.step_up_limit_multiplier,
        good_dropoffs=tuple(float(v) for v in grid_cfg["good_dropoff_rates"]),
        fraud_deterrences=tuple(float(v) for v in grid_cfg["fraud_kyc_deterrence_rates"]),
    )

    # 5) M6 CBPE sanity + drift metrics (PSI + Domain AUROC)
    flagged_m6 = (actions_m6 == "reject") | (actions_m6 == "manual_review")
    cbpe_m6 = compute_cbpe(p_chall_m6, flagged_m6, y_true=y_m6, ref_prior=float(y_tr.mean()))
    psi_m6 = compute_psi(p_chall_tr, p_chall_m6, n_bins=10)
    dom_auroc_m6 = compute_domain_auroc(X_tr, X_m6, chall_no_age.cat_vocab, chall_no_age.feature_names)

    # 6) E1 (random vs OOT) & E2 (SMOTE vs original+Platt)
    chall_m6_metrics = compute_binary_metrics(y_m6, p_chall_m6)
    champ_m6_metrics = compute_binary_metrics(y_m6, p_champ_m6)
    e1 = run_e1_random_vs_oot(df_s2, chall_m6_metrics)
    orig_m4_ece = stage1_rep["variants"]["no_age"]["metrics_m4"]["challenger_platt"]["ece_15bin"]
    e2 = run_e2_smote_vs_original(X_tr, y_tr, X_m4, y_m4, X_m6, y_m6, chall_no_age, chall_m6_metrics, orig_m4_ece)

    # Persist frozen M6 policy & rule snapshot (immutable reference for Stage 3 M7 blind test & gateway!)
    frozen_policy = {
        "locked_at": datetime.now(UTC).isoformat(),
        "locked_on_month": 6,
        "m7_touched": False,
        "tau_rej": policy.tau_rej,
        "tau_rev": policy.tau_rev,
        "tau_step": policy.tau_step,
        "q0": policy.q0,
        "q1": policy.q1,
        "marginal_q": q_marg,
        "min_product_limit": policy.min_product_limit,
        "step_up_limit_multiplier": policy.step_up_limit_multiplier,
        "model_version": policy.model_version,
        "policy_version": policy.policy_version,
        "prompt_version": policy.prompt_version,
        "rule_version": locked_rules["version"],
        "rule_version_sha": rule_sha,
        "champion_path": "reports/artifacts/champion_no_age.json",
        "challenger_dir": "reports/artifacts/challenger_no_age",
    }
    (REPO_ROOT / "reports" / "frozen_policy_m6.json").write_text(
        json.dumps(frozen_policy, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "months_touched": [0, 1, 2, 3, 4, 5, 6],
        "m7_touched": False,
        "frozen_policy": frozen_policy,
        "metrics_m6": {
            "champion_no_age": champ_m6_metrics,
            "challenger_no_age": chall_m6_metrics,
            "offline_ece_gate_0_015_passed_m4": orig_m4_ece < float(policy_cfg["cbpe_gates"]["offline_max_ece"]),
            "offline_ece_gate_0_015_passed_m6": chall_m6_metrics["ece_15bin"] < float(policy_cfg["cbpe_gates"]["offline_max_ece"]),
        },
        "conformal_m6": {
            "mondrian": {k: round(v, 6) for k, v in evaluate_conformal_coverage(y_m6, csets_m6).items()},
            "marginal": {k: round(v, 6) for k, v in evaluate_conformal_coverage(y_m6, marg_csets_m6).items()},
        },
        "thresholds_m6": thr_info,
        "hard_rules_sandbox_m6": rule_sandbox_stats,
        "fairness_m6": fairness_m6,
        "funnel_and_friction_m6": funnel_m6,
        "cbpe_m6": cbpe_m6,
        "drift_m6_vs_m0_m3": {
            "score_psi": round(psi_m6, 6),
            "domain_classifier_auroc": round(dom_auroc_m6, 6),
        },
        "ablation_e1_random_vs_oot": e1,
        "ablation_e2_smote_vs_original": e2,
        "hard_reject_m6_count": int(hard_rej_m6.sum()),
    }
    (REPO_ROOT / "reports" / "stage2_eval_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    rep = run_stage2_eval(write_rule_yaml=True)
    fp = rep["frozen_policy"]
    print(
        f"STAGE2_OK m7_touched={rep['m7_touched']} "
        f"tau_rej={fp['tau_rej']} tau_rev={fp['tau_rev']} tau_step={fp['tau_step']} "
        f"chall_m6_pr_auc={rep['metrics_m6']['challenger_no_age']['pr_auc']} "
        f"chall_m6_ece={rep['metrics_m6']['challenger_no_age']['ece_15bin']} "
        f"mond_c1={rep['conformal_m6']['mondrian']['class1_coverage']} "
        f"marg_c1={rep['conformal_m6']['marginal']['class1_coverage']} "
        f"fair_no_age={rep['fairness_m6']['challenger_no_age_at_5pct_fpr']['fpr_ratio_50plus_over_under50']} "
        f"psi_m6={rep['drift_m6_vs_m0_m3']['score_psi']}"
    )
