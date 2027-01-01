"""Kaggle-inspired model stability & time-consistency feature screening (strictly zero-leakage).

Adapted from:
- Home Credit Credit Risk Model Stability (2024): gini_stability metric
  (mean(gini_t) + w_fallingrate * min(0, slope) + w_resstd * std(residuals))
- IEEE-CIS Fraud Detection (Chris Deotte 0.9600): time-consistency screening
  (per-feature early-window vs late-window AUC stability, WITHOUT leaking test/future data).
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score

from riskguard.config import REPO_ROOT, load_yaml
from riskguard.data.shared_features import (
    CATEGORICAL_COLS,
    extract_features_and_label,
    split_baf_months,
)
from riskguard.modeling.challenger import MonotoneLightGBMChallenger
from riskguard.modeling.eval_frontier import compute_domain_auroc, compute_psi
from riskguard.modeling.train_stage1 import compute_binary_metrics


def compute_gini_stability(
    periods: np.ndarray,
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    w_fallingrate: float = 88.0,
    w_resstd: float = -0.5,
) -> dict[str, Any]:
    """Compute Home Credit 2024 Gini Stability over discrete time periods (e.g., months)."""
    p = np.asarray(periods)
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)

    uniq = sorted(np.unique(p).tolist())
    gini_by_period: list[dict[str, Any]] = []
    ys: list[float] = []
    xs: list[float] = []
    for t in uniq:
        mask = p == t
        if np.unique(y[mask]).size < 2:
            continue
        auc = float(roc_auc_score(y[mask], s[mask]))
        g = 2.0 * auc - 1.0
        gini_by_period.append({"period": int(t), "auc": round(auc, 6), "gini": round(g, 6), "n": int(mask.sum())})
        xs.append(float(t))
        ys.append(g)

    if len(ys) < 2:
        g0 = ys[0] if ys else 0.0
        return {
            "gini_stability": round(g0, 6),
            "mean_gini": round(g0, 6),
            "slope": 0.0,
            "falling_rate": 0.0,
            "residual_std": 0.0,
            "low_period_count_warning": True,
            "by_period": gini_by_period,
        }

    x = np.asarray(xs, dtype=np.float64)
    x = x - x[0]
    y_arr = np.asarray(ys, dtype=np.float64)
    slope, intercept = np.polyfit(x, y_arr, 1)
    y_hat = slope * x + intercept
    res_std = float(np.std(y_arr - y_hat))
    falling_rate = min(0.0, float(slope))
    stability = float(np.mean(y_arr) + w_fallingrate * falling_rate + w_resstd * res_std)
    return {
        "gini_stability": round(stability, 6),
        "mean_gini": round(float(np.mean(y_arr)), 6),
        "slope": round(float(slope), 6),
        "falling_rate": round(falling_rate, 6),
        "residual_std": round(res_std, 6),
        "low_period_count_warning": len(ys) < 6,
        "by_period": gini_by_period,
    }


def screen_feature_time_consistency(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    months_train: np.ndarray,
    *,
    psi_drop_threshold: float = 0.25,
    max_auc_gap: float = 0.08,
) -> list[dict[str, Any]]:
    """Screen numeric features using ONLY training periods (early vs late split) — zero future leakage!"""
    m = np.asarray(months_train, dtype=np.int64)
    y = np.asarray(y_train, dtype=np.int64)
    uniq = sorted(int(v) for v in np.unique(m))
    mid = max(1, len(uniq) // 2)
    early_mask = np.isin(m, uniq[:mid])
    late_mask = np.isin(m, uniq[mid:])

    results: list[dict[str, Any]] = []
    for col in X_train.columns:
        if col in CATEGORICAL_COLS:
            continue
        arr = pd.to_numeric(X_train[col], errors="coerce").to_numpy(dtype=np.float64)
        e_vals = arr[early_mask]
        l_vals = arr[late_mask]
        e_valid = ~np.isnan(e_vals)
        l_valid = ~np.isnan(l_vals)
        if e_valid.sum() < 100 or l_valid.sum() < 100:
            continue
        psi = compute_psi(e_vals[e_valid], l_vals[l_valid], n_bins=10)
        e_y = y[early_mask][e_valid]
        l_y = y[late_mask][l_valid]
        if np.unique(e_y).size < 2 or np.unique(l_y).size < 2:
            continue
        auc_e = float(roc_auc_score(e_y, e_vals[e_valid]))
        auc_l = float(roc_auc_score(l_y, l_vals[l_valid]))
        # Flip direction consistently so AUC >= 0.5 measures strength
        if auc_e < 0.5:
            auc_e = 1.0 - auc_e
            auc_l = 1.0 - auc_l
        gap = abs(auc_l - auc_e)
        flagged = (psi >= psi_drop_threshold) or (gap >= max_auc_gap)
        results.append({
            "feature": col,
            "train_internal_psi": round(psi, 6),
            "auc_early": round(auc_e, 4),
            "auc_late": round(auc_l, 4),
            "auc_gap": round(gap, 4),
            "flagged_unstable": bool(flagged),
        })
    results.sort(key=lambda r: (-r["train_internal_psi"], -r["auc_gap"]))
    return results


def run_m0_m6_stability_ablation() -> dict[str, Any]:
    """Compare baseline Challenger vs dropping train-internal high-drift features (STRICTLY M0-M6, never M7!)."""
    policy_cfg = load_yaml("configs/split_policy.yaml")
    pq = REPO_ROOT / policy_cfg["dataset"]["path"]
    df = pl.read_parquet(pq).filter(pl.col("month").is_in([0, 1, 2, 3, 4, 5, 6]))
    splits = split_baf_months(
        df,
        train_months=tuple(policy_cfg["splits"]["train_months"]),
        val_month=int(policy_cfg["splits"]["val_platt_month"]),
        cal_month=int(policy_cfg["splits"]["conformal_attr_month"]),
        sandbox_month=int(policy_cfg["splits"]["rule_select_lock_month"]),
    )

    X_tr, y_tr = extract_features_and_label(splits["train_m0_m3"], include_protected=False)
    m_tr = splits["train_m0_m3"].select("month").to_numpy().ravel().astype(np.int64)
    X_m4, y_m4 = extract_features_and_label(splits["val_m4"], include_protected=False)
    X_m5, y_m5 = extract_features_and_label(splits["cal_m5"], include_protected=False)
    X_m6, y_m6 = extract_features_and_label(splits["sandbox_m6"], include_protected=False)

    # 1) Screen strictly inside M0-M3 (early M0-M1 vs late M2-M3)
    screening = screen_feature_time_consistency(X_tr, y_tr, m_tr, psi_drop_threshold=0.25, max_auc_gap=0.08)
    unstable_cols = [r["feature"] for r in screening if r["flagged_unstable"]]

    # 2) Baseline Challenger (loaded from Stage 1 artifact)
    base_chall = MonotoneLightGBMChallenger.load(REPO_ROOT / "reports" / "artifacts" / "challenger_no_age")
    p_m4_b = base_chall.predict_proba_batch(X_m4)
    p_m5_b = base_chall.predict_proba_batch(X_m5)
    p_m6_b = base_chall.predict_proba_batch(X_m6)

    periods_eval = np.concatenate([
        np.full(len(y_m4), 4), np.full(len(y_m5), 5), np.full(len(y_m6), 6),
    ])
    y_eval = np.concatenate([y_m4, y_m5, y_m6])
    base_stab = compute_gini_stability(periods_eval, y_eval, np.concatenate([p_m4_b, p_m5_b, p_m6_b]))
    base_dom_auroc = compute_domain_auroc(X_tr, X_m6, base_chall.cat_vocab, base_chall.feature_names)

    # 3) Ablation: drop unstable features discovered strictly on M0-M3
    keep_cols = [c for c in X_tr.columns if c not in unstable_cols]
    stable_chall = MonotoneLightGBMChallenger.fit(
        X_tr[keep_cols], y_tr, m_tr, X_m4[keep_cols], y_m4, use_monotone=True
    )
    p_m4_s = stable_chall.predict_proba_batch(X_m4[keep_cols])
    p_m5_s = stable_chall.predict_proba_batch(X_m5[keep_cols])
    p_m6_s = stable_chall.predict_proba_batch(X_m6[keep_cols])
    stab_res = compute_gini_stability(periods_eval, y_eval, np.concatenate([p_m4_s, p_m5_s, p_m6_s]))
    stab_dom_auroc = compute_domain_auroc(X_tr[keep_cols], X_m6[keep_cols], stable_chall.cat_vocab, stable_chall.feature_names)

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "m7_touched": False,
        "train_internal_unstable_features": unstable_cols,
        "screening_top10": screening[:10],
        "baseline_challenger": {
            "n_features": len(X_tr.columns),
            "m6_metrics": compute_binary_metrics(y_m6, p_m6_b),
            "m4_m6_gini_stability": base_stab,
            "domain_auroc_m6_vs_m0_m3": round(base_dom_auroc, 6),
        },
        "time_consistent_challenger": {
            "n_features": len(keep_cols),
            "dropped_features": unstable_cols,
            "m6_metrics": compute_binary_metrics(y_m6, p_m6_s),
            "m4_m6_gini_stability": stab_res,
            "domain_auroc_m6_vs_m0_m3": round(stab_dom_auroc, 6),
        },
    }
    out = REPO_ROOT / "reports" / "kaggle_stability_ablation_m6.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    r = run_m0_m6_stability_ablation()
    b = r["baseline_challenger"]
    s = r["time_consistent_challenger"]
    print(
        f"STABILITY_OK dropped={r['train_internal_unstable_features']} "
        f"base_gini_stab={b['m4_m6_gini_stability']['gini_stability']} "
        f"stable_gini_stab={s['m4_m6_gini_stability']['gini_stability']} "
        f"base_m6_pr={b['m6_metrics']['pr_auc']} stable_m6_pr={s['m6_metrics']['pr_auc']} "
        f"base_dom={b['domain_auroc_m6_vs_m0_m3']} stable_dom={s['domain_auroc_m6_vs_m0_m3']}"
    )
