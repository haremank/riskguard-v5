"""Fairness-Risk Pareto Frontier (Hardt Equalized Odds diagnostic bound + Proxy-Pruning LDA search).

CRITICAL LEGAL / COMPLIANCE BOUNDARY (US ECOA / Regulation B, 12 CFR 1002):
- Explicitly using protected attribute `customer_age >= 50` to set different rejection thresholds in
  production is generally prohibited disparate treatment.
- Therefore, Hardt Equalized Odds group-specific thresholds are computed STRICTLY as a **theoretical
  Pareto diagnostic bound** to quantify the irreducible Chouldechova (2017) accuracy/fairness trade-off.
- Production-feasible remediation uses **Less Discriminatory Alternative (LDA)** proxy-feature
  pruning + reweighting (single unified threshold, zero protected attribute at inference) and
  low-friction `step_up_cap`.
"""
from __future__ import annotations

import json
import pathlib
from datetime import UTC, datetime
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from riskguard.config import REPO_ROOT, load_yaml
from riskguard.data.shared_features import extract_features_and_label
from riskguard.modeling.challenger import (
    MonotoneLightGBMChallenger,
    _encode_lgbm_matrix,
)
from riskguard.modeling.eval_frontier import compute_fairness_fpr_ratio


def _recall_at_fpr(y: np.ndarray, p: np.ndarray, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    mask = fpr <= target_fpr
    return float(np.max(tpr[mask])) if np.any(mask) else 0.0


def fit_hardt_equalized_odds_bound(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    ages_cal: np.ndarray,
    *,
    target_ratio: float,
    overall_fpr_target: float = 0.05,
    age_threshold: int = 50,
) -> dict[str, float]:
    """Fit diagnostic-only group thresholds on M4-M5 achieving FPR(50+) / FPR(<50) <= target_ratio."""
    y = np.asarray(y_cal, dtype=np.int64)
    p = np.asarray(p_cal, dtype=np.float64)
    g_old = np.asarray(ages_cal, dtype=np.float64) >= age_threshold
    g_yng = ~g_old

    neg_old = g_old & (y == 0)
    neg_yng = g_yng & (y == 0)
    w_old = float(neg_old.sum()) / max(float((y == 0).sum()), 1.0)
    w_yng = 1.0 - w_old

    # Solve: w_yng * f_yng + w_old * min(f_old_base, target_ratio * f_yng) = overall_fpr_target
    f_yng = overall_fpr_target / max(w_yng + w_old * target_ratio, 1e-9)
    f_old = min(target_ratio * f_yng, 0.99)
    t_old = float(np.quantile(p[neg_old], 1.0 - f_old))
    t_yng = float(np.quantile(p[neg_yng], 1.0 - f_yng))
    return {
        "target_fpr_ratio": target_ratio,
        "tau_50plus_diagnostic_only": round(t_old, 8),
        "tau_under50_diagnostic_only": round(t_yng, 8),
        "cal_fpr_50plus": round(f_old, 6),
        "cal_fpr_under50": round(f_yng, 6),
    }


def eval_hardt_bound(
    y: np.ndarray,
    p: np.ndarray,
    ages: np.ndarray,
    bound: dict[str, float],
    *,
    age_threshold: int = 50,
) -> dict[str, Any]:
    g_old = np.asarray(ages, dtype=np.float64) >= age_threshold
    flag = np.where(g_old, p >= bound["tau_50plus_diagnostic_only"], p >= bound["tau_under50_diagnostic_only"])
    fair = compute_fairness_fpr_ratio(y, flag, ages, age_threshold=age_threshold, max_fpr_ratio=bound["target_fpr_ratio"])
    pos = y == 1
    neg = y == 0
    rec = float(flag[pos].mean()) if np.any(pos) else 0.0
    fpr = float(flag[neg].mean()) if np.any(neg) else 0.0
    return {
        "target_fpr_ratio": bound["target_fpr_ratio"],
        "actual_fpr_ratio": fair["fpr_ratio_50plus_over_under50"],
        "fpr_50plus": fair["fpr_50plus"],
        "fpr_under50": fair["fpr_under50"],
        "overall_fpr": round(fpr, 6),
        "overall_recall": round(rec, 6),
        "flag_rate": round(float(flag.mean()), 6),
    }


def _rank_age_proxies(X: pd.DataFrame, ages: np.ndarray, numeric_cols: list[str]) -> list[dict[str, Any]]:
    g = (np.asarray(ages, dtype=np.float64) >= 50).astype(np.float64)
    rows: list[dict[str, Any]] = []
    for col in numeric_cols:
        vals = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=np.float64)
        ok = np.isfinite(vals)
        if ok.sum() < 100:
            continue
        vc = vals[ok] - float(np.mean(vals[ok]))
        gc = g[ok] - float(np.mean(g[ok]))
        denom = (float(np.std(vc)) * float(np.std(gc)) + 1e-12) * ok.sum()
        corr = float(np.sum(vc * gc)) / denom if denom > 0 else 0.0
        rows.append({"feature": col, "abs_corr_age50": round(abs(corr), 4), "signed_corr": round(corr, 4)})
    rows.sort(key=lambda r: r["abs_corr_age50"], reverse=True)
    return rows


def run_fairness_pareto_audit(out_path: pathlib.Path | None = None) -> dict[str, Any]:
    fp = json.loads((REPO_ROOT / "reports" / "frozen_policy_m6.json").read_text(encoding="utf-8"))
    policy_cfg = load_yaml("configs/split_policy.yaml")
    pq = REPO_ROOT / policy_cfg["dataset"]["path"]

    df_all = pl.read_parquet(pq)
    df_tr = df_all.filter(pl.col("month").is_in([0, 1, 2, 3]))
    df_m45 = df_all.filter(pl.col("month").is_in([4, 5]))
    df_m7 = df_all.filter(pl.col("month") == 7)

    chall = MonotoneLightGBMChallenger.load(REPO_ROOT / fp["challenger_dir"])
    X_tr, y_tr = extract_features_and_label(df_tr, include_protected=False)
    X_m45, y_m45 = extract_features_and_label(df_m45, include_protected=False)
    X_m7, y_m7 = extract_features_and_label(df_m7, include_protected=False)

    ages_tr = df_tr.select("customer_age").to_numpy().ravel().astype(np.float64)
    ages_m45 = df_m45.select("customer_age").to_numpy().ravel().astype(np.float64)
    ages_m7 = df_m7.select("customer_age").to_numpy().ravel().astype(np.float64)

    p_m45 = chall.predict_proba_batch(X_m45)
    p_m7 = chall.predict_proba_batch(X_m7)

    # Single unified threshold baseline at 5% FPR calibrated strictly on M4-M5
    tau_unified_5 = float(np.quantile(p_m45[y_m45 == 0], 0.95))
    flag_uni_m7 = p_m7 >= tau_unified_5
    uni_fair_m7 = compute_fairness_fpr_ratio(y_m7, flag_uni_m7, ages_m7, age_threshold=50, max_fpr_ratio=1.25)
    uni_rec_m7 = float(flag_uni_m7[y_m7 == 1].mean())
    uni_fpr_m7 = float(flag_uni_m7[y_m7 == 0].mean())

    # 1) Hardt Equalized Odds diagnostic Pareto frontier (fit strictly on M4-M5, blind-eval on M7)
    frontier: list[dict[str, Any]] = []
    for ratio in (2.0, 1.5, 1.25, 1.0):
        bnd = fit_hardt_equalized_odds_bound(y_m45, p_m45, ages_m45, target_ratio=ratio, overall_fpr_target=0.05)
        ev = eval_hardt_bound(y_m7, p_m7, ages_m7, bnd)
        ev["recall_delta_vs_unified_pp"] = round((ev["overall_recall"] - uni_rec_m7) * 100.0, 2)
        ev["fraud_caught_m7"] = int(
            np.sum(np.where(ages_m7 >= 50, p_m7 >= bnd["tau_50plus_diagnostic_only"], p_m7 >= bnd["tau_under50_diagnostic_only"]) & (y_m7 == 1))
        )
        frontier.append({"bound_m4_m5": bnd, "blind_eval_m7": ev})

    # 2) Production-feasible LDA search: rank age-proxy numeric features on M0-M3, prune top-k + reweight
    num_cols = [c for c in chall.feature_names if c not in chall.cat_vocab]
    proxy_ranking = _rank_age_proxies(X_tr, ages_tr, num_cols)
    top_proxies = [r["feature"] for r in proxy_ranking[:6]]

    base_roc_m7 = float(roc_auc_score(y_m7, p_m7))
    base_pr_m7 = float(average_precision_score(y_m7, p_m7))
    lda_variants: list[dict[str, Any]] = []
    g_tr_old = ages_tr >= 50

    for label, drop_cols, reweight_old in (
        ("baseline_no_age", [], 1.0),
        ("prune_top2_proxies", top_proxies[:2], 1.0),
        ("prune_top4_proxies", top_proxies[:4], 1.0),
        # Diagnostic only: increase (>1.0) false-positive penalty on 50+ good applicants (previous 0.6 was inverted).
        ("prune_top2_plus_reweight_old_good_1.6_diag", top_proxies[:2], 1.6),
    ):
        keep_cols = [c for c in chall.feature_names if c not in drop_cols]
        mat_tr = _encode_lgbm_matrix(X_tr, keep_cols, {k: v for k, v in chall.cat_vocab.items() if k in keep_cols})
        mat_m45 = _encode_lgbm_matrix(X_m45, keep_cols, {k: v for k, v in chall.cat_vocab.items() if k in keep_cols})
        mat_m7 = _encode_lgbm_matrix(X_m7, keep_cols, {k: v for k, v in chall.cat_vocab.items() if k in keep_cols})
        sw = np.ones(len(y_tr), dtype=np.float64)
        if reweight_old != 1.0:
            sw[(y_tr == 0) & g_tr_old] = reweight_old
        clf = lgb.LGBMClassifier(
            n_estimators=260,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=120,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
            n_jobs=4,
        )
        clf.fit(
            mat_tr,
            y_tr,
            sample_weight=sw,
            eval_set=[(mat_m45, y_m45)],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        pm45_v = clf.predict_proba(mat_m45)[:, 1]
        pm7_v = clf.predict_proba(mat_m7)[:, 1]
        tau_v = float(np.quantile(pm45_v[y_m45 == 0], 0.95))
        flag_m7_v = pm7_v >= tau_v
        fair_v = compute_fairness_fpr_ratio(y_m7, flag_m7_v, ages_m7, age_threshold=50, max_fpr_ratio=1.25)
        roc_v = float(roc_auc_score(y_m7, pm7_v))
        pr_v = float(average_precision_score(y_m7, pm7_v))
        rec_cal_m7 = float(flag_m7_v[y_m7 == 1].mean()) if np.any(y_m7 == 1) else 0.0
        lda_variants.append({
            "variant": label,
            "dropped_proxies": drop_cols,
            "good_50plus_sample_weight": reweight_old,
            "tau_calibrated_on_m4_m5": round(tau_v, 8),
            "roc_auc_m7": round(roc_v, 6),
            "roc_auc_delta_vs_prod": round(roc_v - base_roc_m7, 6),
            "pr_auc_m7": round(pr_v, 6),
            "pr_auc_delta_vs_prod": round(pr_v - base_pr_m7, 6),
            "recall_at_calibrated_tau_m7": round(rec_cal_m7, 6),
            "oracle_recall_at_5pct_fpr_m7_diag": round(_recall_at_fpr(y_m7, pm7_v, 0.05), 6),
            "fpr_ratio_m7": fair_v["fpr_ratio_50plus_over_under50"],
            "fpr_50plus_m7": fair_v["fpr_50plus"],
            "fpr_under50_m7": fair_v["fpr_under50"],
            "passed_4_5_band": fair_v["passed_4_5_band"],
            "deployable_unified_threshold": reweight_old == 1.0,
            "note": "Offline diagnostic only; do not select winning variant directly on locked blind M7."
            if reweight_old == 1.0
            else "Offline diagnostic only; demographic training weights require legal counsel review before production.",
        })

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "compliance_boundary": (
            "ECOA / Regulation B (12 CFR 1002): Group-specific age>=50 thresholds are evaluated STRICTLY as a "
            "theoretical Hardt Equalized Odds Pareto diagnostic bound (NOT deployable in production). "
            "Production remediation uses single-threshold LDA proxy-pruning/reweighting + low-friction step_up_cap."
        ),
        "unified_baseline_m7": {
            "tau_calibrated_on_m4_m5": round(tau_unified_5, 8),
            "roc_auc_m7": round(base_roc_m7, 6),
            "pr_auc_m7": round(base_pr_m7, 6),
            "overall_fpr": round(uni_fpr_m7, 6),
            "overall_recall": round(uni_rec_m7, 6),
            "fraud_caught_m7": int(np.sum(flag_uni_m7 & (y_m7 == 1))),
            "fpr_ratio_m7": uni_fair_m7["fpr_ratio_50plus_over_under50"],
            "fpr_50plus_m7": uni_fair_m7["fpr_50plus"],
            "fpr_under50_m7": uni_fair_m7["fpr_under50"],
        },
        "hardt_pareto_diagnostic_bound_only": frontier,
        "top_age_proxy_features_m0_m3": proxy_ranking[:10],
        "lda_unified_threshold_search_m7": lda_variants,
    }
    dest = out_path or (REPO_ROOT / "reports" / "v23_fairness_pareto_m7.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_fairness_pareto_audit()
    u = rep["unified_baseline_m7"]
    print(f"FAIRNESS_PARETO_OK unified_ratio={u['fpr_ratio_m7']} rec={u['overall_recall']} caught={u['fraud_caught_m7']}")
    for row in rep["hardt_pareto_diagnostic_bound_only"]:
        ev = row["blind_eval_m7"]
        print(f"  [DIAG_HARDT] target={ev['target_fpr_ratio']} actual={ev['actual_fpr_ratio']} rec={ev['overall_recall']} delta_pp={ev['recall_delta_vs_unified_pp']}")
    for row in rep["lda_unified_threshold_search_m7"]:
        print(f"  [LDA] {row['variant']}: roc={row['roc_auc_m7']} pr={row['pr_auc_m7']} ratio={row['fpr_ratio_m7']} pass={row['passed_4_5_band']}")
