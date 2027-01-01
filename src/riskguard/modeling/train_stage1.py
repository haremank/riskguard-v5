"""Stage 1 orchestrator: Fit Champion PDO LR, Challenger Monotone LGBM + M4 Platt, M5 Mondrian CP.

STRICT ISOLATION: Never reads M6 or M7 rows into any fitting, calibration, or quantile estimation step.
"""
from __future__ import annotations

import json
import pathlib
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from riskguard.config import REPO_ROOT, load_yaml
from riskguard.data.shared_features import extract_features_and_label, split_baf_months
from riskguard.modeling.challenger import MonotoneLightGBMChallenger
from riskguard.modeling.mondrian_cp import (
    evaluate_conformal_coverage,
    fit_marginal_quantile,
    fit_mondrian_quantiles,
    mondrian_predict_sets_batch,
)
from riskguard.modeling.scorecard import PDOScorecard


def compute_ece(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 15) -> float:
    """Equal-width Expected Calibration Error on LABELED splits ONLY (never unlabeled M7)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        if np.any(mask):
            ece += (float(mask.sum()) / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def compute_binary_metrics(y_true: np.ndarray, p_pred: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(p_pred, dtype=np.float64)
    fpr, tpr, _ = roc_curve(y, p)
    ks = float(np.max(np.abs(tpr - fpr)))
    rec_1 = float(np.max(tpr[fpr <= 0.01])) if np.any(fpr <= 0.01) else 0.0
    rec_5 = float(np.max(tpr[fpr <= 0.05])) if np.any(fpr <= 0.05) else 0.0
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 6),
        "pr_auc": round(float(average_precision_score(y, p)), 6),
        "ks": round(ks, 6),
        "recall_at_1pct_fpr": round(rec_1, 6),
        "recall_at_5pct_fpr": round(rec_5, 6),
        "ece_15bin": round(compute_ece(y, p, n_bins=15), 6),
    }


def run_stage1(
    parquet_path: pathlib.Path | None = None,
    artifacts_dir: pathlib.Path | None = None,
    report_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    policy = load_yaml("configs/split_policy.yaml")
    pq = parquet_path or (REPO_ROOT / policy["dataset"]["path"])
    art_dir = artifacts_dir or (REPO_ROOT / "reports" / "artifacts")
    rep_path = report_path or (REPO_ROOT / "reports" / "stage1_training_report.json")
    art_dir.mkdir(parents=True, exist_ok=True)

    # Physical firewall: only read months 0, 1, 2, 3, 4, 5 for Stage 1!
    df_s1 = pl.read_parquet(pq).filter(pl.col("month").is_in([0, 1, 2, 3, 4, 5]))
    splits = split_baf_months(
        df_s1,
        train_months=tuple(policy["splits"]["train_months"]),
        val_month=int(policy["splits"]["val_platt_month"]),
        cal_month=int(policy["splits"]["conformal_attr_month"]),
    )
    m_train = splits["train_m0_m3"].select("month").to_numpy().ravel().astype(np.int64)
    sc_cfg = policy["scorecard_pdo"]
    cp_cfg = policy["mondrian_conformal"]

    results: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "months_touched": [0, 1, 2, 3, 4, 5],
        "m6_m7_touched": False,
        "variants": {},
    }

    for variant, inc_prot in (("no_age", False), ("with_age", True)):
        X_tr, y_tr = extract_features_and_label(splits["train_m0_m3"], include_protected=inc_prot)
        X_m4, y_m4 = extract_features_and_label(splits["val_m4"], include_protected=inc_prot)
        X_m5, y_m5 = extract_features_and_label(splits["cal_m5"], include_protected=inc_prot)

        champ = PDOScorecard.fit(
            X_tr,
            y_tr,
            base_score=float(sc_cfg["base_score"]),
            pdo=float(sc_cfg["pdo"]),
            base_odds_good_to_bad=float(sc_cfg["base_odds_good_to_bad"]),
            min_iv=float(sc_cfg["min_iv"]),
            jeffreys_smoothing=float(sc_cfg["jeffreys_smoothing"]),
        )
        champ_path = art_dir / f"champion_{variant}.json"
        champ.save(champ_path)

        chall = MonotoneLightGBMChallenger.fit(X_tr, y_tr, m_train, X_m4, y_m4, use_monotone=True)
        chall_dir = art_dir / f"challenger_{variant}"
        chall.save(chall_dir)

        p_champ_m4 = champ.predict_proba_batch(X_m4)
        p_champ_m5 = champ.predict_proba_batch(X_m5)
        p_chall_m4_raw = chall.predict_raw_prob_batch(X_m4)
        p_chall_m4 = chall.predict_proba_batch(X_m4)
        p_chall_m5 = chall.predict_proba_batch(X_m5)

        mq = fit_mondrian_quantiles(
            y_m5,
            p_chall_m5,
            alpha_0=float(cp_cfg["alpha_0"]),
            alpha_1=float(cp_cfg["alpha_1"]),
            min_positives=int(policy["splits"]["min_m5_positives"]),
        )
        q_marg = fit_marginal_quantile(y_m5, p_chall_m5, alpha=float(cp_cfg["compare_marginal_alpha"]))

        # In-calibration sanity summary (out-of-sample coverage measured later on M6/M7).
        mond_m5_sets = mondrian_predict_sets_batch(p_chall_m5, mq.q0, mq.q1)
        marg_m5_sets = mondrian_predict_sets_batch(p_chall_m5, q_marg, q_marg)

        results["variants"][variant] = {
            "include_protected_customer_age": inc_prot,
            "champion_path": str(champ_path.relative_to(REPO_ROOT)),
            "challenger_dir": str(chall_dir.relative_to(REPO_ROOT)),
            "champion_meta": {
                "n_features_selected": champ.metadata["n_features_selected"],
                "collinearity_dropped": champ.metadata["collinearity_dropped"],
                "all_betas_negative": all(b < 0.0 for b in champ.coefs.values()),
                "intercept": round(champ.intercept, 6),
            },
            "challenger_meta": {
                "best_iteration": chall.metadata["best_iteration"],
                "scale_pos_weight": chall.metadata["scale_pos_weight"],
                "platt_a": chall.metadata["platt_a"],
                "platt_b": chall.metadata["platt_b"],
                "confirmed_monotone_features": chall.metadata["confirmed_monotone_features"],
            },
            "metrics_m4": {
                "champion_lr": compute_binary_metrics(y_m4, p_champ_m4),
                "challenger_raw_uncalibrated": compute_binary_metrics(y_m4, p_chall_m4_raw),
                "challenger_platt": compute_binary_metrics(y_m4, p_chall_m4),
            },
            "metrics_m5": {
                "champion_lr": compute_binary_metrics(y_m5, p_champ_m5),
                "challenger_platt": compute_binary_metrics(y_m5, p_chall_m5),
            },
            "conformal_m5": {
                "q0": round(mq.q0, 8),
                "q1": round(mq.q1, 8),
                "q0_plus_q1": round(mq.q0 + mq.q1, 8),
                "regime": mq.regime,
                "n0": mq.n0,
                "n1": mq.n1,
                "alpha_0": mq.alpha_0,
                "alpha_1": mq.alpha_1,
                "marginal_q": round(q_marg, 8),
                "marginal_alpha": float(cp_cfg["compare_marginal_alpha"]),
                "mondrian_m5_cal_fit": {
                    k: round(v, 6) for k, v in evaluate_conformal_coverage(y_m5, mond_m5_sets).items()
                },
                "marginal_m5_cal_fit": {
                    k: round(v, 6) for k, v in evaluate_conformal_coverage(y_m5, marg_m5_sets).items()
                },
            },
        }

    # Save primary (no_age) conformal quantiles for gateway / M6 / M7
    cp_out = art_dir / "mondrian_m5_no_age.json"
    cp_out.write_text(
        json.dumps(results["variants"]["no_age"]["conformal_m5"], indent=2) + "\n", encoding="utf-8"
    )
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    out = run_stage1()
    na = out["variants"]["no_age"]
    print(
        f"STAGE1_OK m6_m7_touched={out['m6_m7_touched']} "
        f"champ_m5_pr_auc={na['metrics_m5']['champion_lr']['pr_auc']} "
        f"chall_m5_pr_auc={na['metrics_m5']['challenger_platt']['pr_auc']} "
        f"m4_ece_raw={na['metrics_m4']['challenger_raw_uncalibrated']['ece_15bin']} "
        f"m4_ece_platt={na['metrics_m4']['challenger_platt']['ece_15bin']} "
        f"q0={na['conformal_m5']['q0']} q1={na['conformal_m5']['q1']} regime={na['conformal_m5']['regime']}"
    )
