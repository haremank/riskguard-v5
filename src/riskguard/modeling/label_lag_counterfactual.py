"""Post-blind read-only diagnostic: fresh-label upper bound (M0-M5 train, M6 val/Platt -> M7) vs 2-month Label-Lag.

STRICT GOVERNANCE: Does NOT touch frozen_policy_m6.json, hard_rules_v1.yaml, or m7_blind_test_result.json.
Output is saved exclusively to reports/label_lag_counterfactual.json as a read-only diagnostic comparison.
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
from riskguard.data.shared_features import extract_features_and_label
from riskguard.modeling.challenger import MonotoneLightGBMChallenger


def _metrics_no_ece(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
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
    }


def run_counterfactual(out_path: pathlib.Path | None = None) -> dict[str, Any]:
    policy_cfg = load_yaml("configs/split_policy.yaml")
    m7_rep = json.loads((REPO_ROOT / "reports" / "m7_blind_test_result.json").read_text(encoding="utf-8"))
    pq = REPO_ROOT / policy_cfg["dataset"]["path"]

    df_tr = pl.read_parquet(pq).filter(pl.col("month").is_in([0, 1, 2, 3, 4, 5]))
    df_va = pl.read_parquet(pq).filter(pl.col("month") == 6)
    df_m7 = pl.read_parquet(pq).filter(pl.col("month") == 7)

    X_tr, y_tr = extract_features_and_label(df_tr, include_protected=False)
    m_tr = df_tr.select("month").to_numpy().ravel().astype(np.int64)
    X_va, y_va = extract_features_and_label(df_va, include_protected=False)
    X_m7, y_m7 = extract_features_and_label(df_m7, include_protected=False)

    fresh_model = MonotoneLightGBMChallenger.fit(X_tr, y_tr, m_tr, X_va, y_va, use_monotone=True)
    p_fresh_m7 = fresh_model.predict_proba_batch(X_m7)
    fresh_metrics = _metrics_no_ece(y_m7, p_fresh_m7)
    lag_metrics = m7_rep["metrics_m7"]["challenger_no_age"]

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "diagnostic_post_blind_counterfactual_only": True,
        "does_not_overwrite_m7_blind_lock": True,
        "fresh_upper_bound_protocol": "M0-M5 train + M6 early-stop/Platt -> M7 (0-month label lag)",
        "delayed_2m_protocol": "M0-M3 train + M4 early-stop/Platt -> M7 (2-month M5/M6 label-lag blackout)",
        "fresh_upper_bound_m7": fresh_metrics,
        "delayed_2m_lag_m7": lag_metrics,
        "label_lag_cost_fresh_minus_delayed": {
            k: round(fresh_metrics[k] - lag_metrics[k], 6) for k in fresh_metrics
        },
        "fresh_meta": {
            "best_iteration": fresh_model.metadata["best_iteration"],
            "platt_a": fresh_model.metadata["platt_a"],
            "platt_b": fresh_model.metadata["platt_b"],
            "n_train": fresh_model.metadata["n_train"],
            "n_val_m6": fresh_model.metadata["n_val_m4"],
        },
    }
    dest = out_path or (REPO_ROOT / "reports" / "label_lag_counterfactual.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_counterfactual()
    d = rep["label_lag_cost_fresh_minus_delayed"]
    print(
        f"COUNTERFACTUAL_OK fresh_pr={rep['fresh_upper_bound_m7']['pr_auc']} "
        f"lag2m_pr={rep['delayed_2m_lag_m7']['pr_auc']} "
        f"delta_pr={d['pr_auc']} delta_roc={d['roc_auc']} delta_r1={d['recall_at_1pct_fpr']}"
    )
