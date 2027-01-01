"""End-to-end zero-leakage IEEE-CIS Transaction Fraud pipeline reusing RiskGuard core components.

Temporal split (strictly causal, zero train/test concat):
- Months 0-2: train (fit EntityStatsEncoder + LightGBM)
- Month 3:    validation (early stopping + 2-param Platt calibration)
- Month 4:    calibration (Mondrian CP q0, q1)
- Month 5:    blind OOT evaluation + GoRules ZenEngine (MIT) rule overlay + Gini Stability
"""
from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from riskguard.config import REPO_ROOT, load_yaml
from riskguard.gateway.zen_rules import ZenRuleEngineAdapter
from riskguard.modeling.challenger import _make_platt_logreg
from riskguard.modeling.mondrian_cp import (
    evaluate_conformal_coverage,
    fit_mondrian_quantiles,
    mondrian_predict_sets_batch,
)
from riskguard.modeling.stability_metrics import compute_gini_stability
from riskguard.modeling.train_stage1 import compute_ece
from riskguard.scenarios.ieee_cis.features import (
    EntityStatsEncoder,
    add_base_time_and_uid_features,
    compute_causal_uid_velocity,
    load_or_build_ieee_parquet,
)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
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
        "ece_15bin": round(compute_ece(y, p), 6),
    }


def run_ieee_pipeline() -> dict[str, Any]:
    ieee_dir = REPO_ROOT / "data" / "ieee"
    pq_path = ieee_dir / "ieee_joined.parquet"
    df_pl = load_or_build_ieee_parquet(str(ieee_dir), str(pq_path))
    pdf = df_pl.to_pandas()
    pdf = add_base_time_and_uid_features(pdf)
    pdf = compute_causal_uid_velocity(pdf)

    months = pdf["dt_month"].to_numpy(dtype=np.int64)
    y_all = pdf["isFraud"].to_numpy(dtype=np.int64)

    tr_mask = months <= 2
    va_mask = months == 3
    cal_mask = months == 4
    oot_mask = months == 5

    # STRICT ZERO LEAKAGE: EntityStatsEncoder fits ONLY on months 0-2!
    enc = EntityStatsEncoder.fit(pdf.loc[tr_mask])
    X_tr = enc.transform(pdf.loc[tr_mask])
    X_va = enc.transform(pdf.loc[va_mask])
    X_cal = enc.transform(pdf.loc[cal_mask])
    X_oot = enc.transform(pdf.loc[oot_mask])
    y_tr, y_va, y_cal, y_oot = y_all[tr_mask], y_all[va_mask], y_all[cal_mask], y_all[oot_mask]

    spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    dtrain = lgb.Dataset(X_tr.to_numpy(dtype=np.float64), label=y_tr, feature_name=list(X_tr.columns))
    dval = lgb.Dataset(X_va.to_numpy(dtype=np.float64), label=y_va, reference=dtrain)

    booster = lgb.train(
        {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": 0.04,
            "num_leaves": 63,
            "min_child_samples": 100,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.7,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "scale_pos_weight": spw,
            "seed": 42,
            "deterministic": True,
            "force_row_wise": True,
            "verbose": -1,
            "n_jobs": 4,
        },
        dtrain,
        num_boost_round=1000,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    best_it = booster.best_iteration
    z_va = booster.predict(X_va.to_numpy(dtype=np.float64), raw_score=True, num_iteration=best_it)
    z_cal = booster.predict(X_cal.to_numpy(dtype=np.float64), raw_score=True, num_iteration=best_it)
    z_oot = booster.predict(X_oot.to_numpy(dtype=np.float64), raw_score=True, num_iteration=best_it)

    # Platt calibration on Month 3 validation only
    platt = _make_platt_logreg()
    platt.fit(z_va.reshape(-1, 1), y_va)
    pa, pb = float(platt.coef_[0][0]), float(platt.intercept_[0])
    p_va = _sigmoid(pa * z_va + pb)
    p_cal = _sigmoid(pa * z_cal + pb)
    p_oot = _sigmoid(pa * z_oot + pb)

    # Mondrian CP on Month 4
    mq = fit_mondrian_quantiles(y_cal, p_cal, alpha_0=0.05, alpha_1=0.10, min_positives=200)
    csets_oot = mondrian_predict_sets_batch(p_oot, mq.q0, mq.q1)
    cp_cov_oot = evaluate_conformal_coverage(y_oot, csets_oot)

    # Top-2% alerts per fraud caught
    k_n = max(1, math.floor(0.02 * len(y_oot)))
    top_idx = np.argsort(-p_oot)[:k_n]
    prec_k = float(y_oot[top_idx].mean())

    # Home Credit 2024 Gini Stability over months 3, 4, 5
    eval_periods = np.concatenate([np.full(len(y_va), 3), np.full(len(y_cal), 4), np.full(len(y_oot), 5)])
    eval_y = np.concatenate([y_va, y_cal, y_oot])
    eval_p = np.concatenate([p_va, p_cal, p_oot])
    gini_stab = compute_gini_stability(eval_periods, eval_y, eval_p)

    # Verify GoRules ZenEngine (MIT) executes transaction rules cleanly on a 500-row sample of OOT
    zen_rules = load_yaml("configs/ieee_hard_rules_v1.yaml")
    adapter = ZenRuleEngineAdapter(zen_rules)
    sample_n = min(500, len(X_oot))
    sample_df = X_oot.iloc[:sample_n][["uid_tx_cnt_1h", "TransactionAmt", "amt_to_uid_mean"]]
    zen_hits = 0
    for rec in sample_df.to_dict(orient="records"):
        if adapter.evaluate(rec):
            zen_hits += 1

    # Save booster artifact for serving
    art_dir = REPO_ROOT / "reports" / "artifacts" / "ieee_cis"
    art_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(art_dir / "lgbm_booster.txt"))

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "scenario": "ieee_cis_transaction_fraud",
        "zero_leakage_note": "Strictly causal TransactionDT split (M0-M2 train / M3 Platt / M4 Mondrian CP / M5 OOT); NO train/test concat.",
        "n_total_rows": len(pdf),
        "n_features": len(X_tr.columns),
        "splits": {
            "train_m0_m2": {"n": int(tr_mask.sum()), "fraud_rate": round(float(y_tr.mean()), 5)},
            "val_m3": {"n": int(va_mask.sum()), "fraud_rate": round(float(y_va.mean()), 5)},
            "cal_m4": {"n": int(cal_mask.sum()), "fraud_rate": round(float(y_cal.mean()), 5)},
            "oot_m5": {"n": int(oot_mask.sum()), "fraud_rate": round(float(y_oot.mean()), 5)},
        },
        "model_meta": {
            "best_iteration": int(best_it),
            "scale_pos_weight": round(spw, 4),
            "platt_a": round(pa, 6),
            "platt_b": round(pb, 6),
        },
        "metrics_val_m3": _metrics(y_va, p_va),
        "metrics_oot_m5": _metrics(y_oot, p_oot),
        "top_2pct_oot_m5": {
            "k": k_n,
            "precision_at_k": round(prec_k, 6),
            "recall_at_k": round(float(y_oot[top_idx].sum() / max(y_oot.sum(), 1)), 6),
            "alerts_per_fraud_caught": round(1.0 / prec_k, 2) if prec_k > 0 else None,
        },
        "mondrian_cp_oot_m5": {
            "q0": round(mq.q0, 6),
            "q1": round(mq.q1, 6),
            **{k: round(v, 6) for k, v in cp_cov_oot.items()},
        },
        "gini_stability_m3_m5": gini_stab,
        "zen_engine_rule_sample_check": {
            "engine": "gorules/zen (MIT)",
            "sample_n": sample_n,
            "n_rows_hit_any_rule": zen_hits,
        },
    }
    out_path = REPO_ROOT / "reports" / "ieee_cis_stage2_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_ieee_pipeline()
    m = rep["metrics_oot_m5"]
    cp = rep["mondrian_cp_oot_m5"]
    print(
        f"IEEE_OK n={rep['n_total_rows']} feats={rep['n_features']} "
        f"oot_roc={m['roc_auc']} oot_pr={m['pr_auc']} oot_ks={m['ks']} "
        f"oot_ece={m['ece_15bin']} r1={m['recall_at_1pct_fpr']} "
        f"mond_c1={cp['class1_coverage']} gini_stab={rep['gini_stability_m3_m5']['gini_stability']} "
        f"zen_hits={rep['zen_engine_rule_sample_check']['n_rows_hit_any_rule']}"
    )
