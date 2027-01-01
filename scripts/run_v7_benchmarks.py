#!/usr/bin/env python3
"""Real-data v7.0 benchmarks: Dollar-Budget Adaptive CRC, 1-hop entity graph, drift-pruned IEEE-CIS & Cross-Fit DR-OPE.

ZERO touch on locked `reports/m7_blind_test_result.json`!
"""
from __future__ import annotations

import json
import math
import time
from datetime import UTC, datetime
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from riskguard.causal.dr_policy_eval import run_cross_fitted_dr_ope
from riskguard.config import REPO_ROOT
from riskguard.data.shared_features import extract_features_and_label
from riskguard.modeling.challenger import MonotoneLightGBMChallenger
from riskguard.modeling.competition_upgrades import (
    _causal_multi_window_stats,
    _fit_temp_platt,
    _norm_id_series,
    _sigmoid,
    screen_feature_time_consistency,
)
from riskguard.modeling.dollar_crc import (
    evaluate_dollar_crc,
    fit_dollar_crc_threshold,
    simulate_censored_delayed_aci,
)
from riskguard.modeling.online_state_and_graph import build_bounded_1hop_entity_features


def _metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    fpr, tpr, _ = roc_curve(y, p)
    ks = float(np.max(np.abs(tpr - fpr)))
    r1 = float(np.max(tpr[fpr <= 0.01])) if np.any(fpr <= 0.01) else 0.0
    r5 = float(np.max(tpr[fpr <= 0.05])) if np.any(fpr <= 0.05) else 0.0
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 6),
        "pr_auc": round(float(average_precision_score(y, p)), 6),
        "ks": round(ks, 6),
        "r_at_1pct_fpr": round(r1, 6),
        "r_at_5pct_fpr": round(r5, 6),
    }


def bench_ulb_dollar_crc() -> dict[str, Any]:
    df = pl.read_parquet(REPO_ROOT / "data" / "ulb" / "creditcard.parquet").sort("Time")
    n = df.height
    b1, b2, b3, b4 = int(0.55 * n), int(0.70 * n), int(0.80 * n), int(0.90 * n)
    t_vals = df["Time"].cast(pl.Float64).to_numpy()
    emb = 3600.0
    feat_cols = [c for c in df.columns if c not in ("Class", "Time")]
    X = df.select(feat_cols).to_numpy().astype(np.float64)
    y = df["Class"].cast(pl.Int64).to_numpy()
    amt = df["Amount"].cast(pl.Float64).to_numpy()

    tr = np.arange(n) < b1
    va = (t_vals > t_vals[b1 - 1] + emb) & (t_vals <= t_vals[b2 - 1])
    ca = (t_vals > t_vals[b2 - 1] + emb) & (t_vals <= t_vals[b3 - 1])
    sb = (t_vals > t_vals[b3 - 1] + emb) & (t_vals <= t_vals[b4 - 1])
    bl = t_vals > t_vals[b4 - 1] + emb

    dtr = lgb.Dataset(X[tr], label=y[tr])
    dva = lgb.Dataset(X[va], label=y[va], reference=dtr)
    booster = lgb.train(
        {
            "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.03,
            "num_leaves": 31, "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1,
            "colsample_bytree": 0.8, "seed": 42, "deterministic": True, "force_row_wise": True, "verbose": -1,
        },
        dtr, num_boost_round=500, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    a_p, b_p, _ = _fit_temp_platt(booster.predict(X[va], raw_score=True, num_iteration=booster.best_iteration), y[va])
    p_ca = _sigmoid(a_p * booster.predict(X[ca], raw_score=True, num_iteration=booster.best_iteration) + b_p)
    p_sb = _sigmoid(a_p * booster.predict(X[sb], raw_score=True, num_iteration=booster.best_iteration) + b_p)
    p_bl = _sigmoid(a_p * booster.predict(X[bl], raw_score=True, num_iteration=booster.best_iteration) + b_p)

    crc_10 = fit_dollar_crc_threshold(y[ca], p_ca, amt[ca], budget_alpha=0.10, min_positives=5)
    crc_20 = fit_dollar_crc_threshold(y[ca], p_ca, amt[ca], budget_alpha=0.20, min_positives=5)
    aci_sim = simulate_censored_delayed_aci(
        y[sb | bl], np.concatenate([p_sb, p_bl]), np.concatenate([amt[sb], amt[bl]]),
        init_y_cal=y[ca], init_p_cal=p_ca, init_amt_cal=amt[ca],
        budget_alpha=0.15, n_batches=6, mean_lag_batches=1.5,
    )
    return {
        "n_rows": n,
        "cal_n_pos": int(y[ca].sum()),
        "blind_oot_n_pos": int(y[bl].sum()),
        "blind_oot_metrics": _metrics(y[bl], p_bl),
        "dollar_crc_alpha_010_blind": evaluate_dollar_crc(y[bl], p_bl, amt[bl], crc_10),
        "dollar_crc_alpha_020_blind": evaluate_dollar_crc(y[bl], p_bl, amt[bl], crc_20),
        "censored_delayed_aci_sb_bl": {
            "budget_alpha": aci_sim["budget_alpha"],
            "overall_dollar_leakage_rate": aci_sim["overall_dollar_leakage_rate"],
            "overall_auto_approve_rate": aci_sim["overall_auto_approve_rate"],
            "overall_budget_satisfied": aci_sim["overall_budget_satisfied"],
            "censored_fraud_events_unobserved": aci_sim["censored_fraud_events_unobserved"],
            "final_alpha_t": aci_sim["final_alpha_t"],
        },
    }


def bench_ieee_v7_drift_pruned_and_1hop() -> dict[str, Any]:
    t0 = time.perf_counter()
    pdf = pl.read_parquet(REPO_ROOT / "data" / "ieee" / "ieee_full_434.parquet").to_pandas()
    pdf = pdf.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    y_all = pdf["isFraud"].to_numpy(dtype=np.int64)
    tx_dt = pd.to_numeric(pdf["TransactionDT"], errors="coerce").to_numpy(dtype=np.float64)
    day = tx_dt / 86400.0
    months = np.clip(np.floor(day / 30.4375).astype(np.int64), 0, 5)
    amt = pd.to_numeric(pdf["TransactionAmt"], errors="coerce").to_numpy(dtype=np.float64)

    tr_mask = months <= 2
    va_mask = months == 3
    cal_mask = months == 4
    oot_mask = months == 5

    drop_roles = {"TransactionID", "isFraud", "TransactionDT"}
    cat_cols = [c for c in pdf.columns if c not in drop_roles and str(pdf[c].dtype) in ("object", "string", "category")]
    num_cols = [c for c in pdf.columns if c not in drop_roles and c not in cat_cols]

    eng: dict[str, np.ndarray] = {}
    eng["tx_hour"] = np.floor((tx_dt % 86400.0) / 3600.0)
    eng["tx_dow"] = np.floor(day) % 7.0
    eng["amt_log"] = np.log1p(np.maximum(amt, 0.0))
    eng["amt_cents"] = np.where(np.isnan(amt), np.nan, np.round(amt - np.floor(amt), 4))
    eng["amt_is_whole"] = np.where(np.isnan(amt), 0.0, (np.abs(amt - np.round(amt)) < 1e-6).astype(np.float64))

    c1 = _norm_id_series(pdf["card1"])
    c2 = _norm_id_series(pdf["card2"])
    a1 = _norm_id_series(pdf["addr1"])
    pem = _norm_id_series(pdf["P_emaildomain"])
    d1 = pd.to_numeric(pdf["D1"], errors="coerce").to_numpy(dtype=np.float64)
    d10 = pd.to_numeric(pdf["D10"], errors="coerce").to_numpy(dtype=np.float64)

    for dcol in ("D1", "D2", "D3", "D4", "D10", "D15"):
        if dcol in pdf.columns:
            dv = pd.to_numeric(pdf[dcol], errors="coerce").to_numpy(dtype=np.float64)
            eng[f"{dcol}_anchor_day"] = np.where(np.isfinite(dv) & (dv >= 0), day - dv, np.nan)

    uid1 = [f"{x}_{y}_{math.floor(d - z)}" if (x and y and math.isfinite(d) and math.isfinite(z) and z >= 0) else "" for x, y, d, z in zip(c1, a1, day, d1)]
    uid2 = [f"{x}_{y}_{p}_{math.floor(d - z)}" if (x and y and p and math.isfinite(d) and math.isfinite(z) and z >= 0) else "" for x, y, p, d, z in zip(c1, a1, pem, day, d1)]
    uid3 = [f"{x}_{y}_{math.floor(d - z)}" if (x and y and math.isfinite(d) and math.isfinite(z) and z >= 0) else "" for x, y, d, z in zip(c1, a1, day, d10)]
    uid4 = [f"{x}_{y}" if (x and y) else "" for x, y in zip(c1, c2)]

    # Fixed v7 causal multi-window stats (1st tx NOW appended!)
    for prefix, keys in (("uid1", uid1), ("uid2", uid2), ("uid3", uid3), ("card1", c1)):
        eng.update(_causal_multi_window_stats(tx_dt, keys, amt, prefix=prefix))

    # Bounded 1-hop shared entity degree features (train-only, max_degree=500)
    t_g0 = time.perf_counter()
    hop1_df = build_bounded_1hop_entity_features(pdf, train_mask=tr_mask, max_degree=500)
    hop1_sec = round(time.perf_counter() - t_g0, 2)
    for col in hop1_df.columns:
        eng[col] = hop1_df[col].to_numpy(dtype=np.float64)

    tr_n = max(int(tr_mask.sum()), 1)
    g_amt_mean = float(np.nanmean(amt[tr_mask]))
    g_amt_std = max(float(np.nanstd(amt[tr_mask])), 1.0)
    for gname, gkeys in (("card1", c1), ("card2", c2), ("addr1", a1), ("pem", pem), ("uid1", uid1), ("uid2", uid2), ("uid3", uid3), ("uid4", uid4)):
        s_all = pd.Series(gkeys)
        s_tr = s_all.iloc[np.where(tr_mask)[0]]
        vc = s_tr[s_tr != ""].value_counts()
        fmap = (vc / tr_n).to_dict()
        eng[f"{gname}_fe"] = np.array([fmap.get(k, 0.0) if k else np.nan for k in gkeys], dtype=np.float64)
        grp_df = pd.DataFrame({"k": s_tr.to_numpy(), "a": amt[tr_mask]})
        grp_df = grp_df[grp_df["k"] != ""]
        agg = grp_df.groupby("k")["a"].agg(["count", "mean", "std"])
        sm = ((agg["count"] * agg["mean"] + 5.0 * g_amt_mean) / (agg["count"] + 5.0)).to_dict()
        sd = agg["std"].fillna(g_amt_std).clip(lower=1.0).to_dict()
        mu_arr = np.array([sm.get(k, g_amt_mean) if k else np.nan for k in gkeys], dtype=np.float64)
        sd_arr = np.array([sd.get(k, g_amt_std) if k else np.nan for k in gkeys], dtype=np.float64)
        eng[f"{gname}_amt_ratio_tr"] = amt / np.maximum(mu_arr, 1.0)
        eng[f"{gname}_amt_z_tr"] = (amt - mu_arr) / np.maximum(sd_arr, 1.0)

    feat_names: list[str] = []
    cols_list: list[np.ndarray] = []
    for c in num_cols:
        arr = pd.to_numeric(pdf[c], errors="coerce").to_numpy(dtype=np.float32)
        arr[~np.isfinite(arr)] = np.nan
        feat_names.append(c)
        cols_list.append(arr)
    for k, arr in eng.items():
        a32 = np.asarray(arr, dtype=np.float32)
        a32[~np.isfinite(a32)] = np.nan
        feat_names.append(k)
        cols_list.append(a32)
    for c in cat_cols:
        tr_s = pdf[c].iloc[np.where(tr_mask)[0]].astype(object).where(pdf[c].iloc[np.where(tr_mask)[0]].notna(), "__MISSING__").astype(str)
        uniq = sorted(set(tr_s.tolist()))
        cmap = {v: float(i) for i, v in enumerate(uniq)}
        all_s = pdf[c].astype(object).where(pdf[c].notna(), "__MISSING__").astype(str).tolist()
        feat_names.append(c)
        cols_list.append(np.array([cmap.get(v, -1.0) for v in all_s], dtype=np.float32))

    X_all = np.column_stack(cols_list)
    del cols_list, eng, pdf, hop1_df

    # Train-internal adversarial drift screening (ZERO val/cal/oot peeking!)
    dropped_drift = screen_feature_time_consistency(X_all[tr_mask], months[tr_mask], feat_names, max_single_feature_auc=0.80)
    keep_idx = [i for i, f in enumerate(feat_names) if f not in set(dropped_drift)]
    kept_names = [feat_names[i] for i in keep_idx]
    X_k = X_all[:, keep_idx]
    del X_all

    X_tr, y_tr = X_k[tr_mask], y_all[tr_mask]
    X_va, y_va = X_k[va_mask], y_all[va_mask]
    X_ca, y_ca = X_k[cal_mask], y_all[cal_mask]
    X_oot, y_oot = X_k[oot_mask], y_all[oot_mask]
    del X_k

    dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=kept_names)
    dva = lgb.Dataset(X_va, label=y_va, reference=dtr)

    b1 = lgb.train(
        {
            "objective": "binary", "metric": "auc", "learning_rate": 0.03,
            "num_leaves": 127, "max_depth": 10, "min_child_samples": 120,
            "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.4,
            "reg_alpha": 2.0, "reg_lambda": 10.0,
            "seed": 42, "deterministic": True, "force_row_wise": True, "verbose": -1, "n_jobs": 8,
        },
        dtr, num_boost_round=1600, valid_sets=[dva], callbacks=[lgb.early_stopping(70, verbose=False)],
    )
    a1, b1_p, p_va = _fit_temp_platt(b1.predict(X_va, raw_score=True, num_iteration=b1.best_iteration), y_va)
    p_ca = _sigmoid(a1 * b1.predict(X_ca, raw_score=True, num_iteration=b1.best_iteration) + b1_p)
    p_oot = _sigmoid(a1 * b1.predict(X_oot, raw_score=True, num_iteration=b1.best_iteration) + b1_p)

    m3 = float(roc_auc_score(y_va, p_va))
    m4 = float(roc_auc_score(y_ca, p_ca))
    m5 = float(roc_auc_score(y_oot, p_oot))
    slope_m3_m5 = round(m5 - m3, 6)

    k2 = max(1, math.floor(0.02 * len(y_oot)))
    top_idx = np.argsort(-p_oot)[:k2]
    prec2 = float(y_oot[top_idx].mean())

    crc_10 = fit_dollar_crc_threshold(y_ca, p_ca, amt[cal_mask], budget_alpha=0.10, min_positives=20)
    crc_20 = fit_dollar_crc_threshold(y_ca, p_ca, amt[cal_mask], budget_alpha=0.20, min_positives=20)
    aci_sim = simulate_censored_delayed_aci(
        y_oot, p_oot, amt[oot_mask],
        init_y_cal=y_ca, init_p_cal=p_ca, init_amt_cal=amt[cal_mask],
        budget_alpha=0.15, n_batches=8, mean_lag_batches=1.5,
    )

    return {
        "n_rows": len(y_all),
        "n_features_before_prune": len(feat_names),
        "n_features_after_prune": len(kept_names),
        "dropped_drift_features": dropped_drift,
        "hop1_build_sec": hop1_sec,
        "best_iteration": int(b1.best_iteration),
        "oot_m5_metrics": _metrics(y_oot, p_oot),
        "top_2pct": {
            "precision_at_k": round(prec2, 6),
            "alerts_per_fraud": round(1.0 / prec2, 2) if prec2 > 0 else None,
        },
        "gini_stability_m3_m5": {
            "m3_roc": round(m3, 6),
            "m4_roc": round(m4, 6),
            "m5_roc": round(m5, 6),
            "m5_minus_m3": slope_m3_m5,
        },
        "dollar_crc_alpha_010_m5": evaluate_dollar_crc(y_oot, p_oot, amt[oot_mask], crc_10),
        "dollar_crc_alpha_020_m5": evaluate_dollar_crc(y_oot, p_oot, amt[oot_mask], crc_20),
        "censored_delayed_aci_m5": {
            "budget_alpha": aci_sim["budget_alpha"],
            "overall_dollar_leakage_rate": aci_sim["overall_dollar_leakage_rate"],
            "overall_auto_approve_rate": aci_sim["overall_auto_approve_rate"],
            "overall_budget_satisfied": aci_sim["overall_budget_satisfied"],
            "censored_fraud_events_unobserved": aci_sim["censored_fraud_events_unobserved"],
            "final_alpha_t": aci_sim["final_alpha_t"],
        },
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }


def bench_baf_m6_cross_fitted_drope() -> dict[str, Any]:
    fp = json.loads((REPO_ROOT / "reports" / "frozen_policy_m6_v2.json").read_text(encoding="utf-8"))
    chall = MonotoneLightGBMChallenger.load(REPO_ROOT / fp["challenger_dir"])
    # STRICTLY Month 6 sandbox ONLY — NEVER touch M7!
    df_m6 = pl.scan_parquet(REPO_ROOT / "data" / "Base.parquet").filter(pl.col("month") == 6).collect()
    X_m6, y_m6 = extract_features_and_label(df_m6, include_protected=False)
    p_m6 = chall.predict_proba_batch(X_m6)
    uncensored = run_cross_fitted_dr_ope(p_m6, y_m6, n_folds=5, censor_rejected=False, seed=2027)
    censored = run_cross_fitted_dr_ope(p_m6, y_m6, n_folds=5, censor_rejected=True, seed=2027)
    return {"data_split": "BAF_M6_SANDBOX_ONLY", "uncensored": uncensored, "censored_40pct": censored}


def main() -> int:
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "version": "v7.0",
        "m7_touched": False,
    }
    print("[1/3] Running BAF M6 cross-fitted DR-OPE...", flush=True)
    report["baf_m6_cross_fitted_drope"] = bench_baf_m6_cross_fitted_drope()
    print("[2/3] Running ULB Dollar-Budget Adaptive CRC...", flush=True)
    report["ulb_dollar_crc"] = bench_ulb_dollar_crc()
    print("[3/3] Running IEEE-CIS v7 (fixed 1st-tx window + drift prune + 1-hop graph + Dollar-CRC)...", flush=True)
    report["ieee_cis_v7"] = bench_ieee_v7_drift_pruned_and_1hop()

    out = REPO_ROOT / "reports" / "v7_upgrades_benchmarks.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"DONE -> {out}", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
