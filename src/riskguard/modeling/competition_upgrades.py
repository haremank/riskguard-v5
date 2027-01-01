"""Strictly zero-leakage Kaggle Grandmaster-inspired optimization experiments (GMSC, ULB, IEEE-CIS 434-col).

Hard invariants:
- ZERO train+test concat for frequency encoding or group aggregations.
- ZERO test-set / blind-holdout post-processing or blend-weight tuning.
- Locked artifact reports/m7_blind_test_result.json is NEVER touched.
- Protected attribute `age` stays excluded on GMSC.
"""
from __future__ import annotations

import json
import math
import pathlib
import time
from collections import deque
from datetime import UTC, datetime
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, RobustScaler

from riskguard.config import REPO_ROOT
from riskguard.data.manifest import SchemaRegistry
from riskguard.data.splitter import split_by_manifest
from riskguard.modeling.mondrian_cp import (
    evaluate_conformal_coverage,
    fit_mondrian_quantiles,
    mondrian_predict_sets_batch,
)
from riskguard.modeling.stability_metrics import compute_gini_stability
from riskguard.modeling.train_stage1 import compute_ece


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    fpr, tpr, _ = roc_curve(y, p)
    ks = float(np.max(np.abs(tpr - fpr)))
    r1 = float(np.max(tpr[fpr <= 0.01])) if np.any(fpr <= 0.01) else 0.0
    r5 = float(np.max(tpr[fpr <= 0.05])) if np.any(fpr <= 0.05) else 0.0
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 6),
        "pr_auc": round(float(average_precision_score(y, p)), 6),
        "ks": round(ks, 6),
        "recall_at_1pct_fpr": round(r1, 6),
        "recall_at_5pct_fpr": round(r5, 6),
        "ece_15bin": round(compute_ece(y, p), 6),
    }


def _cost_grid(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    pos_n = max(int((y == 1).sum()), 1)
    neg_n = max(int((y == 0).sum()), 1)
    for r in (10.0, 20.0, 50.0):
        tau = 1.0 / (1.0 + r)
        pred = p >= tau
        fn = float(np.sum(~pred & (y == 1)))
        fp = float(np.sum(pred & (y == 0)))
        out[f"r_{int(r)}"] = {
            "tau": round(tau, 6),
            "recall": round(float(np.sum(pred & (y == 1)) / pos_n), 6),
            "fpr": round(float(np.sum(pred & (y == 0)) / neg_n), 6),
            "norm_cost_per_row": round((r * fn + fp) / max(len(y), 1), 6),
        }
    return out


def _fit_temp_platt(z_val: np.ndarray, y_val: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Scale-safe 2-param Platt calibration on raw logits (prevents slope collapse on extreme spw!)."""
    z = np.asarray(z_val, dtype=np.float64)
    med = float(np.median(z))
    iqr = float(np.percentile(z, 75) - np.percentile(z, 25))
    scale = max(iqr, float(np.std(z)), 1e-3)
    zs = (z - med) / scale
    lr = LogisticRegression(C=10.0, solver="lbfgs", max_iter=1000)
    lr.fit(zs.reshape(-1, 1), y_val)
    a_s = float(lr.coef_[0][0])
    b_s = float(lr.intercept_[0])
    # Convert back to original logit space: a_s*(z-med)/scale + b_s
    a = a_s / scale
    b = b_s - a_s * med / scale
    return a, b, _sigmoid(a * z + b)


def _optimize_simplex_blend(preds_val: list[np.ndarray], y_val: np.ndarray) -> np.ndarray:
    """Find non-negative simplex weights maximizing ROC-AUC proxy (log-loss on logit blend) on VAL ONLY."""
    k = len(preds_val)
    logits = np.column_stack([_logit(p) for p in preds_val])

    def loss(w_raw: np.ndarray) -> float:
        ew = np.exp(w_raw - np.max(w_raw))
        w = ew / np.sum(ew)
        z = logits @ w
        # numerically stable binary cross entropy
        return float(np.mean(np.logaddexp(0.0, z) - y_val * z))

    res = minimize(loss, np.zeros(k), method="BFGS")
    ew = np.exp(res.x - np.max(res.x))
    return ew / np.sum(ew)


# ---------------------------------------------------------------------------
# Experiment A: GMSC (sentinels 96/98, missing-income DebtRatio split, ratios, 4-model blend)
# ---------------------------------------------------------------------------
def _engineer_gmsc(df_pl: pl.DataFrame) -> pd.DataFrame:
    cols = [c for c in df_pl.columns if c not in ("", "SeriousDlqin2yrs", "age") and not c.startswith("Unnamed:")]
    pdf = df_pl.select(cols).to_pandas()
    out: dict[str, np.ndarray] = {}

    rev = pd.to_numeric(pdf["RevolvingUtilizationOfUnsecuredLines"], errors="coerce").to_numpy(dtype=np.float64)
    dr = pd.to_numeric(pdf["DebtRatio"], errors="coerce").to_numpy(dtype=np.float64)
    inc = pd.to_numeric(pdf["MonthlyIncome"], errors="coerce").to_numpy(dtype=np.float64)
    open_l = pd.to_numeric(pdf["NumberOfOpenCreditLinesAndLoans"], errors="coerce").to_numpy(dtype=np.float64)
    re_l = pd.to_numeric(pdf["NumberRealEstateLoansOrLines"], errors="coerce").to_numpy(dtype=np.float64)
    deps = pd.to_numeric(pdf["NumberOfDependents"], errors="coerce").to_numpy(dtype=np.float64)

    d30 = pd.to_numeric(pdf["NumberOfTime30-59DaysPastDueNotWorse"], errors="coerce").to_numpy(dtype=np.float64)
    d60 = pd.to_numeric(pdf["NumberOfTime60-89DaysPastDueNotWorse"], errors="coerce").to_numpy(dtype=np.float64)
    d90 = pd.to_numeric(pdf["NumberOfTimes90DaysLate"], errors="coerce").to_numpy(dtype=np.float64)

    # Famous GMSC sentinel codes 96 & 98 (NOT actual 96/98 delinquencies!)
    s_mask = np.isin(d30, [96.0, 98.0]) | np.isin(d60, [96.0, 98.0]) | np.isin(d90, [96.0, 98.0])
    d30_c = np.where(np.isin(d30, [96.0, 98.0]), np.nan, d30)
    d60_c = np.where(np.isin(d60, [96.0, 98.0]), np.nan, d60)
    d90_c = np.where(np.isin(d90, [96.0, 98.0]), np.nan, d90)

    out["rev_util_raw"] = rev
    out["rev_util_clip2"] = np.clip(rev, 0.0, 2.0)
    out["rev_util_log"] = np.log1p(np.maximum(rev, 0.0))
    out["rev_util_gt1"] = (rev > 1.0).astype(np.float64)

    inc_miss = np.isnan(inc) | (inc <= 0.0)
    out["income_is_missing"] = inc_miss.astype(np.float64)
    out["deps_is_missing"] = np.isnan(deps).astype(np.float64)
    out["monthly_income_log"] = np.where(inc_miss, np.nan, np.log1p(np.maximum(inc, 0.0)))
    out["debt_ratio_raw"] = dr
    out["debt_ratio_log"] = np.log1p(np.maximum(dr, 0.0))
    # When MonthlyIncome is missing, GMSC DebtRatio actually stores absolute monthly debt!
    out["true_debt_ratio"] = np.where(inc_miss, np.nan, np.clip(dr, 0.0, 10.0))
    out["abs_debt_when_no_inc"] = np.where(inc_miss, np.log1p(np.maximum(dr, 0.0)), np.nan)
    est_debt = np.where(inc_miss, np.nan, dr * inc)
    out["est_monthly_debt_log"] = np.where(np.isnan(est_debt), np.nan, np.log1p(np.maximum(est_debt, 0.0)))
    out["net_disposable_log"] = np.where(
        np.isnan(est_debt), np.nan, np.sign(inc - est_debt) * np.log1p(np.abs(inc - est_debt))
    )
    out["income_per_dep"] = np.where(inc_miss, np.nan, inc / (np.nan_to_num(deps, nan=0.0) + 1.0))

    out["open_lines"] = open_l
    out["re_loans"] = re_l
    out["non_re_loans"] = open_l - re_l
    out["re_share"] = re_l / np.maximum(open_l, 1.0)
    out["deps"] = deps

    out["dpd_sentinel_96_98"] = s_mask.astype(np.float64)
    out["d30_clean"] = d30_c
    out["d60_clean"] = d60_c
    out["d90_clean"] = d90_c
    d30_z = np.nan_to_num(d30_c, nan=0.0)
    d60_z = np.nan_to_num(d60_c, nan=0.0)
    d90_z = np.nan_to_num(d90_c, nan=0.0)
    out["total_dpd"] = d30_z + d60_z + d90_z
    out["weighted_dpd"] = d30_z + 2.0 * d60_z + 4.0 * d90_z
    out["any_dpd"] = (out["total_dpd"] > 0).astype(np.float64)
    out["any_90plus"] = (d90_z > 0).astype(np.float64)
    out["severe_dpd_share"] = d90_z / np.maximum(out["total_dpd"], 1.0)
    out["dpd_per_line"] = out["total_dpd"] / np.maximum(open_l, 1.0)
    out["rev_x_dpd"] = np.nan_to_num(out["rev_util_clip2"], nan=0.0) * (1.0 + out["weighted_dpd"])
    return pd.DataFrame(out)


def run_gmsc_upgrade() -> dict[str, Any]:
    t0 = time.perf_counter()
    reg = SchemaRegistry()
    m = reg.get("gmsc")
    df = pl.read_parquet(REPO_ROOT / "data" / "gmsc" / "cs-training.parquet")
    sp = split_by_manifest(df, m, unlock_blind=True, seed=42)

    X_tr = _engineer_gmsc(sp.train)
    X_va = _engineer_gmsc(sp.val)
    X_ca = _engineer_gmsc(sp.cal)
    assert sp.blind_holdout is not None
    X_bl = _engineer_gmsc(sp.blind_holdout)

    y_tr = sp.train.select(pl.col("SeriousDlqin2yrs").cast(pl.Int64)).to_numpy().ravel()
    y_va = sp.val.select(pl.col("SeriousDlqin2yrs").cast(pl.Int64)).to_numpy().ravel()
    y_ca = sp.cal.select(pl.col("SeriousDlqin2yrs").cast(pl.Int64)).to_numpy().ravel()
    y_bl = sp.blind_holdout.select(pl.col("SeriousDlqin2yrs").cast(pl.Int64)).to_numpy().ravel()

    # 1) Unweighted LightGBM (calibrated naturally for logloss + AUC!)
    dtr = lgb.Dataset(X_tr.to_numpy(dtype=np.float64), label=y_tr)
    dva = lgb.Dataset(X_va.to_numpy(dtype=np.float64), label=y_va, reference=dtr)
    b1 = lgb.train(
        {
            "objective": "binary", "metric": "auc", "learning_rate": 0.03, "num_leaves": 31,
            "min_child_samples": 100, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.7,
            "reg_alpha": 1.0, "reg_lambda": 5.0, "seed": 42, "deterministic": True, "verbose": -1, "n_jobs": 4,
        },
        dtr, num_boost_round=1200, valid_sets=[dva], callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    p1_va = b1.predict(X_va.to_numpy(dtype=np.float64), num_iteration=b1.best_iteration)
    p1_ca = b1.predict(X_ca.to_numpy(dtype=np.float64), num_iteration=b1.best_iteration)
    p1_bl = b1.predict(X_bl.to_numpy(dtype=np.float64), num_iteration=b1.best_iteration)

    # 2) Diverse ExtraTrees-LGBM (shallow, high feature subsampling)
    b2 = lgb.train(
        {
            "objective": "binary", "metric": "auc", "learning_rate": 0.03, "num_leaves": 15,
            "extra_trees": True, "min_child_samples": 150, "subsample": 0.8, "subsample_freq": 1,
            "colsample_bytree": 0.5, "reg_alpha": 2.0, "reg_lambda": 10.0, "seed": 123, "deterministic": True,
            "verbose": -1, "n_jobs": 4,
        },
        dtr, num_boost_round=1500, valid_sets=[dva], callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    p2_va = b2.predict(X_va.to_numpy(dtype=np.float64), num_iteration=b2.best_iteration)
    p2_ca = b2.predict(X_ca.to_numpy(dtype=np.float64), num_iteration=b2.best_iteration)
    p2_bl = b2.predict(X_bl.to_numpy(dtype=np.float64), num_iteration=b2.best_iteration)

    # 3) HistGradientBoostingClassifier (different histogram split implementation)
    hgb = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.04, max_leaf_nodes=25, min_samples_leaf=100,
        l2_regularization=5.0, early_stopping=True, validation_fraction=0.1, random_state=77,
    )
    hgb.fit(X_tr.to_numpy(dtype=np.float64), y_tr)
    p3_va = hgb.predict_proba(X_va.to_numpy(dtype=np.float64))[:, 1]
    p3_ca = hgb.predict_proba(X_ca.to_numpy(dtype=np.float64))[:, 1]
    p3_bl = hgb.predict_proba(X_bl.to_numpy(dtype=np.float64))[:, 1]

    # 4) Linear LogisticRegression on Quantile-Normal features (genuine non-tree diversity!)
    lin = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("qt", QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=42)),
        ("sc", RobustScaler()),
        ("lr", LogisticRegression(C=0.2, max_iter=500)),
    ])
    lin.fit(X_tr.to_numpy(dtype=np.float64), y_tr)
    p4_va = lin.predict_proba(X_va.to_numpy(dtype=np.float64))[:, 1]
    p4_ca = lin.predict_proba(X_ca.to_numpy(dtype=np.float64))[:, 1]
    p4_bl = lin.predict_proba(X_bl.to_numpy(dtype=np.float64))[:, 1]

    # Simplex logit-blend weights fitted strictly on VAL
    w = _optimize_simplex_blend([p1_va, p2_va, p3_va, p4_va], y_va)
    p_va_ens = _sigmoid(sum(w[i] * _logit(p) for i, p in enumerate((p1_va, p2_va, p3_va, p4_va))))
    p_ca_ens = _sigmoid(sum(w[i] * _logit(p) for i, p in enumerate((p1_ca, p2_ca, p3_ca, p4_ca))))
    p_bl_ens = _sigmoid(sum(w[i] * _logit(p) for i, p in enumerate((p1_bl, p2_bl, p3_bl, p4_bl))))

    mq = fit_mondrian_quantiles(y_ca, p_ca_ens, alpha_0=0.05, alpha_1=0.10, min_positives=50)
    cp_bl = evaluate_conformal_coverage(y_bl, mondrian_predict_sets_batch(p_bl_ens, mq.q0, mq.q1))

    return {
        "dataset": "gmsc",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_features": int(X_tr.shape[1]),
        "protected_attrs_excluded": ["age"],
        "evaluation_validity": "CROSS_SECTIONAL_IID_ONLY",
        "baseline_blind_roc_auc": 0.861284,
        "baseline_blind_pr_auc": 0.380636,
        "blend_weights_val_only": {
            "lgbm": round(float(w[0]), 4),
            "lgbm_extra_trees": round(float(w[1]), 4),
            "hist_gb": round(float(w[2]), 4),
            "quantile_logreg": round(float(w[3]), 4),
        },
        "models_blind_holdout": {
            "lgbm_fe": _metrics(y_bl, p1_bl),
            "lgbm_extra_trees_fe": _metrics(y_bl, p2_bl),
            "hist_gb_fe": _metrics(y_bl, p3_bl),
            "quantile_logreg_fe": _metrics(y_bl, p4_bl),
            "ensemble_blend": _metrics(y_bl, p_bl_ens),
        },
        "val_ensemble": _metrics(y_va, p_va_ens),
        "cost_grid_blind": _cost_grid(y_bl, p_bl_ens),
        "mondrian_cp_blind": {k: round(v, 6) for k, v in cp_bl.items()},
        "delta_vs_baseline_roc": round(float(roc_auc_score(y_bl, p_bl_ens)) - 0.861284, 6),
        "delta_vs_baseline_pr": round(float(average_precision_score(y_bl, p_bl_ens)) - 0.380636, 6),
    }


# ---------------------------------------------------------------------------
# Experiment B: ULB Credit Card Fraud calibration-collapse fix (unweighted + scaled Platt + blend)
# ---------------------------------------------------------------------------
def run_ulb_upgrade() -> dict[str, Any]:
    t0 = time.perf_counter()
    reg = SchemaRegistry()
    m = reg.get("ulb_cc")
    df = pl.read_parquet(REPO_ROOT / "data" / "ulb" / "creditcard.parquet")
    sp = split_by_manifest(df, m, unlock_blind=True, seed=42)

    feat_cols = [c for c in df.columns if c not in ("Time", "Class")]

    def _prep(frame: pl.DataFrame) -> np.ndarray:
        arr = frame.select(feat_cols).to_numpy().astype(np.float64)
        amt = frame.select("Amount").to_numpy().ravel().astype(np.float64)
        return np.column_stack([arr, np.log1p(np.maximum(amt, 0.0))])

    X_tr, y_tr = _prep(sp.train), sp.train.select(pl.col("Class").cast(pl.Int64)).to_numpy().ravel()
    X_va, y_va = _prep(sp.val), sp.val.select(pl.col("Class").cast(pl.Int64)).to_numpy().ravel()
    X_ca, y_ca = _prep(sp.cal), sp.cal.select(pl.col("Class").cast(pl.Int64)).to_numpy().ravel()
    assert sp.blind_holdout is not None
    X_bl, y_bl = _prep(sp.blind_holdout), sp.blind_holdout.select(pl.col("Class").cast(pl.Int64)).to_numpy().ravel()

    # Key fix #1: UNWEIGHTED binary_logloss (eliminates extreme spw=446.55 margin blowup!)
    dtr = lgb.Dataset(X_tr, label=y_tr)
    dva = lgb.Dataset(X_va, label=y_va, reference=dtr)
    b_unw = lgb.train(
        {
            "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.03,
            "num_leaves": 15, "min_child_samples": 60, "subsample": 0.8, "subsample_freq": 1,
            "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 5.0,
            "seed": 42, "deterministic": True, "verbose": -1, "n_jobs": 4,
        },
        dtr, num_boost_round=800, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    z_va = b_unw.predict(X_va, raw_score=True, num_iteration=b_unw.best_iteration)
    z_ca = b_unw.predict(X_ca, raw_score=True, num_iteration=b_unw.best_iteration)
    z_bl = b_unw.predict(X_bl, raw_score=True, num_iteration=b_unw.best_iteration)

    # Key fix #2: scale-safe Platt calibration (compare raw vs old Platt vs scaled Platt)
    a_pl, b_pl, p1_va = _fit_temp_platt(z_va, y_va)
    p1_ca = _sigmoid(a_pl * z_ca + b_pl)
    p1_bl = _sigmoid(a_pl * z_bl + b_pl)

    # Linear L2 logistic diversity (well-calibrated on PCA V1..V28!)
    lin = Pipeline([("sc", RobustScaler()), ("lr", LogisticRegression(C=0.5, max_iter=500))])
    lin.fit(X_tr, y_tr)
    p2_va = lin.predict_proba(X_va)[:, 1]
    p2_ca = lin.predict_proba(X_ca)[:, 1]
    p2_bl = lin.predict_proba(X_bl)[:, 1]

    w = _optimize_simplex_blend([p1_va, p2_va], y_va)
    p_va_ens = _sigmoid(w[0] * _logit(p1_va) + w[1] * _logit(p2_va))
    p_ca_ens = _sigmoid(w[0] * _logit(p1_ca) + w[1] * _logit(p2_ca))
    p_bl_ens = _sigmoid(w[0] * _logit(p1_bl) + w[1] * _logit(p2_bl))

    mq = fit_mondrian_quantiles(y_ca, p_ca_ens, alpha_0=0.05, alpha_1=0.10, min_positives=20)
    cp_bl = evaluate_conformal_coverage(y_bl, mondrian_predict_sets_batch(p_bl_ens, mq.q0, mq.q1))

    return {
        "dataset": "ulb_cc",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "baseline_blind": {"roc_auc": 0.85093, "pr_auc": 0.382631, "platt_a": 3e-6, "gray_zone_rate": 0.465674, "class1_cov": 0.833333},
        "fix_notes": "Unweighted binary_logloss + scale-safe Platt + RobustScaler LogisticRegression blend (no spw=446.55 collapse).",
        "platt_params_fixed": {"platt_a": round(a_pl, 6), "platt_b": round(b_pl, 6), "best_iter": int(b_unw.best_iteration)},
        "blend_weights_val_only": {"lgbm_unweighted": round(float(w[0]), 4), "robust_logreg": round(float(w[1]), 4)},
        "models_blind_oot": {
            "lgbm_unweighted_raw": _metrics(y_bl, _sigmoid(z_bl)),
            "lgbm_unweighted_scaled_platt": _metrics(y_bl, p1_bl),
            "robust_logreg": _metrics(y_bl, p2_bl),
            "ensemble_blend": _metrics(y_bl, p_bl_ens),
        },
        "val_ensemble": _metrics(y_va, p_va_ens),
        "cost_grid_blind": _cost_grid(y_bl, p_bl_ens),
        "mondrian_cp_blind": {k: round(v, 6) for k, v in cp_bl.items()},
        "delta_vs_baseline_roc": round(float(roc_auc_score(y_bl, p_bl_ens)) - 0.85093, 6),
        "delta_vs_baseline_pr": round(float(average_precision_score(y_bl, p_bl_ens)) - 0.382631, 6),
    }


# ---------------------------------------------------------------------------
# Experiment C: IEEE-CIS Full 434-column strictly causal upgrade (NO train/test concat!)
# ---------------------------------------------------------------------------
def _norm_id_series(s: pd.Series) -> list[str]:
    out: list[str] = []
    for v in s.tolist():
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            out.append("")
            continue
        sv = str(v).strip()
        if not sv or sv.lower() == "nan":
            out.append("")
            continue
        try:
            fv = float(sv)
            if math.isfinite(fv) and fv.is_integer():
                out.append(str(int(fv)))
                continue
        except ValueError:
            pass
        out.append(sv)
    return out


def _causal_multi_window_stats(
    dts: np.ndarray, keys: list[str], amts: np.ndarray, *, prefix: str
) -> dict[str, np.ndarray]:
    """Strictly causal O(N) past-only rolling stats (1h/24h/7d counts, amt mean ratio, time_since_last)."""
    n = len(dts)
    order = np.argsort(dts, kind="mergesort")
    sdts = dts[order]
    samts = amts[order]

    cnt_1h = np.full(n, np.nan, dtype=np.float64)
    cnt_24h = np.full(n, np.nan, dtype=np.float64)
    cnt_7d = np.full(n, np.nan, dtype=np.float64)
    ts_last = np.full(n, np.nan, dtype=np.float64)
    amt_ratio_hist = np.full(n, np.nan, dtype=np.float64)
    amt_diff_last = np.full(n, np.nan, dtype=np.float64)
    cum_cnt = np.zeros(n, dtype=np.float64)

    q1_map: dict[str, deque[float]] = {}
    q24_map: dict[str, deque[float]] = {}
    q7_map: dict[str, deque[float]] = {}
    run_stats: dict[str, list[float]] = {}  # [count, sum_amt, last_t, last_amt]

    for pos in range(n):
        idx = order[pos]
        k = keys[idx]
        if not k:
            continue
        t = sdts[pos]
        a = samts[pos]
        q1 = q1_map.get(k)
        if q1 is None:
            q1 = deque()
            q24 = deque()
            q7 = deque()
            q1_map[k] = q1
            q24_map[k] = q24
            q7_map[k] = q7
            run_stats[k] = [0.0, 0.0, t, a]
            cnt_1h[pos] = 0.0
            cnt_24h[pos] = 0.0
            cnt_7d[pos] = 0.0
            cum_cnt[pos] = 0.0
            q1.append(t)
            q24.append(t)
            q7.append(t)
            run_stats[k][0] = 1.0
            run_stats[k][1] = a if math.isfinite(a) else 0.0
            continue
        q24 = q24_map[k]
        q7 = q7_map[k]
        while q1 and q1[0] < t - 3600.0:
            q1.popleft()
        while q24 and q24[0] < t - 86400.0:
            q24.popleft()
        while q7 and q7[0] < t - 604800.0:
            q7.popleft()
        st = run_stats[k]
        cnt_1h[pos] = float(len(q1))
        cnt_24h[pos] = float(len(q24))
        cnt_7d[pos] = float(len(q7))
        cum_cnt[pos] = st[0]
        ts_last[pos] = t - st[2]
        if st[0] > 0 and math.isfinite(a):
            mean_hist = st[1] / st[0]
            if mean_hist > 1e-6:
                amt_ratio_hist[pos] = a / mean_hist
            if math.isfinite(st[3]):
                amt_diff_last[pos] = a - st[3]
        q1.append(t)
        q24.append(t)
        q7.append(t)
        st[0] += 1.0
        st[1] += a if math.isfinite(a) else 0.0
        st[2] = t
        st[3] = a

    out: dict[str, np.ndarray] = {}
    for name, arr in (
        (f"{prefix}_cnt_1h", cnt_1h),
        (f"{prefix}_cnt_24h", cnt_24h),
        (f"{prefix}_cnt_7d", cnt_7d),
        (f"{prefix}_cum_cnt", cum_cnt),
        (f"{prefix}_ts_last", ts_last),
        (f"{prefix}_amt_ratio_hist", amt_ratio_hist),
        (f"{prefix}_amt_diff_last", amt_diff_last),
    ):
        inv = np.empty(n, dtype=np.float64)
        inv[order] = arr
        out[name] = inv
    return out


def build_ieee_full_434_parquet() -> pathlib.Path:
    pq = REPO_ROOT / "data" / "ieee" / "ieee_full_434.parquet"
    if pq.exists():
        return pq
    d = REPO_ROOT / "data" / "ieee"
    tx = pl.read_csv(d / "train_transaction.csv", infer_schema_length=50000, null_values=["", "NA", "null"])
    idf = pl.read_csv(d / "train_identity.csv", infer_schema_length=50000, null_values=["", "NA", "null"])
    joined = tx.join(idf, on="TransactionID", how="left")
    joined.write_parquet(pq, compression="zstd")
    return pq


def screen_feature_time_consistency(
    X_tr: np.ndarray,
    months_tr: np.ndarray,
    feature_names: list[str],
    *,
    max_single_feature_auc: float = 0.80,
) -> list[str]:
    """Train-internal adversarial drift screen (early vs late train months ONLY, zero val/test peeking).

    Drops calendar-memorizing features (e.g., D*_anchor_day) whose single-feature AUROC between early
    and late training months exceeds max_single_feature_auc.
    """
    uniq_m = sorted(np.unique(months_tr).tolist())
    if len(uniq_m) < 2:
        return []
    y_dom = (months_tr == uniq_m[-1]).astype(np.int64)
    keep_m = (months_tr == uniq_m[0]) | (months_tr == uniq_m[-1])
    y_sub = y_dom[keep_m]
    if np.unique(y_sub).size < 2:
        return []
    dropped: list[str] = []
    for j, name in enumerate(feature_names):
        col = np.asarray(X_tr[keep_m, j], dtype=np.float64)
        valid = np.isfinite(col)
        if valid.sum() < 200 or np.unique(col[valid]).size < 3:
            continue
        auc = float(roc_auc_score(y_sub[valid], col[valid]))
        sym_auc = max(auc, 1.0 - auc)
        if sym_auc > max_single_feature_auc:
            dropped.append(name)
    return dropped


def run_ieee_434_upgrade() -> dict[str, Any]:
    t0 = time.perf_counter()
    pq = build_ieee_full_434_parquet()
    df_pl = pl.read_parquet(pq)
    pdf = df_pl.to_pandas()

    dts = pd.to_numeric(pdf["TransactionDT"], errors="coerce").to_numpy(dtype=np.float64)
    day = dts / 86400.0
    months = np.clip(np.floor(day / 30.4375).astype(np.int64), 0, 5)
    y_all = pdf["isFraud"].to_numpy(dtype=np.int64)
    amt = pd.to_numeric(pdf["TransactionAmt"], errors="coerce").to_numpy(dtype=np.float64)

    # Identify categorical vs numeric columns across all 434 raw columns
    drop_raw = {"TransactionID", "isFraud", "TransactionDT"}
    cat_cols: list[str] = []
    num_cols: list[str] = []
    for c in pdf.columns:
        if c in drop_raw:
            continue
        if pdf[c].dtype == "object" or str(pdf[c].dtype) in ("string", "str", "category"):
            cat_cols.append(c)
        else:
            num_cols.append(c)

    # Stateless base engineering + ALL D-column time anchors (zero future leakage!)
    eng: dict[str, np.ndarray] = {}
    eng["tx_hour"] = np.floor((dts % 86400.0) / 3600.0)
    eng["tx_dow"] = np.floor(day) % 7.0
    eng["amt_log"] = np.log1p(np.maximum(amt, 0.0))
    eng["amt_cents"] = np.where(np.isnan(amt), np.nan, np.round(amt - np.floor(amt), 4))
    eng["amt_is_whole"] = np.where(np.isnan(amt), 0.0, (np.abs(amt - np.round(amt)) < 1e-6).astype(np.float64))
    eng["email_match"] = (
        pdf["P_emaildomain"].notna() & pdf["R_emaildomain"].notna()
        & (pdf["P_emaildomain"].astype(str) == pdf["R_emaildomain"].astype(str))
    ).to_numpy(dtype=np.float64)
    eng["id_row_present"] = pdf["id_01"].notna().to_numpy(dtype=np.float64) if "id_01" in pdf.columns else np.zeros(len(pdf))

    for dcol in [f"D{i}" for i in range(1, 16)]:
        if dcol in pdf.columns:
            dv = pd.to_numeric(pdf[dcol], errors="coerce").to_numpy(dtype=np.float64)
            eng[f"{dcol}_anchor_day"] = np.where(np.isnan(dv), np.nan, day - dv)

    # Multiple causal entity UIDs (NO '-1_-1_NA' super-hotkey!)
    c1 = _norm_id_series(pdf["card1"])
    c2 = _norm_id_series(pdf["card2"])
    a1 = _norm_id_series(pdf["addr1"])
    pem = ["" if pd.isna(v) else str(v) for v in pdf["P_emaildomain"].tolist()]
    d1_v = pd.to_numeric(pdf["D1"], errors="coerce").to_numpy(dtype=np.float64)
    d10_v = pd.to_numeric(pdf["D10"], errors="coerce").to_numpy(dtype=np.float64)
    d15_v = pd.to_numeric(pdf["D15"], errors="coerce").to_numpy(dtype=np.float64)
    dev_i = ["" if pd.isna(v) else str(v) for v in pdf["DeviceInfo"].tolist()] if "DeviceInfo" in pdf.columns else [""] * len(pdf)
    id31 = ["" if pd.isna(v) else str(v) for v in pdf["id_31"].tolist()] if "id_31" in pdf.columns else [""] * len(pdf)

    uid1 = [f"{a}_{b}_{math.floor(dv - d)}" if (a and b and math.isfinite(d) and d >= 0) else "" for a, b, dv, d in zip(c1, a1, day, d1_v)]
    uid2 = [f"{a}_{b}_{c}_{math.floor(dv - d)}" if (a and b and c and math.isfinite(d) and d >= 0) else "" for a, b, c, dv, d in zip(c1, c2, a1, day, d10_v)]
    uid3 = [f"{a}_{e}_{math.floor(dv - d)}" if (a and e and math.isfinite(d) and d >= 0) else "" for a, e, dv, d in zip(c1, pem, day, d15_v)]
    uid4 = [f"{di}_{b31}" if (di and b31) else "" for di, b31 in zip(dev_i, id31)]

    # Causal rolling multi-window stats (strictly past-only!)
    eng.update(_causal_multi_window_stats(dts, uid1, amt, prefix="uid1"))
    eng.update(_causal_multi_window_stats(dts, uid2, amt, prefix="uid2"))
    eng.update(_causal_multi_window_stats(dts, uid3, amt, prefix="uid3"))
    eng.update(_causal_multi_window_stats(dts, c1, amt, prefix="card1"))

    # Add missing-count summary per row (classic Grandmaster V-block null signature!)
    v_cols = [c for c in num_cols if c.startswith("V")]
    if v_cols:
        v_mat = pdf[v_cols].to_numpy(dtype=np.float32)
        eng["v_null_count"] = np.isnan(v_mat).sum(axis=1).astype(np.float64)
        del v_mat

    # Strict temporal split (SAME as v1 & T4x2!)
    tr_mask = months <= 2
    va_mask = months == 3
    cal_mask = months == 4
    oot_mask = months == 5

    # Strictly TRAIN-ONLY frequency & group-mean encoding (ZERO test peeking!)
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
        # Bayesian smoothing m=5 toward global train mean (prevents single-tx memorization!)
        smooth_mean = ((agg["count"] * agg["mean"] + 5.0 * g_amt_mean) / (agg["count"] + 5.0)).to_dict()
        sstd = agg["std"].fillna(g_amt_std).clip(lower=1.0).to_dict()
        mu_arr = np.array([smooth_mean.get(k, g_amt_mean) if k else np.nan for k in gkeys], dtype=np.float64)
        sd_arr = np.array([sstd.get(k, g_amt_std) if k else np.nan for k in gkeys], dtype=np.float64)
        eng[f"{gname}_amt_ratio_tr"] = amt / np.maximum(mu_arr, 1.0)
        eng[f"{gname}_amt_z_tr"] = (amt - mu_arr) / np.maximum(sd_arr, 1.0)

    # Assemble full float32 feature matrix (memory-efficient!)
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
        vals_tr = pdf[c].iloc[np.where(tr_mask)[0]].astype(object).where(pdf[c].iloc[np.where(tr_mask)[0]].notna(), "__MISSING__").astype(str)
        uniq = sorted(set(vals_tr.tolist()))
        cmap = {v: float(i) for i, v in enumerate(uniq)}
        vals_all = pdf[c].astype(object).where(pdf[c].notna(), "__MISSING__").astype(str).tolist()
        feat_names.append(c)
        cols_list.append(np.array([cmap.get(v, -1.0) for v in vals_all], dtype=np.float32))

    X_all = np.column_stack(cols_list)
    del cols_list, eng, pdf

    X_tr, y_tr = X_all[tr_mask], y_all[tr_mask]
    X_va, y_va = X_all[va_mask], y_all[va_mask]
    X_ca, y_ca = X_all[cal_mask], y_all[cal_mask]
    X_oot, y_oot = X_all[oot_mask], y_all[oot_mask]
    del X_all

    # LightGBM Model 1: Balanced-leaf deep GBDT (unweighted binary_logloss — natural calibration!)
    dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=feat_names)
    dva = lgb.Dataset(X_va, label=y_va, reference=dtr)

    b1 = lgb.train(
        {
            "objective": "binary", "metric": "auc", "learning_rate": 0.03,
            "num_leaves": 127, "max_depth": 10, "min_child_samples": 120,
            "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.4,
            "reg_alpha": 2.0, "reg_lambda": 10.0,
            "seed": 42, "deterministic": True, "force_row_wise": True, "verbose": -1, "n_jobs": 8,
        },
        dtr, num_boost_round=1800, valid_sets=[dva], callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    z1_va = b1.predict(X_va, raw_score=True, num_iteration=b1.best_iteration)
    z1_ca = b1.predict(X_ca, raw_score=True, num_iteration=b1.best_iteration)
    z1_oot = b1.predict(X_oot, raw_score=True, num_iteration=b1.best_iteration)
    a1_p, b1_p, p1_va = _fit_temp_platt(z1_va, y_va)
    p1_ca = _sigmoid(a1_p * z1_ca + b1_p)
    p1_oot = _sigmoid(a1_p * z1_oot + b1_p)

    # LightGBM Model 2: Mildly weighted shallow ExtraTrees (structural diversity!)
    spw_mild = math.sqrt(float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1)))
    b2 = lgb.train(
        {
            "objective": "binary", "metric": "auc", "learning_rate": 0.04,
            "num_leaves": 63, "extra_trees": True, "min_child_samples": 200,
            "subsample": 0.75, "subsample_freq": 1, "colsample_bytree": 0.35,
            "reg_alpha": 3.0, "reg_lambda": 15.0, "scale_pos_weight": spw_mild,
            "seed": 2027, "deterministic": True, "force_row_wise": True, "verbose": -1, "n_jobs": 8,
        },
        dtr, num_boost_round=1800, valid_sets=[dva], callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    z2_va = b2.predict(X_va, raw_score=True, num_iteration=b2.best_iteration)
    z2_ca = b2.predict(X_ca, raw_score=True, num_iteration=b2.best_iteration)
    z2_oot = b2.predict(X_oot, raw_score=True, num_iteration=b2.best_iteration)
    a2_p, b2_p, p2_va = _fit_temp_platt(z2_va, y_va)
    p2_ca = _sigmoid(a2_p * z2_ca + b2_p)
    p2_oot = _sigmoid(a2_p * z2_oot + b2_p)

    # LightGBM Model 3: DART-free wide-colsample AUC booster (seed + depth diversity)
    b3 = lgb.train(
        {
            "objective": "binary", "metric": "auc", "learning_rate": 0.025,
            "num_leaves": 255, "max_depth": 12, "min_child_samples": 180,
            "subsample": 0.7, "subsample_freq": 1, "colsample_bytree": 0.25,
            "reg_alpha": 5.0, "reg_lambda": 20.0,
            "seed": 777, "deterministic": True, "force_row_wise": True, "verbose": -1, "n_jobs": 8,
        },
        dtr, num_boost_round=2000, valid_sets=[dva], callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    z3_va = b3.predict(X_va, raw_score=True, num_iteration=b3.best_iteration)
    z3_ca = b3.predict(X_ca, raw_score=True, num_iteration=b3.best_iteration)
    z3_oot = b3.predict(X_oot, raw_score=True, num_iteration=b3.best_iteration)
    a3_p, b3_p, p3_va = _fit_temp_platt(z3_va, y_va)
    p3_ca = _sigmoid(a3_p * z3_ca + b3_p)
    p3_oot = _sigmoid(a3_p * z3_oot + b3_p)

    # Simplex logit-blend weights strictly fitted on M3 validation ONLY
    w = _optimize_simplex_blend([p1_va, p2_va, p3_va], y_va)
    p_va_ens = _sigmoid(sum(w[i] * _logit(p) for i, p in enumerate((p1_va, p2_va, p3_va))))
    p_ca_ens = _sigmoid(sum(w[i] * _logit(p) for i, p in enumerate((p1_ca, p2_ca, p3_ca))))
    p_oot_ens = _sigmoid(sum(w[i] * _logit(p) for i, p in enumerate((p1_oot, p2_oot, p3_oot))))

    # Top-2% operational precision & Mondrian CP on M5 OOT
    k_n = max(1, math.floor(0.02 * len(y_oot)))
    top_idx = np.argsort(-p_oot_ens)[:k_n]
    prec_k = float(y_oot[top_idx].mean())

    mq = fit_mondrian_quantiles(y_ca, p_ca_ens, alpha_0=0.05, alpha_1=0.10, min_positives=200)
    cp_oot = evaluate_conformal_coverage(y_oot, mondrian_predict_sets_batch(p_oot_ens, mq.q0, mq.q1))

    gini = compute_gini_stability(
        np.concatenate([np.full(len(y_va), 3), np.full(len(y_ca), 4), np.full(len(y_oot), 5)]),
        np.concatenate([y_va, y_ca, y_oot]),
        np.concatenate([p_va_ens, p_ca_ens, p_oot_ens]),
    )

    # Save top-20 feature importances (gain)
    imp_gain = b1.feature_importance(importance_type="gain")
    top_feats = [
        {"feature": feat_names[i], "gain": round(float(imp_gain[i]), 2)}
        for i in np.argsort(-imp_gain)[:20]
    ]

    # Save updated model booster via UTF-8 safe write
    art_dir = REPO_ROOT / "reports" / "artifacts" / "ieee_cis_v2_434"
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "lgbm_deep_unw.txt").write_text(b1.model_to_string(), encoding="utf-8")

    return {
        "dataset": "ieee_cis_434_causal_v2",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_features": len(feat_names),
        "zero_leakage_note": "Strictly causal TransactionDT split (M0-M2 train / M3 val+Platt+weights / M4 Mondrian CP / M5 OOT); ZERO train/test concat; Bayesian-smoothed train-only stats + past-only deque rolling.",
        "baseline_oot_m5": {
            "universal_cli_78": {"roc_auc": 0.891453, "pr_auc": 0.488991},
            "ieee_v1_94": {"roc_auc": 0.894522, "pr_auc": 0.486555, "ks": 0.650048},
            "t4x2_blend_97": {"roc_auc": 0.895913, "pr_auc": 0.492195, "ks": 0.648841},
        },
        "blend_weights_m3_only": {
            "lgbm_deep_unw": round(float(w[0]), 4),
            "lgbm_extra_mild_spw": round(float(w[1]), 4),
            "lgbm_wide_unw": round(float(w[2]), 4),
        },
        "models_oot_m5": {
            "lgbm_deep_unw": {"best_iter": int(b1.best_iteration), **_metrics(y_oot, p1_oot)},
            "lgbm_extra_mild_spw": {"best_iter": int(b2.best_iteration), **_metrics(y_oot, p2_oot)},
            "lgbm_wide_unw": {"best_iter": int(b3.best_iteration), **_metrics(y_oot, p3_oot)},
            "ensemble_blend": _metrics(y_oot, p_oot_ens),
        },
        "val_m3_ensemble": _metrics(y_va, p_va_ens),
        "top_2pct_oot_m5": {
            "k": k_n,
            "precision_at_k": round(prec_k, 6),
            "recall_at_k": round(float(y_oot[top_idx].sum() / max(y_oot.sum(), 1)), 6),
            "alerts_per_fraud": round(1.0 / prec_k, 2) if prec_k > 0 else None,
        },
        "cost_grid_oot_m5": _cost_grid(y_oot, p_oot_ens),
        "mondrian_cp_oot_m5": {k: round(v, 6) for k, v in cp_oot.items()},
        "gini_stability_m3_m5": gini,
        "top20_gain_features": top_feats,
        "delta_vs_v1_94_roc": round(float(roc_auc_score(y_oot, p_oot_ens)) - 0.894522, 6),
        "delta_vs_v1_94_pr": round(float(average_precision_score(y_oot, p_oot_ens)) - 0.486555, 6),
        "delta_vs_t4x2_97_roc": round(float(roc_auc_score(y_oot, p_oot_ens)) - 0.895913, 6),
        "delta_vs_t4x2_97_pr": round(float(average_precision_score(y_oot, p_oot_ens)) - 0.492195, 6),
    }


def main() -> None:
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "gmsc": run_gmsc_upgrade(),
        "ulb_cc": run_ulb_upgrade(),
        "ieee_cis_434": run_ieee_434_upgrade(),
    }
    out_path = REPO_ROOT / "reports" / "competition_upgrades_v62.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "gmsc_delta_roc": report["gmsc"]["delta_vs_baseline_roc"],
        "gmsc_ens": report["gmsc"]["models_blind_holdout"]["ensemble_blend"],
        "ulb_delta_roc": report["ulb_cc"]["delta_vs_baseline_roc"],
        "ulb_ens": report["ulb_cc"]["models_blind_oot"]["ensemble_blend"],
        "ulb_platt": report["ulb_cc"]["platt_params_fixed"],
        "ulb_cp": report["ulb_cc"]["mondrian_cp_blind"],
        "ieee_feats": report["ieee_cis_434"]["n_features"],
        "ieee_delta_vs_t4x2_roc": report["ieee_cis_434"]["delta_vs_t4x2_97_roc"],
        "ieee_delta_vs_t4x2_pr": report["ieee_cis_434"]["delta_vs_t4x2_97_pr"],
        "ieee_ens": report["ieee_cis_434"]["models_oot_m5"]["ensemble_blend"],
    }, indent=2))


if __name__ == "__main__":
    main()
