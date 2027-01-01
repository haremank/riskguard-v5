"""Shift-weighted Mondrian Conformal Prediction & damped Delayed Adaptive Conformal Inference (ACI).

References:
- Tibshirani et al. (NeurIPS 2019): Conformal Prediction under Covariate Shift.
- Gibbs & Candès (NeurIPS 2021): Adaptive Conformal Inference under Distribution Shift.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from riskguard.modeling.mondrian_cp import (
    evaluate_conformal_coverage,
    mondrian_predict_sets_batch,
)


def weighted_quantile(scores: np.ndarray, weights: np.ndarray, target_level: float) -> float:
    """Compute exact weighted quantile for covariate-shift conformal prediction."""
    s = np.asarray(scores, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if s.size == 0 or s.shape != w.shape:
        raise ValueError("scores and weights must be non-empty and share the same shape")
    level = min(max(float(target_level), 0.0), 1.0)
    w_clean = np.maximum(np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    w_sum = float(np.sum(w_clean))
    if w_sum <= 0.0:
        w_clean = np.ones_like(s)
        w_sum = float(s.size)

    order = np.argsort(s)
    s_ord = s[order]
    cdf = np.cumsum(w_clean[order]) / w_sum
    idx = int(np.searchsorted(cdf, level, side="left"))
    idx = min(idx, s_ord.size - 1)
    return float(s_ord[idx])


def fit_weighted_mondrian_quantiles(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    weights_cal: np.ndarray,
    *,
    alpha_0: float = 0.05,
    alpha_1: float = 0.10,
    min_positives: int = 100,
    test_weight_bound: float = 0.0,
) -> dict[str, Any]:
    """Fit class-conditional importance-weighted quantiles (q0, q1) with optional Tibshirani test-point mass."""
    from riskguard.modeling.shift_estimators import compute_effective_sample_size

    y = np.asarray(y_cal, dtype=int)
    p = np.clip(np.asarray(p_cal, dtype=np.float64), 0.0, 1.0)
    w = np.asarray(weights_cal, dtype=np.float64)
    if not (y.shape == p.shape == w.shape):
        raise ValueError("y_cal, p_cal, weights_cal must have identical shape")

    m0 = y == 0
    m1 = y == 1
    if int(m1.sum()) < min_positives:
        raise ValueError(f"Minority calibration count {int(m1.sum())} < min_positives={min_positives}")

    def _adj_level(w_cls: np.ndarray, alpha: float) -> float:
        target = 1.0 - alpha
        if test_weight_bound <= 0.0:
            return target
        w_sum = float(np.sum(np.maximum(w_cls, 0.0)))
        if w_sum <= 0.0:
            return target
        return min(1.0, target * (w_sum + float(test_weight_bound)) / w_sum)

    ess0, ess0_r = compute_effective_sample_size(w[m0])
    ess1, ess1_r = compute_effective_sample_size(w[m1])
    q0 = weighted_quantile(p[m0], w[m0], _adj_level(w[m0], alpha_0))
    q1 = weighted_quantile(1.0 - p[m1], w[m1], _adj_level(w[m1], alpha_1))
    return {
        "q0": round(q0, 8),
        "q1": round(q1, 8),
        "n0": int(m0.sum()),
        "n1": int(m1.sum()),
        "class0_ess": round(ess0, 2),
        "class0_ess_ratio": round(ess0_r, 4),
        "class1_ess": round(ess1, 2),
        "class1_ess_ratio": round(ess1_r, 4),
        "test_weight_bound": float(test_weight_bound),
    }


def simulate_delayed_aci_class1(
    y_stream: np.ndarray,
    p_stream: np.ndarray,
    *,
    q0_fixed: float,
    q1_scores_cal: np.ndarray,
    alpha_target: float = 0.10,
    gamma: float = 0.02,
    label_lag_batches: int = 1,
    batch_size: int = 5000,
    alpha_min: float = 0.01,
    alpha_max: float = 0.40,
) -> dict[str, Any]:
    """Simulate damped Delayed-ACI updating minority-class alpha_t ONLY after mature labels arrive.

    No future label leakage: batch `b` uses `alpha_t` updated strictly from batches `<= b - label_lag_batches`.
    """
    y = np.asarray(y_stream, dtype=int)
    p = np.clip(np.asarray(p_stream, dtype=np.float64), 0.0, 1.0)
    s1_cal = np.asarray(q1_scores_cal, dtype=np.float64)
    n = y.size
    n_batches = max(1, math.ceil(n / batch_size))

    alpha_t = float(alpha_target)
    pred_sets = np.empty(n, dtype=object)
    batch_history: list[dict[str, Any]] = []
    pending_updates: dict[int, float] = {}

    for b in range(n_batches):
        # Apply matured error rate feedback from batch (b - label_lag_batches)
        if b in pending_updates:
            err_matured = pending_updates.pop(b)
            alpha_t = float(np.clip(alpha_t + gamma * (alpha_target - err_matured), alpha_min, alpha_max))

        lo = b * batch_size
        hi = min(n, (b + 1) * batch_size)
        q1_t = float(np.quantile(s1_cal, 1.0 - alpha_t))
        b_sets = mondrian_predict_sets_batch(p[lo:hi], q0_fixed, q1_t)
        pred_sets[lo:hi] = b_sets

        yb = y[lo:hi]
        pos_mask = yb == 1
        if np.any(pos_mask):
            cov1 = float(np.mean((b_sets[pos_mask] == "{1}") | (b_sets[pos_mask] == "{0,1}")))
            err1 = 1.0 - cov1
            pending_updates[b + label_lag_batches] = err1
        else:
            cov1 = float("nan")
            err1 = float("nan")

        batch_history.append({
            "batch": b,
            "n": hi - lo,
            "n_pos": int(pos_mask.sum()),
            "alpha_t": round(alpha_t, 5),
            "q1_t": round(q1_t, 6),
            "class1_cov": round(cov1, 5) if math.isfinite(cov1) else None,
            "gray_zone_rate": round(float(np.mean(b_sets == "{0,1}")), 5),
        })

    overall = evaluate_conformal_coverage(y, pred_sets)
    return {
        "alpha_target": alpha_target,
        "gamma": gamma,
        "label_lag_batches": label_lag_batches,
        "batch_size": batch_size,
        "final_alpha_t": round(alpha_t, 5),
        "overall": {k: round(v, 6) for k, v in overall.items()},
        "batches": batch_history,
    }
