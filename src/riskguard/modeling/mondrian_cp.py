"""Mondrian (class-conditional) & Marginal Split Conformal Prediction for imbalanced fraud."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

ConformalSet = Literal["{0}", "{1}", "{0,1}", "EMPTY"]


@dataclass(frozen=True)
class MondrianQuantiles:
    """Calibrated nonconformity score quantiles s_i = 1 - p_{y_i}(x_i)."""

    q0: float
    q1: float
    n0: int
    n1: int
    alpha_0: float
    alpha_1: float

    @property
    def regime(self) -> Literal["overlapping", "gap"]:
        """Binary complementary scores guarantee {0,1} and EMPTY are strictly mutually exclusive."""
        return "overlapping" if (self.q0 + self.q1) >= 1.0 else "gap"


def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    n = int(scores.shape[0])
    if n == 0:
        raise ValueError("Calibration split for class is empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    k = min(math.ceil((n + 1) * (1.0 - alpha)), n)
    return float(np.partition(scores, k - 1)[k - 1])


def fit_mondrian_quantiles(
    y_cal: np.ndarray,
    p_fraud_cal: np.ndarray,
    *,
    alpha_0: float = 0.05,
    alpha_1: float = 0.10,
    min_positives: int = 500,
) -> MondrianQuantiles:
    """Calibrate separate (q0, q1) on the dedicated calibration month (M5)."""
    y = np.asarray(y_cal, dtype=int)
    p = np.clip(np.asarray(p_fraud_cal, dtype=float), 0.0, 1.0)
    if y.shape != p.shape:
        raise ValueError("y_cal and p_fraud_cal must have identical shape")

    p_good = p[y == 0]  # s_i = 1 - (1 - p_i) = p_i
    p_bad = 1.0 - p[y == 1]  # s_i = 1 - p_i
    if p_bad.shape[0] < min_positives:
        raise ValueError(
            f"Minority calibration count {p_bad.shape[0]} < min_positives={min_positives}; "
            "refusing to calibrate unstable Mondrian quantile."
        )
    return MondrianQuantiles(
        q0=_finite_sample_quantile(p_good, alpha_0),
        q1=_finite_sample_quantile(p_bad, alpha_1),
        n0=int(p_good.shape[0]),
        n1=int(p_bad.shape[0]),
        alpha_0=alpha_0,
        alpha_1=alpha_1,
    )


def fit_marginal_quantile(y_cal: np.ndarray, p_fraud_cal: np.ndarray, *, alpha: float = 0.05) -> float:
    """Baseline marginal split conformal quantile for minority-coverage collapse ablation."""
    y = np.asarray(y_cal, dtype=int)
    p = np.clip(np.asarray(p_fraud_cal, dtype=float), 0.0, 1.0)
    scores = np.where(y == 1, 1.0 - p, p)
    return _finite_sample_quantile(scores, alpha)


def mondrian_predict_set(p_fraud: float, q0: float, q1: float, *, tol: float = 1e-12) -> ConformalSet:
    """Return exact conformal set for a single calibrated fraud probability.

    Adds a tiny IEEE-754 tolerance so exact boundary points like p=0.70, q1=0.30
    (where 1.0 - 0.70 == 0.30000000000000004) are conservatively included.

    Note: EMPTY is a defensive invariant for non-overlapping quantile regimes (q0 + q1 < 1),
    NOT a general feature-space OOD detector (which is monitored via PSI & Domain AUROC).
    """
    p = min(max(float(p_fraud), 0.0), 1.0)
    in_0 = p <= q0 + tol
    in_1 = (1.0 - p) <= q1 + tol
    if in_0 and in_1:
        return "{0,1}"
    if in_0:
        return "{0}"
    if in_1:
        return "{1}"
    return "EMPTY"


def mondrian_predict_sets_batch(
    p_fraud: np.ndarray, q0: float, q1: float, *, tol: float = 1e-12
) -> np.ndarray:
    """Vectorized conformal set evaluation returning string labels."""
    p = np.clip(np.asarray(p_fraud, dtype=float), 0.0, 1.0)
    in_0 = p <= q0 + tol
    in_1 = (1.0 - p) <= q1 + tol
    out = np.full(p.shape[0], "EMPTY", dtype=object)
    out[in_0 & ~in_1] = "{0}"
    out[~in_0 & in_1] = "{1}"
    out[in_0 & in_1] = "{0,1}"
    return out


def evaluate_conformal_coverage(y_true: np.ndarray, pred_sets: np.ndarray) -> dict[str, float]:
    """Compute marginal and class-conditional coverage plus gray-zone / empty rates."""
    y = np.asarray(y_true, dtype=int)
    sets = np.asarray(pred_sets, dtype=object)
    cov_0 = (sets[y == 0] == "{0}") | (sets[y == 0] == "{0,1}")
    cov_1 = (sets[y == 1] == "{1}") | (sets[y == 1] == "{0,1}")
    cov_all = np.where(y == 1, (sets == "{1}") | (sets == "{0,1}"), (sets == "{0}") | (sets == "{0,1}"))
    return {
        "marginal_coverage": float(np.mean(cov_all)),
        "class0_coverage": float(np.mean(cov_0)) if cov_0.size else float("nan"),
        "class1_coverage": float(np.mean(cov_1)) if cov_1.size else float("nan"),
        "gray_zone_rate": float(np.mean(sets == "{0,1}")),
        "empty_set_rate": float(np.mean(sets == "EMPTY")),
    }
