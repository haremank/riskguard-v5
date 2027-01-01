"""Unit tests for Mondrian Split Conformal mutual-exclusivity and quantile guards."""
from __future__ import annotations

import numpy as np
import pytest

from riskguard.modeling.mondrian_cp import (
    evaluate_conformal_coverage,
    fit_marginal_quantile,
    fit_mondrian_quantiles,
    mondrian_predict_set,
    mondrian_predict_sets_batch,
)


def test_mondrian_overlapping_regime_no_empty() -> None:
    # q0 + q1 = 0.08 + 0.99 = 1.07 >= 1 -> 1 - q1 = 0.01 <= q0 = 0.08
    q0, q1 = 0.08, 0.99
    assert mondrian_predict_set(0.005, q0, q1) == "{0}"
    assert mondrian_predict_set(0.01, q0, q1) == "{0,1}"
    assert mondrian_predict_set(0.05, q0, q1) == "{0,1}"
    assert mondrian_predict_set(0.08, q0, q1) == "{0,1}"
    assert mondrian_predict_set(0.081, q0, q1) == "{1}"


def test_mondrian_gap_regime_triggers_empty_set() -> None:
    # q0 + q1 = 0.20 + 0.30 = 0.50 < 1 -> q0 = 0.20 < 1 - q1 = 0.70
    q0, q1 = 0.20, 0.30
    assert mondrian_predict_set(0.20, q0, q1) == "{0}"
    assert mondrian_predict_set(0.50, q0, q1) == "EMPTY"
    assert mondrian_predict_set(0.70, q0, q1) == "{1}"


def test_batch_matches_scalar_and_coverage_metrics() -> None:
    probs = np.array([0.005, 0.03, 0.50, 0.90])
    y_true = np.array([0, 0, 1, 1])
    batch = mondrian_predict_sets_batch(probs, 0.08, 0.99)
    assert list(batch) == [mondrian_predict_set(p, 0.08, 0.99) for p in probs]
    cov = evaluate_conformal_coverage(y_true, batch)
    assert cov["marginal_coverage"] == 1.0
    assert cov["class1_coverage"] == 1.0
    assert cov["empty_set_rate"] == 0.0


def test_min_positives_guard_rejects_small_minority_calibration() -> None:
    rng = np.random.default_rng(42)
    y = np.array([0] * 1000 + [1] * 100)
    p = rng.uniform(0, 1, size=y.shape[0])
    with pytest.raises(ValueError, match="min_positives"):
        fit_mondrian_quantiles(y, p, min_positives=500)


def test_mondrian_restores_minority_coverage_vs_marginal_synthetic() -> None:
    rng = np.random.default_rng(7)
    n0, n1 = 50000, 600
    y = np.array([0] * n0 + [1] * n1)
    p0 = np.clip(rng.beta(0.6, 30.0, size=n0), 0.0, 1.0)
    p1 = np.clip(rng.beta(2.0, 6.0, size=n1), 0.0, 1.0)
    p = np.concatenate([p0, p1])

    q_marg = fit_marginal_quantile(y, p, alpha=0.05)
    mq = fit_mondrian_quantiles(y, p, alpha_0=0.05, alpha_1=0.10, min_positives=500)
    assert mq.regime in ("overlapping", "gap")

    marg_cov1 = float(np.mean((1.0 - p1) <= q_marg))
    mond_sets = mondrian_predict_sets_batch(p, mq.q0, mq.q1)
    mond_cov = evaluate_conformal_coverage(y, mond_sets)
    assert mond_cov["class1_coverage"] >= 0.89
    assert mond_cov["class1_coverage"] > marg_cov1
