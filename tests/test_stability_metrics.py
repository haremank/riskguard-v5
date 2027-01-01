"""Unit tests for Home Credit 2024 Gini Stability & zero-leakage time-consistency screening."""
from __future__ import annotations

import numpy as np
import pandas as pd

from riskguard.modeling.stability_metrics import (
    compute_gini_stability,
    screen_feature_time_consistency,
)


def test_gini_stability_penalizes_falling_slope() -> None:
    rng = np.random.default_rng(42)
    n_per = 400
    periods = np.concatenate([np.full(n_per, t) for t in (0, 1, 2, 3)])
    y = rng.integers(0, 2, size=len(periods))
    # Stable signal
    s_stable = y + rng.normal(0, 0.5, size=len(periods))
    # Degrading signal over time (more noise each month)
    s_decay = np.concatenate([
        y[t * n_per : (t + 1) * n_per] + rng.normal(0, 0.3 + 0.5 * t, size=n_per)
        for t in (0, 1, 2, 3)
    ])
    r_stable = compute_gini_stability(periods, y, s_stable)
    r_decay = compute_gini_stability(periods, y, s_decay)
    assert r_decay["slope"] < 0.0
    assert r_decay["gini_stability"] < r_stable["gini_stability"]


def test_screen_feature_time_consistency_flags_drifted_column() -> None:
    rng = np.random.default_rng(1)
    n = 2000
    months = np.array([0] * 500 + [1] * 500 + [2] * 500 + [3] * 500)
    y = rng.integers(0, 2, size=n)
    df = pd.DataFrame({
        "stable_feat": y + rng.normal(0, 0.8, size=n),
        "drifted_feat": np.where(months < 2, rng.normal(0, 1, size=n), rng.normal(5, 1, size=n)),
    })
    res = screen_feature_time_consistency(df, y, months, psi_drop_threshold=0.25, max_auc_gap=0.08)
    by_name = {r["feature"]: r for r in res}
    assert by_name["drifted_feat"]["flagged_unstable"] is True
    assert by_name["stable_feat"]["train_internal_psi"] < 0.25
