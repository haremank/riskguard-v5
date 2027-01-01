"""Unit tests for Stage 1: shared features parity, Champion PDO scorecard, Challenger LGBM + TreeSHAP."""
from __future__ import annotations

import math
import pathlib

import numpy as np
import pandas as pd
import polars as pl
import pytest
import shap

from riskguard.data.shared_features import (
    SENSITIVE_REASON_CODE_COLS,
    compute_feature_sha256,
    get_model_feature_columns,
    split_baf_months,
    transform_batch_df,
    transform_single_row,
)
from riskguard.modeling.challenger import MonotoneLightGBMChallenger
from riskguard.modeling.scorecard import (
    FeatureBinSpec,
    PDOScorecard,
    _compute_jeffreys_woe,
)


def _make_synthetic_baf(n: int = 800, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    credit_risk = rng.normal(120, 60, size=n)
    name_sim = np.clip(rng.uniform(0.0, 1.0, size=n), 0.0, 1.0)
    proposed_lim = rng.choice([200.0, 500.0, 1000.0, 1500.0], size=n)
    foreign = rng.binomial(1, 0.1, size=n)
    logit = -2.2 + 0.015 * (credit_risk - 120) - 2.0 * name_sim + 0.0012 * proposed_lim + 1.1 * foreign
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, prob)
    return pd.DataFrame(
        {
            "fraud_bool": y,
            "month": rng.choice([0, 1, 2, 3], size=n),
            "customer_age": rng.choice([20, 30, 40, 50, 60], size=n),
            "income": rng.uniform(0.1, 0.9, size=n),
            "name_email_similarity": name_sim,
            "prev_address_months_count": np.where(rng.uniform(size=n) < 0.7, -1, rng.integers(1, 120, size=n)),
            "current_address_months_count": np.where(rng.uniform(size=n) < 0.05, -1, rng.integers(1, 200, size=n)),
            "days_since_request": rng.exponential(1.0, size=n),
            "intended_balcon_amount": np.where(rng.uniform(size=n) < 0.7, -1.0, rng.uniform(5.0, 100.0, size=n)),
            "payment_type": rng.choice(["AA", "AB", "AC"], size=n),
            "zip_count_4w": rng.integers(1, 5000, size=n),
            "velocity_6h": np.where(rng.uniform(size=n) < 0.02, -50.0, rng.uniform(100, 10000, size=n)),
            "velocity_24h": rng.uniform(500, 9000, size=n),
            "velocity_4w": rng.uniform(2000, 7000, size=n),
            "bank_branch_count_8w": rng.integers(0, 500, size=n),
            "date_of_birth_distinct_emails_4w": rng.integers(1, 30, size=n),
            "employment_status": rng.choice(["CA", "CB", "CC"], size=n),
            "credit_risk_score": credit_risk,
            "email_is_free": rng.binomial(1, 0.5, size=n),
            "housing_status": rng.choice(["BA", "BB", "BC"], size=n),
            "phone_home_valid": rng.binomial(1, 0.4, size=n),
            "phone_mobile_valid": rng.binomial(1, 0.9, size=n),
            "bank_months_count": np.where(rng.uniform(size=n) < 0.25, -1, rng.integers(1, 32, size=n)),
            "has_other_cards": rng.binomial(1, 0.25, size=n),
            "proposed_credit_limit": proposed_lim,
            "foreign_request": foreign,
            "source": rng.choice(["INTERNET", "TELEAPP"], size=n),
            "session_length_in_minutes": np.where(rng.uniform(size=n) < 0.05, -1.0, rng.uniform(1.0, 30.0, size=n)),
            "device_os": rng.choice(["linux", "windows", "macintosh"], size=n),
            "keep_alive_session": rng.binomial(1, 0.6, size=n),
            "device_distinct_emails_8w": np.where(rng.uniform(size=n) < 0.02, -1, rng.choice([0, 1, 2], size=n)),
            "device_fraud_count": np.zeros(n, dtype=int),
        }
    )


def test_shared_features_parity_cleaning_and_sha() -> None:
    df = _make_synthetic_baf(50, seed=1)
    # Inject explicit sentinel edge cases on row 0
    df.loc[0, "prev_address_months_count"] = -1
    df.loc[0, "intended_balcon_amount"] = -3.5
    df.loc[0, "velocity_6h"] = -10.0

    cols = get_model_feature_columns(include_protected=False)
    assert "customer_age" not in cols
    assert "device_fraud_count" not in cols
    assert "customer_age" in get_model_feature_columns(include_protected=True)

    batch = transform_batch_df(df, include_protected=False)
    assert batch.loc[0, "prev_address_months_count__is_missing"] == 1.0
    assert math.isnan(batch.loc[0, "prev_address_months_count"])
    assert batch.loc[0, "intended_balcon_amount__is_missing"] == 1.0
    assert math.isnan(batch.loc[0, "intended_balcon_amount"])
    assert batch.loc[0, "velocity_6h"] == 0.0

    for i in range(10):
        single = transform_single_row(df.iloc[i].to_dict(), include_protected=False)
        for col in cols:
            sv = single[col]
            bv = batch.iloc[i][col]
            if isinstance(sv, float) and math.isnan(sv):
                assert math.isnan(float(bv))
            elif isinstance(sv, str):
                assert sv == str(bv)
            else:
                assert abs(float(sv) - float(bv)) < 1e-12

    h1 = compute_feature_sha256({"a": float("nan"), "b": -0.0, "c": np.float64(1.5)})
    h2 = compute_feature_sha256({"c": 1.5, "a": None, "b": 0.0})
    assert h1 == h2

    with pytest.raises(ValueError, match="MONTH_LEAKAGE"):
        split_baf_months(pl.from_pandas(df), train_months=(0, 1, 2, 3, 4), val_month=4)


def test_scorecard_invariants_and_roundtrip(tmp_path: pathlib.Path) -> None:
    df = _make_synthetic_baf(1200, seed=11)
    X = transform_batch_df(df, include_protected=False)
    y = df["fraud_bool"].to_numpy()

    sc = PDOScorecard.fit(X, y, min_iv=0.02)
    assert all(b < 0.0 for b in sc.coefs.values())
    assert sc.metadata["class_weight"] is None

    # Verify Jeffreys +0.5 smoothing handles zero-bad bin without inf/nan
    woe_map, iv, _, _, _ = _compute_jeffreys_woe(["0", "0", "1", "1"], np.array([0, 0, 0, 1]), smoothing=0.5)
    assert all(math.isfinite(v) for v in woe_map.values())
    assert woe_map["0"] > woe_map["1"] and iv > 0.0

    # Positive sign violation must hard-fail constructor
    bad_spec = FeatureBinSpec(
        feature="f", dtype="numerical", splits=[0.5], woe_by_bin={"0": 0.2, "1": -0.2},
        iv=0.1, good_counts={"0": 5, "1": 5}, bad_counts={"0": 5, "1": 5}, missing_woe=0.0, optbin_status="OK",
    )
    with pytest.raises(AssertionError, match="SCORECARD_SIGN_VIOLATION"):
        PDOScorecard(bin_specs={"f": bad_spec}, selected_features=["f"], intercept=0.0, coefs={"f": 0.5})

    # Batch vs single vs inverse score_to_prob parity + JSON roundtrip
    out_path = tmp_path / "champion.json"
    sc.save(out_path)
    sc_loaded = PDOScorecard.load(out_path)

    p_batch = sc_loaded.predict_proba_batch(X.head(20))
    s_batch = sc_loaded.predict_score_batch(X.head(20))
    for i in range(20):
        res = sc_loaded.predict_single(X.iloc[i].to_dict(), top_k_reasons=3)
        assert abs(res["prob"] - float(p_batch[i])) < 1e-12
        assert abs(res["score"] - float(s_batch[i])) < 1e-10
        assert abs(sc_loaded.score_to_prob(res["score"]) - res["prob"]) < 1e-12
        pts = [f["points"] for f in res["reason_factors"]]
        assert all(p < 0.0 for p in pts)
        assert pts == sorted(pts)
        assert all(f["feature"] not in SENSITIVE_REASON_CODE_COLS for f in res["reason_factors"])


def test_challenger_parity_shap_and_roundtrip(tmp_path: pathlib.Path) -> None:
    df_tr = _make_synthetic_baf(900, seed=21)
    df_va = _make_synthetic_baf(400, seed=22)
    X_tr = transform_batch_df(df_tr, include_protected=False)
    y_tr = df_tr["fraud_bool"].to_numpy()
    m_tr = df_tr["month"].to_numpy()
    X_va = transform_batch_df(df_va, include_protected=False)
    y_va = df_va["fraud_bool"].to_numpy()

    model = MonotoneLightGBMChallenger.fit(X_tr, y_tr, m_tr, X_va, y_va, n_estimators=80)
    assert model.platt_a > 0.0

    model_dir = tmp_path / "challenger"
    model.save(model_dir)
    loaded = MonotoneLightGBMChallenger.load(model_dir)

    p_batch = loaded.predict_proba_batch(X_va.head(15))
    for i in range(15):
        res = loaded.predict_single(X_va.iloc[i].to_dict(), include_shap=True, top_k_reasons=3)
        assert abs(res["prob"] - float(p_batch[i])) < 1e-12
        assert all(f["shap_value"] > 0.0 for f in res["shap_top_factors"])
        assert all(f["feature"] not in SENSITIVE_REASON_CODE_COLS for f in res["shap_top_factors"])

    # Verify native pred_contrib matches shap.TreeExplainer exactly
    native_shap = loaded.compute_batch_shap(X_va.head(5))
    explainer = shap.TreeExplainer(loaded.booster)
    from riskguard.modeling.challenger import _encode_lgbm_matrix

    mat5 = _encode_lgbm_matrix(X_va.head(5), loaded.feature_names, loaded.cat_vocab)
    sv = explainer.shap_values(mat5)
    if isinstance(sv, list):
        sv = sv[1]
    assert np.max(np.abs(native_shap - np.asarray(sv, dtype=np.float64))) < 1e-8
