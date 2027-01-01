"""Unit tests for Day 1 BAF schema verification and 3 sentinel mutations."""
from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
import pytest

from riskguard.data.verify_baf_schema import (
    assert_no_protected_features,
    build_baf_schema,
    run_sentinel_mutations,
)


def _sample_valid_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "fraud_bool": 0,
                "month": 0,
                "customer_age": 30,
                "income": 0.5,
                "proposed_credit_limit": 200.0,
                "prev_address_months_count": -1.0,
                "current_address_months_count": 24.0,
                "bank_months_count": 12.0,
                "session_length_in_minutes": 5.5,
                "device_distinct_emails_8w": 1.0,
                "intended_balcon_amount": -1.0,
                "velocity_6h": 1200.0,
                "device_fraud_count": 0,
            },
            {
                "fraud_bool": 1,
                "month": 5,
                "customer_age": 50,
                "income": 0.8,
                "proposed_credit_limit": 1500.0,
                "prev_address_months_count": 6.0,
                "current_address_months_count": 3.0,
                "bank_months_count": -1.0,
                "session_length_in_minutes": -1.0,
                "device_distinct_emails_8w": 2.0,
                "intended_balcon_amount": 35.2,
                "velocity_6h": -12.0,
                "device_fraud_count": 0,
            },
        ]
    )


def test_baf_schema_accepts_valid_sentinels_and_rejects_bad_mutations() -> None:
    schema = build_baf_schema()
    df = _sample_valid_df()
    validated = schema.validate(df)
    assert len(validated) == 2

    res = run_sentinel_mutations(df, schema)
    assert res["all_caught"] is True
    assert res["details"]["mutation_1_neg_sentinel"]["caught"] is True
    assert res["details"]["mutation_2_nan_injection"]["caught"] is True
    assert res["details"]["mutation_3_protected_attr_block"]["caught"] is True


def test_sentinel_below_neg1_and_nan_explicitly_rejected() -> None:
    schema = build_baf_schema()
    df_bad_sent = _sample_valid_df()
    df_bad_sent.loc[0, "bank_months_count"] = -2.0
    with pytest.raises(pa.errors.SchemaError):
        schema.validate(df_bad_sent)

    df_nan = _sample_valid_df()
    df_nan.loc[0, "proposed_credit_limit"] = float("nan")
    with pytest.raises(pa.errors.SchemaError):
        schema.validate(df_nan)


def test_protected_attr_leak_guard() -> None:
    assert_no_protected_features(["income", "credit_risk_score"], allow_protected=False)
    with pytest.raises(ValueError, match="PROTECTED_ATTR_LEAK"):
        assert_no_protected_features(["income", "customer_age"], allow_protected=False)
    # Explicit fairness ablation allows protected attributes
    assert_no_protected_features(["income", "customer_age"], allow_protected=True)
