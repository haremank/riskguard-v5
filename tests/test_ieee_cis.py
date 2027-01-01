"""Unit tests for zero-leakage IEEE-CIS UID/velocity features and ZenEngine transaction rules."""
from __future__ import annotations

import pandas as pd

from riskguard.config import load_yaml
from riskguard.gateway.zen_rules import ZenRuleEngineAdapter
from riskguard.scenarios.ieee_cis.features import (
    EntityStatsEncoder,
    add_base_time_and_uid_features,
    compute_causal_uid_velocity,
)


def _toy_ieee_df() -> pd.DataFrame:
    return pd.DataFrame({
        "TransactionID": [1, 2, 3, 4],
        "TransactionDT": [1000.0, 2000.0, 3000.0, 100000.0],
        "TransactionAmt": [100.50, 500.00, 300.25, 200.00],
        "card1": [1000, 1000, 1000, 2000],
        "addr1": [200, 200, 200, 300],
        "D1": [0.0, 0.0, 0.0, 5.0],
        "P_emaildomain": ["gmail.com", "gmail.com", "gmail.com", "yahoo.com"],
        "R_emaildomain": ["gmail.com", None, "hotmail.com", "yahoo.com"],
        "ProductCD": ["W", "W", "C", "W"],
        "card4": ["visa", "visa", "mastercard", "visa"],
        "card6": ["debit", "debit", "credit", "debit"],
    })


def test_causal_uid_velocity_and_zero_leak_encoder() -> None:
    df = _toy_ieee_df()
    df = add_base_time_and_uid_features(df)
    df = compute_causal_uid_velocity(df)
    # First tx for UID has 0 prior tx; second has 1; third has 2 (never sees future!)
    assert list(df["uid_tx_cnt_1h"]) == [0.0, 1.0, 2.0, 0.0]
    assert df["amt_cents"].iloc[0] == 0.5
    assert df["amt_is_whole"].iloc[1] == 1.0
    assert df["email_match"].iloc[0] == 1.0 and df["email_match"].iloc[2] == 0.0

    enc = EntityStatsEncoder.fit(df.iloc[:3])
    Xt = enc.transform(df.iloc[3:])
    # Unseen card/uid gets safe 0.0 frequency encoding (never leaks row 4)
    assert float(Xt["uid_fe"].iloc[0]) == 0.0
    assert float(Xt["card1_fe"].iloc[0]) == 0.0


def test_ieee_zen_rules_compile_and_fire() -> None:
    rules = load_yaml("configs/ieee_hard_rules_v1.yaml")
    adapter = ZenRuleEngineAdapter(rules)
    hits = adapter.evaluate({"uid_tx_cnt_1h": 5.0, "TransactionAmt": 300.0, "amt_to_uid_mean": 6.0})
    hit_ids = {h["rule_id"] for h in hits}
    assert "RC_IEEE_BURST_HIGH_AMT" in hit_ids
    assert "RC_IEEE_AMT_SPIKE" in hit_ids
    assert adapter.evaluate({"uid_tx_cnt_1h": 1.0, "TransactionAmt": 40.0, "amt_to_uid_mean": 1.2}) == []
