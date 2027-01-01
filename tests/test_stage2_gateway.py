"""Unit tests for Stage 2: decision_core 6-level priority, FastAPI idempotency/409/KillSwitch/overrides & replay."""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import yaml
from fastapi.testclient import TestClient

from riskguard.data.shared_features import transform_batch_df
from riskguard.gateway.api import GatewayContext, create_app
from riskguard.gateway.decision_core import PolicyParams, decide_single
from riskguard.modeling.challenger import MonotoneLightGBMChallenger
from riskguard.modeling.eval_frontier import (
    apply_policy_batch,
    compute_cbpe,
    compute_funnel_and_friction,
)
from riskguard.modeling.scorecard import PDOScorecard


def _base_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "customer_age": 35,
        "income": 0.6,
        "name_email_similarity": 0.7,
        "prev_address_months_count": 36.0,
        "current_address_months_count": 24.0,
        "days_since_request": 0.5,
        "intended_balcon_amount": -1.0,
        "payment_type": "AA",
        "zip_count_4w": 500.0,
        "velocity_6h": 2000.0,
        "velocity_24h": 3000.0,
        "velocity_4w": 4000.0,
        "bank_branch_count_8w": 5.0,
        "date_of_birth_distinct_emails_4w": 2.0,
        "employment_status": "CA",
        "credit_risk_score": 120.0,
        "email_is_free": 0.0,
        "housing_status": "BA",
        "phone_home_valid": 1.0,
        "phone_mobile_valid": 1.0,
        "bank_months_count": 12.0,
        "has_other_cards": 1.0,
        "proposed_credit_limit": 200.0,
        "foreign_request": 0.0,
        "source": "INTERNET",
        "session_length_in_minutes": 6.0,
        "device_os": "windows",
        "keep_alive_session": 1.0,
        "device_distinct_emails_8w": 1.0,
        "vel_spike_6h_4w": 0.5,
    }
    row.update(overrides)
    return row


def _sample_rules() -> dict[str, object]:
    return {
        "version": "rules-test-v1",
        "aggregation": "DENY_OVERRIDES",
        "rules": [
            {
                "id": "R_HARD_REJ",
                "priority": 10,
                "depends_on": [],
                "enabled": True,
                "status": "approved",
                "action": "reject",
                "reason_code": "RC_RULE_FOREIGN_VEL",
                "conditions": {"foreign_request": 1, "vel_spike_6h_4w_gt": 2.0},
            },
            {
                "id": "R_SOFT_REV",
                "priority": 20,
                "depends_on": [],
                "enabled": True,
                "status": "approved",
                "action": "manual_review",
                "reason_code": "RC_RULE_DEVICE_MULTI_EMAIL",
                "conditions": {"device_distinct_emails_8w_ge": 2, "name_email_similarity_lt": 0.2},
            },
        ],
    }


def test_decision_core_6_level_priority_and_batch_equivalence() -> None:
    rules = _sample_rules()
    pol_overlap = PolicyParams(tau_rej=0.50, tau_rev=0.20, tau_step=0.05, q0=0.08, q1=0.99, min_product_limit=190.0)
    # P0 hard rule reject (non-appealable)
    d0 = decide_single(
        features=_base_row(foreign_request=1.0, vel_spike_6h_4w=3.5),
        champion_prob=0.01, challenger_prob=0.01, rule_config=rules, policy=pol_overlap,
    )
    assert d0.action == "reject" and d0.appeal_eligibility == "HARD_REJECT_NO_APPEAL" and d0.priority_level == "P0_HARD_RULE_REJECT"

    # P1 conformal EMPTY defensive fallback (gap regime q0+q1 < 1)
    pol_gap = PolicyParams(tau_rej=0.80, tau_rev=0.60, tau_step=0.10, q0=0.20, q1=0.30, min_product_limit=190.0)
    d1 = decide_single(
        features=_base_row(), champion_prob=0.50, challenger_prob=0.50, rule_config=rules, policy=pol_gap,
    )
    assert d1.action == "manual_review" and d1.conformal_set == "EMPTY" and "RC_CONFORMAL_EMPTY_SET" in d1.reason_codes

    # P2 tau reject
    d2 = decide_single(features=_base_row(), champion_prob=0.60, challenger_prob=0.55, rule_config=rules, policy=pol_overlap)
    assert d2.action == "reject" and d2.appeal_eligibility == "SOFT_REVIEW_APPEALABLE"

    # P3 tau review
    d3 = decide_single(features=_base_row(), champion_prob=0.25, challenger_prob=0.25, rule_config=rules, policy=pol_overlap)
    assert d3.action == "manual_review" and d3.limit_multiplier == 0.0

    # P4 step_up_cap clamped by min_product_limit=190.0 when proposed_credit_limit=200.0
    d4 = decide_single(
        features=_base_row(proposed_credit_limit=200.0),
        champion_prob=0.02, challenger_prob=0.03, rule_config=rules, policy=pol_overlap,
    )
    assert d4.action == "step_up_cap" and d4.conformal_set == "{0,1}" and d4.effective_limit == 190.0

    # P5 approve (0 LLM cost)
    d5 = decide_single(features=_base_row(), champion_prob=0.005, challenger_prob=0.005, rule_config=rules, policy=pol_overlap)
    assert d5.action == "approve" and d5.needs_llm_triage is False and d5.effective_limit == 200.0

    # Soft rule floor escalates approve -> manual_review
    d_soft = decide_single(
        features=_base_row(device_distinct_emails_8w=2.0, name_email_similarity=0.1),
        champion_prob=0.005, challenger_prob=0.005, rule_config=rules, policy=pol_overlap,
    )
    assert d_soft.action == "manual_review"

    # Verify batch helper matches decide_single exactly
    rows = [
        _base_row(foreign_request=1.0, vel_spike_6h_4w=3.5),
        _base_row(),
        _base_row(device_distinct_emails_8w=2.0, name_email_similarity=0.1),
        _base_row(),
    ]
    probs = np.array([0.01, 0.55, 0.005, 0.005])
    acts_b, csets_b, _ = apply_policy_batch(pd.DataFrame(rows), probs, probs, rules, pol_overlap)
    for i, r in enumerate(rows):
        d = decide_single(features=r, champion_prob=probs[i], challenger_prob=probs[i], rule_config=rules, policy=pol_overlap)
        assert acts_b[i] == d.action and csets_b[i] == d.conformal_set


def test_cbpe_and_friction_matrix_math() -> None:
    p = np.array([0.9, 0.7, 0.2, 0.05])
    flagged = np.array([True, True, False, False])
    y = np.array([1, 0, 1, 0])
    cbpe = compute_cbpe(p, flagged, y_true=y, ref_prior=0.25)
    assert abs(cbpe["estimated"]["tp"] - 1.6) < 1e-6
    assert abs(cbpe["estimated"]["fp"] - 0.4) < 1e-6
    assert cbpe["label_shift"]["prior_ratio"] == 2.0

    fun = compute_funnel_and_friction(
        np.array(["approve", "step_up_cap", "manual_review", "reject"]),
        y, np.array([200.0, 200.0, 500.0, 1000.0]),
        min_product_limit=190.0, step_up_multiplier=0.5,
    )
    assert len(fun["friction_matrix_3x3"]) == 9
    assert all(0.0 <= cell["retained_good_rate"] <= 1.0 for cell in fun["friction_matrix_3x3"])


def test_fastapi_idempotency_409_kill_switch_redaction_override_and_replay(tmp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(7)
    n = 600
    df = pd.DataFrame([_base_row() for _ in range(n)])
    df["credit_risk_score"] = rng.normal(120, 50, size=n)
    df["name_email_similarity"] = rng.uniform(0, 1, size=n)
    df["proposed_credit_limit"] = rng.choice([200.0, 500.0, 1000.0], size=n)
    df["foreign_request"] = rng.binomial(1, 0.15, size=n)
    df["month"] = rng.choice([0, 1, 2, 3], size=n)
    logit = -2.0 + 0.015 * (df["credit_risk_score"] - 120) - 1.8 * df["name_email_similarity"] + 1.0 * df["foreign_request"]
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit)))

    X = transform_batch_df(df, include_protected=False)
    champ = PDOScorecard.fit(X, y, min_iv=0.02)
    chall = MonotoneLightGBMChallenger.fit(X, y, df["month"].to_numpy(), X.iloc[:200], y[:200], n_estimators=40)

    rules_path = tmp_path / "rules.yaml"
    rules_path.write_text(yaml.safe_dump(_sample_rules(), sort_keys=False), encoding="utf-8")
    ks_path = tmp_path / "kill_switch.yaml"
    ks_path.write_text(yaml.safe_dump({"mode": "normal", "llm_triage_enabled": False}), encoding="utf-8")
    db_path = tmp_path / "audit.db"
    pol = PolicyParams(tau_rej=0.50, tau_rev=0.20, tau_step=0.05, q0=0.05, q1=0.98)

    ctx = GatewayContext(
        db_path=db_path, champion=champ, challenger=chall, policy=pol, rules_path=rules_path, kill_switch_path=ks_path,
    )
    app = create_app(ctx)
    from tests.conftest import make_test_auth_headers
    client = TestClient(app, headers=make_test_auth_headers("risk_officer", "gw_officer"))

    assert client.get("/v1/health").json()["foreign_keys_enabled"] is True

    raw = _base_row(email="secret@example.com", raw_ip="10.0.0.1")
    r1 = client.post("/v1/risk/evaluate", json={"idempotency_key": "k-1", "request_month": 6, "features": raw})
    assert r1.status_code == 200
    b1 = r1.json()
    assert "email" in b1["redacted_fields"] and "raw_ip" in b1["redacted_fields"]

    # Same key + same features -> 200 replay
    r2 = client.post("/v1/risk/evaluate", json={"idempotency_key": "k-1", "request_month": 6, "features": raw})
    assert r2.status_code == 200 and r2.headers.get("X-Idempotent-Replay") == "true"
    assert r2.json()["decision_id"] == b1["decision_id"]

    # Same key + different features -> 409 Conflict
    raw_diff = dict(raw)
    raw_diff["credit_risk_score"] = 999.0
    r3 = client.post("/v1/risk/evaluate", json={"idempotency_key": "k-1", "request_month": 6, "features": raw_diff})
    assert r3.status_code == 409

    # Hot-switch Kill Switch to rules_only
    ks_path.write_text(yaml.safe_dump({"mode": "rules_only", "llm_triage_enabled": False}), encoding="utf-8")
    r_ks = client.post("/v1/risk/evaluate", json={"idempotency_key": "k-ks", "request_month": 6, "features": raw})
    assert r_ks.status_code == 200 and r_ks.json()["action"] == "manual_review" and r_ks.json()["kill_switch_mode"] == "rules_only"

    # Append-only override works and persists
    r_ov = client.post(
        "/v1/risk/overrides",
        json={"decision_id": b1["decision_id"], "new_action": "reject", "reviewer_id": "rev1", "reason_code": "CONFIRMED_FRAUD", "reason": "manual escalation"},
    )
    assert r_ov.status_code == 200 and r_ov.json()["append_only"] is True

    # Verify low-risk fast close on approve + default triage_runner wiring on non-approve
    from riskguard.gateway.api import _build_default_triage_runner

    ks_path.write_text(yaml.safe_dump({"mode": "normal", "llm_triage_enabled": True}), encoding="utf-8")
    ctx.triage_runner = _build_default_triage_runner(champ, chall)
    r_tr_low = client.post(f"/v1/risk/cases/{b1['decision_id']}/triage")
    assert r_tr_low.status_code == 200
    assert r_tr_low.json()["fast_closed"] is True and r_tr_low.json()["llm_called"] is False

    r_tr_rev = client.post(f"/v1/risk/cases/{r_ks.json()['decision_id']}/triage")
    assert r_tr_rev.status_code == 200
    tr_rev_body = r_tr_rev.json()
    assert tr_rev_body["verifier_passed"] is True and tr_rev_body["needs_human_review"] is True

    # Replay CLI verifies stored decisions deterministically
    import json

    champ.save(tmp_path / "champ.json")
    chall.save(tmp_path / "chall")


    # Direct replay against tmp files using absolute override isn't needed for _load_frozen relative paths;
    # validate exact row re-evaluation with matching decision_core directly on db_path:
    rows = ctx.conn.execute("SELECT * FROM decisions ORDER BY created_at").fetchall()
    for row in rows:
        feat = json.loads(row["features_json"])
        cr = champ.predict_single(feat)
        ch = chall.predict_single(feat, include_shap=False)
        dr = decide_single(
            features=feat, champion_prob=cr["prob"], challenger_prob=ch["prob"],
            rule_config=_sample_rules(), policy=pol, kill_switch_mode=row["kill_switch_mode"],
        )
        assert dr.action == row["action"]
        assert abs(cr["score"] - float(row["champion_score"])) < 1e-6
        assert abs(ch["prob"] - float(row["challenger_prob"])) < 1e-6
