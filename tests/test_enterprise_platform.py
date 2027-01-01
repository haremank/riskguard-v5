"""Comprehensive tests for enterprise audit fixes (F-01..F-16) and OSS integrations."""
from __future__ import annotations

import pathlib
import sqlite3
from datetime import UTC, datetime

import jwt
import numpy as np
import pytest
from fastapi.testclient import TestClient

from riskguard.agents.verifier import verify_triage_output
from riskguard.config import REPO_ROOT
from riskguard.gateway.api import GatewayContext, create_app
from riskguard.gateway.decision_core import PolicyParams, decide_single
from riskguard.gateway.platform_runtime import (
    compute_windowed_stats,
    evaluate_circuit_breakers,
)
from riskguard.gateway.rule_guards import redact_audit_payload
from riskguard.gateway.zen_rules import ZenRuleEngineAdapter
from riskguard.modeling.challenger import MonotoneLightGBMChallenger
from riskguard.modeling.eval_frontier import lock_three_thresholds_on_m6
from riskguard.modeling.scorecard import PDOScorecard


def _make_sample_row() -> dict:
    return {
        "income": 0.5,
        "name_email_similarity": 0.12,
        "prev_address_months_count": 12,
        "current_address_months_count": 24,
        "customer_age": 35,
        "days_since_request": 1.0,
        "intended_balcon_amount": -1.0,
        "payment_type": "AA",
        "zip_count_4w": 500,
        "velocity_6h": 1000.0,
        "velocity_24h": 2000.0,
        "velocity_4w": 4000.0,
        "bank_branch_count_8w": 1,
        "date_of_birth_distinct_emails_4w": 5,
        "employment_status": "CA",
        "credit_risk_score": 150,
        "email_is_free": 1,
        "housing_status": "BA",
        "phone_home_valid": 1,
        "phone_mobile_valid": 1,
        "bank_months_count": 10,
        "has_other_cards": 0,
        "proposed_credit_limit": 500.0,
        "foreign_request": 0,
        "source": "INTERNET",
        "session_length_in_minutes": 5.0,
        "device_os": "linux",
        "keep_alive_session": 1,
        "device_distinct_emails_8w": 2,
    }


def _rules_with_hard_reject() -> dict:
    return {
        "version": "rules-test-ent",
        "aggregation": "DENY_OVERRIDES",
        "rules": [
            {
                "id": "RC_RULE_HARD_REJ",
                "priority": 10,
                "depends_on": [],
                "enabled": True,
                "status": "approved",
                "action": "reject",
                "reason_code": "RC_RULE_HARD_REJ",
                "conditions": {"foreign_request": 1, "vel_spike_6h_4w_gt": 2.0},
            },
            {
                "id": "RC_RULE_DEVICE_MULTI_EMAIL",
                "priority": 20,
                "depends_on": [],
                "enabled": True,
                "status": "approved",
                "action": "manual_review",
                "reason_code": "RC_RULE_DEVICE_MULTI_EMAIL",
                "conditions": {"device_distinct_emails_8w_ge": 2, "name_email_similarity_lt": 0.24},
            },
        ],
    }


def _build_ctx(tmp_path: pathlib.Path, *, cp_gray_triggers: bool = False) -> GatewayContext:
    champ_p = REPO_ROOT / "reports" / "artifacts" / "champion_no_age.json"
    if not champ_p.exists():
        pytest.skip("Requires local trained BAF artifact (download Base.csv via scripts/download_baf.py and run train_stage1)")
    champ = PDOScorecard.load(champ_p)
    chall = MonotoneLightGBMChallenger.load(REPO_ROOT / "reports" / "artifacts" / "challenger_no_age")
    rules_path = tmp_path / "rules.yaml"
    import yaml

    rules_path.write_text(yaml.safe_dump(_rules_with_hard_reject()), encoding="utf-8")
    ks_path = tmp_path / "ks.yaml"
    ks_path.write_text(
        yaml.safe_dump({
            "mode": "normal",
            "llm_triage_enabled": False,
            "circuit_breakers": {
                "p0_realtime_15m": {
                    "max_p99_latency_ms": 200,
                    "max_conformal_empty_rate": 0.005,
                    "min_agent_verifier_pass_rate": 0.95,
                    "max_llm_fallback_rate": 0.20,
                }
            },
        }),
        encoding="utf-8",
    )
    pol = PolicyParams(
        tau_rej=0.166667,
        tau_rev=0.080740,
        tau_step=0.019608,
        q0=0.038213,
        q1=0.996358,
        cp_gray_zone_triggers_step_up=cp_gray_triggers,
        champion_tau_rej=0.20,
        champion_tau_rev=0.09,
        champion_tau_step=0.02,
        champion_q0=0.05,
        champion_q1=0.99,
        policy_version="policy-m6-v2",
    )
    return GatewayContext(
        db_path=tmp_path / "ent.db",
        champion=champ,
        challenger=chall,
        policy=pol,
        rules_path=rules_path,
        kill_switch_path=ks_path,
    )


def test_f02_tau_step_unmasked_and_f09_champion_fallback() -> None:
    rules = _rules_with_hard_reject()
    feats = _make_sample_row()
    feats["device_distinct_emails_8w"] = 1
    pol_v2 = PolicyParams(
        tau_rej=0.166667,
        tau_rev=0.080740,
        tau_step=0.019608,
        q0=0.038213,
        q1=0.996358,
        cp_gray_zone_triggers_step_up=False,
        champion_tau_rej=0.25,
        champion_tau_rev=0.12,
        champion_tau_step=0.03,
        champion_q0=0.05,
        champion_q1=0.99,
    )
    # p=0.01 is inside {0,1} ([0.00364, 0.03821]) yet BELOW tau_step=0.01961 -> approve with gray-zone tag!
    res = decide_single(features=feats, champion_prob=0.005, challenger_prob=0.01, rule_config=rules, policy=pol_v2)
    assert res.action == "approve"
    assert res.conformal_set == "{0,1}"
    assert "RC_CONFORMAL_GRAY_ZONE" in res.reason_codes

    # champion_only uses independent champion thresholds (0.18 < champion_tau_rej=0.25 -> manual_review, NOT reject)
    res_ch = decide_single(
        features=feats, champion_prob=0.18, challenger_prob=0.99, rule_config=rules, policy=pol_v2, kill_switch_mode="champion_only"
    )
    assert res_ch.action == "manual_review"
    # champion_prob=0.02 is inside [0.01, 0.05] -> properly emits {0,1}
    res_ch_gz = decide_single(
        features=feats, champion_prob=0.02, challenger_prob=0.99, rule_config=rules, policy=pol_v2, kill_switch_mode="champion_only"
    )
    assert res_ch_gz.conformal_set == "{0,1}"


def test_f08_capacity_lock_reserves_soft_rule_budget() -> None:
    rng = np.random.default_rng(7)
    n = 1000
    p = rng.uniform(0.0, 0.15, size=n)
    y = (rng.uniform(0, 1, size=n) < p).astype(np.int64)
    soft_rev = np.zeros(n, dtype=bool)
    soft_rev[:8] = True  # 0.8% reserved by soft rules
    cfg = {
        "thresholds": {
            "default_review_capacity": 0.02,
            "min_precision_reject": 0.90,  # unachievable -> explicit flag
            "r_reject": 5.0,
            "r_step_up": 50.0,
            "review_capacities": [0.02],
            "cost_ratios_sweep": [5, 50],
        }
    }
    res = lock_three_thresholds_on_m6(
        y, p, 0.04, 0.996, cfg, rule_review_mask=soft_rev, include_gray_zone_in_step_up=False
    )
    assert res["actual_m6_total_review_share"] <= 0.02
    assert res["rej_precision_target_met"] is False
    assert res["policy_constraint_violated"] is True
    assert res["rule_review_reserved_count"] == 8


def test_f01_auth_rbac_f06_override_f07_hmac_f10_replay_f12_metrics(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _build_ctx(tmp_path)
    app = create_app(ctx)
    client = TestClient(app)

    # F-07 HMAC redaction (never unsalted sha256:)
    cleaned, redacted = redact_audit_payload({"email": "alice@example.com", "income": 0.5})
    assert redacted == ["email"]
    assert cleaned["email"].startswith("hmac256:")

    # F-01: enforce auth/RBAC when enabled
    secret = "test-jwt-secret-key-at-least-32-bytes-long!"
    monkeypatch.setenv("RISKGUARD_AUTH_REQUIRED", "true")
    monkeypatch.setenv("RISKGUARD_JWT_SECRET", secret)
    monkeypatch.setenv("RISKGUARD_SERVICE_API_KEY", "svc-key-123")

    assert client.post("/v1/risk/evaluate", json={"idempotency_key": "k0", "features": _make_sample_row()}).status_code == 401

    svc_hdr = {"X-API-Key": "svc-key-123"}
    import time as _t
    _exp = int(_t.time()) + 3600
    analyst_tok = jwt.encode({"sub": "alice_analyst", "role": "analyst", "exp": _exp, "jti": "j_a1"}, secret, algorithm="HS256")
    officer_tok = jwt.encode({"sub": "bob_officer", "role": "risk_officer", "exp": _exp, "jti": "j_o1"}, secret, algorithm="HS256")

    # F-10: invalid feature returns 422 instead of 500
    bad_feat = _make_sample_row()
    bad_feat["credit_risk_score"] = "not-a-number"
    assert client.post("/v1/risk/evaluate", json={"idempotency_key": "bad1", "features": bad_feat}, headers=svc_hdr).status_code == 422

    # F-10: first response & idempotent replay match all 5 previously dropped fields!
    row = _make_sample_row()
    r1 = client.post("/v1/risk/evaluate", json={"idempotency_key": "idem_eq_1", "features": row}, headers=svc_hdr)
    r2 = client.post("/v1/risk/evaluate", json={"idempotency_key": "idem_eq_1", "features": row}, headers=svc_hdr)
    assert r1.status_code == 200 and r2.status_code == 200
    b1, b2 = r1.json(), r2.json()
    assert b2["idempotent_replay"] is True
    for key in ("appeal_eligibility", "effective_limit", "priority_level", "hard_rule_hits", "champion_prob"):
        assert b1[key] == b2[key]

    # F-06: hard reject override forbidden (409)
    hr_row = _make_sample_row()
    hr_row["foreign_request"] = 1
    hr_row["velocity_6h"] = 10000.0
    hr_row["velocity_4w"] = 1000.0
    r_hr = client.post("/v1/risk/evaluate", json={"idempotency_key": "hr1", "features": hr_row}, headers=svc_hdr)
    assert r_hr.status_code == 200 and r_hr.json()["appeal_eligibility"] == "HARD_REJECT_NO_APPEAL"
    r_ovr_hr = client.post(
        "/v1/risk/overrides",
        json={"decision_id": r_hr.json()["decision_id"], "new_action": "approve", "reviewer_id": "spoof", "reason_code": "POLICY_EXCEPTION", "reason": "try"},
        headers={"Authorization": f"Bearer {analyst_tok}"},
    )
    assert r_ovr_hr.status_code == 409

    # F-06: multi-step override chains old_action AND F-01 uses JWT sub instead of spoofed reviewer_id
    did = b1["decision_id"]
    o1 = client.post(
        "/v1/risk/overrides",
        json={"decision_id": did, "new_action": "step_up_cap", "reviewer_id": "spoofed", "reason_code": "HIGH_VALUE_ESCALATION", "reason": "step1"},
        headers={"Authorization": f"Bearer {analyst_tok}"},
    )
    assert o1.status_code == 200 and o1.json()["reviewer_id"] == "alice_analyst"
    o2 = client.post(
        "/v1/risk/overrides",
        json={"decision_id": did, "new_action": "approve", "reviewer_id": "spoofed", "reason_code": "VERIFIED_DOCS", "reason": "step2"},
        headers={"Authorization": f"Bearer {officer_tok}"},
    )
    assert o2.status_code == 200 and o2.json()["old_action"] == "step_up_cap" and o2.json()["reviewer_id"] == "bob_officer"

    # F-01: analyst cannot evaluate circuit breakers or approve rules (403)
    assert client.post("/v1/platform/circuit-breakers/evaluate", headers={"Authorization": f"Bearer {analyst_tok}"}).status_code == 403

    # F-12: kill_switch_disabled triage writes verifier_passed=NULL (never inflates pass rate)
    t_res = client.post(f"/v1/risk/cases/{did}/triage", headers=svc_hdr)
    assert t_res.status_code == 200
    stats = compute_windowed_stats(ctx.conn, ctx.db_lock, window_minutes=15)
    assert stats["agent_verifier_pass_rate"] is None

    # F-04: Circuit breaker evaluation + Prometheus /metrics endpoint
    cb_res = client.post(
        "/v1/platform/circuit-breakers/evaluate?apply_override=true",
        headers={"Authorization": f"Bearer {officer_tok}"},
    )
    assert cb_res.status_code == 200
    metrics_resp = client.get("/metrics", headers=svc_hdr)
    assert metrics_resp.status_code == 200 and "riskguard_decisions_total" in metrics_resp.text


def test_f03_approved_rule_immutable_trigger(tmp_path: pathlib.Path) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.conn.execute(
        """
        INSERT INTO rule_candidates (
            rule_id, rule_version, expression_yaml, expression_sha256,
            source_month, sandbox_month, status
        ) VALUES ('R_LOCK_1', 'v1', 'a: 1', 'sha_a', 5, 6, 'pending_human_approval')
        """
    )
    ctx.conn.execute(
        "UPDATE rule_candidates SET status='approved', decided_by='bob', decided_reason='ok', decided_at=? WHERE rule_id='R_LOCK_1'",
        (datetime.now(UTC).isoformat(),),
    )
    with pytest.raises(sqlite3.IntegrityError, match="RULE_IMMUTABLE_VIOLATION"):
        ctx.conn.execute("UPDATE rule_candidates SET status='rejected' WHERE rule_id='R_LOCK_1'")


def test_f04_circuit_breaker_trips_on_high_latency(tmp_path: pathlib.Path) -> None:
    ctx = _build_ctx(tmp_path)
    now = datetime.now(UTC).isoformat()
    ctx.conn.execute(
        """
        INSERT INTO decisions (
            decision_id, idempotency_key, request_month, features_json, feature_sha256,
            model_version, rule_version, policy_version, champion_score, challenger_prob,
            conformal_set, action, limit_multiplier, reason_codes_json, kill_switch_mode,
            latency_ms, trace_id, created_at
        ) VALUES ('d_slow', 'k_slow', 6, '{}', 'sha', 'm', 'r', 'p', 500.0, 0.1,
                  '{0}', 'approve', 1.0, '[]', 'normal', 450.0, 'tr_1', ?)
        """,
        (now,),
    )
    res = evaluate_circuit_breakers(
        ctx.conn, ctx.db_lock, kill_switch_path=ctx.kill_switch_path,
        current_mode="normal", llm_triage_enabled=True, window_minutes=15, apply_override=True,
    )
    assert res["tripped"] is True
    assert res["recommended_mode"] == "champion_only"
    cnt = ctx.conn.execute("SELECT COUNT(*) FROM circuit_breaker_events").fetchone()[0]
    assert cnt == 1


def test_f13_verifier_blocks_null_mismatch_nonlist_and_en_nl() -> None:
    ctx_d = {"decision_id": "dec_expected", "challenger_prob": 0.25, "champion_score": 410.0}
    attrs = {"champion_top_negative_factors": [{"feature": "credit_risk_score"}], "challenger_top_shap_factors": []}
    clauses = [{"code": "RC_SHAP_RISK_FACTOR"}]
    bad = {
        "decision_id": "dec_wrong",
        "recommended_action": "reject",
        "needs_human_review": True,
        "summary": "Applicant appears elderly with low salary.",
        "cited_policy_codes": ["RC_SHAP_RISK_FACTOR"],
        "cited_features": "credit_risk_score",
        "evidence_points": ["signal"],
        "reported_challenger_prob": None,
        "reported_champion_score": 410.0,
    }
    ok, errs = verify_triage_output(bad, decision_ctx=ctx_d, attributions=attrs, valid_clauses=clauses, aida_required=False)
    assert ok is False
    joined = " | ".join(errs)
    assert "DECISION_ID_MISMATCH" in joined
    assert "PROB_MISSING" in joined
    assert "FEATURE_LIST_INVALID" in joined
    assert "SENSITIVE_ATTR_LEAK_EN" in joined


def test_zen_engine_matches_hard_rules() -> None:
    rules = _rules_with_hard_reject()
    adapter = ZenRuleEngineAdapter(rules)
    row_hit = {"device_distinct_emails_8w": 3, "name_email_similarity": 0.1, "foreign_request": 0, "vel_spike_6h_4w": 0.5}
    row_miss = {"device_distinct_emails_8w": 1, "name_email_similarity": 0.9, "foreign_request": 0, "vel_spike_6h_4w": 0.5}
    hits = adapter.evaluate(row_hit)
    assert [h["rule_id"] for h in hits] == ["RC_RULE_DEVICE_MULTI_EMAIL"]
    assert adapter.evaluate(row_miss) == []
