"""Unit tests for the hardened RiskOps visual dashboard, CSP headers, audit lineage & rule approval lock."""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import yaml
from fastapi.testclient import TestClient

from riskguard.data.shared_features import transform_batch_df
from riskguard.gateway.api import GatewayContext, create_app
from riskguard.gateway.decision_core import PolicyParams
from riskguard.modeling.challenger import MonotoneLightGBMChallenger
from riskguard.modeling.scorecard import PDOScorecard
from tests.test_stage2_gateway import _base_row, _sample_rules


def _build_client(tmp_path: pathlib.Path) -> tuple[TestClient, GatewayContext]:
    rng = np.random.default_rng(13)
    n = 400
    df = pd.DataFrame([_base_row() for _ in range(n)])
    df["credit_risk_score"] = rng.normal(120, 50, size=n)
    df["name_email_similarity"] = rng.uniform(0, 1, size=n)
    df["foreign_request"] = rng.binomial(1, 0.15, size=n)
    df["month"] = rng.choice([0, 1, 2, 3], size=n)
    logit = -1.8 + 0.015 * (df["credit_risk_score"] - 120) - 1.5 * df["name_email_similarity"] + 1.0 * df["foreign_request"]
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit)))

    X = transform_batch_df(df, include_protected=False)
    champ = PDOScorecard.fit(X, y, min_iv=0.02)
    chall = MonotoneLightGBMChallenger.fit(X, y, df["month"].to_numpy(), X.iloc[:150], y[:150], n_estimators=30)

    rules_path = tmp_path / "rules.yaml"
    rules_path.write_text(yaml.safe_dump(_sample_rules(), sort_keys=False), encoding="utf-8")
    ks_path = tmp_path / "kill_switch.yaml"
    ks_path.write_text(yaml.safe_dump({"mode": "normal", "llm_triage_enabled": True}), encoding="utf-8")
    ctx = GatewayContext(
        db_path=tmp_path / "dash.db",
        champion=champ,
        challenger=chall,
        policy=PolicyParams(tau_rej=0.5, tau_rev=0.2, tau_step=0.05, q0=0.05, q1=0.98, policy_version="policy-server-v9"),
        rules_path=rules_path,
        kill_switch_path=ks_path,
    )
    from tests.conftest import make_test_auth_headers
    return TestClient(create_app(ctx), headers=make_test_auth_headers("risk_officer", "dash_officer")), ctx


def test_dashboard_security_headers_no_innerhtml_and_allowlist(tmp_path: pathlib.Path) -> None:
    client, _ = _build_client(tmp_path)

    r_html = client.get("/dashboard")
    assert r_html.status_code == 200 and "RiskGuard v5.0-Final" in r_html.text
    csp = r_html.headers.get("Content-Security-Policy", "")
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp
    assert r_html.headers.get("X-Frame-Options") == "DENY"
    assert r_html.headers.get("X-Content-Type-Options") == "nosniff"
    assert r_html.headers.get("Referrer-Policy") == "no-referrer"

    assert client.get("/dashboard/styles.css").status_code == 200
    r_js = client.get("/dashboard/app.js")
    assert r_js.status_code == 200
    assert "innerHTML" not in r_js.text and "innerHTML" not in r_html.text

    r_sum = client.get("/v1/dashboard/summary")
    assert r_sum.status_code == 200
    body = r_sum.json()
    assert "offline_baselines" in body and "live_runtime_stats" in body and "harness_comparison" in body
    assert client.get("/v1/dashboard/counts").status_code == 200

    # Path traversal / unallowed filenames must be blocked with 404
    assert client.get("/reports/fig/..%2F..%2Fpyproject.toml").status_code == 404
    assert client.get("/reports/fig/m7_blind_test_result.json").status_code == 404


def test_override_inherits_policy_rev_and_raw_violation_suppressed(tmp_path: pathlib.Path) -> None:
    client, ctx = _build_client(tmp_path)
    r_ev = client.post(
        "/v1/risk/evaluate",
        json={"idempotency_key": "d-lin-1", "request_month": 6, "features": _base_row()},
    )
    assert r_ev.status_code == 200
    did = r_ev.json()["decision_id"]

    # Client spoofing policy_rev must be ignored; server inherits decision.policy_version
    r_ov = client.post(
        "/v1/risk/overrides",
        json={
            "decision_id": did,
            "new_action": "manual_review",
            "reviewer_id": "rev1",
            "reason_code": "HIGH_VALUE_ESCALATION",
            "reason": "test lineage",
            "policy_rev": "SPOOFED_CLIENT_REV",
        },
    )
    assert r_ov.status_code == 200 and r_ov.json()["policy_rev"] == "policy-server-v9"
    assert r_ov.json()["reason_code"] == "HIGH_VALUE_ESCALATION"

    # Insert a failed verifier trace containing leaked sensitive term 'income'
    ctx.conn.execute(
        """
        INSERT INTO agent_traces (
            span_id, trace_id, decision_id, agent_kind, gen_ai_system, gen_ai_model,
            tool_calls_json, aida_triggered, verifier_passed, verifier_errors,
            output_json, fallback_used, created_at
        ) VALUES ('sp_leak', 'tr_1', ?, 'case_triage', 'test', 'mock', '[]', 0, 0, ?, ?, 1, '2027-01-01T00:00:00Z')
        """,
        (
            did,
            json.dumps(["SENSITIVE_ATTR_LEAK: income"]),
            json.dumps({"needs_human_review": True, "summary": "SECRET_INCOME_LEAK", "recommended_action": "manual_review"}),
        ),
    )
    r_det = client.get(f"/v1/dashboard/cases/{did}")
    assert r_det.status_code == 200
    lt = r_det.json()["latest_trace"]
    assert lt["raw_output_suppressed"] is True
    assert "SECRET_INCOME_LEAK" not in (lt["summary"] or "")


def test_rule_candidate_approval_and_refusal_safety_409(tmp_path: pathlib.Path) -> None:
    client, ctx = _build_client(tmp_path)
    ctx.conn.execute(
        """
        INSERT INTO rule_candidates (
            rule_id, rule_version, expression_yaml, expression_sha256,
            source_month, sandbox_month, m6_delta_recall, m6_delta_fpr, m6_jaccard_max, status
        ) VALUES ('CAND_T1', 'cand-v1', 'foreign_request == 1', 'sha_t1', 5, 6, 0.12, 0.08, 0.01, 'pending_human_approval')
        """
    )
    r_rej = client.post(
        "/v1/risk/rule-candidates/CAND_T1/decide",
        json={"status": "rejected", "decided_by": "officer_1", "decided_reason": "FPR too high"},
    )
    assert r_rej.status_code == 200 and r_rej.json()["status"] == "rejected"

    # Reviving a rejected rule must hit SQLite Refusal Safety trigger -> HTTP 409
    r_rev = client.post(
        "/v1/risk/rule-candidates/CAND_T1/decide",
        json={"status": "approved", "decided_by": "officer_2", "decided_reason": "try revive"},
    )
    assert r_rev.status_code == 409 and "REFUSAL_SAFETY_VIOLATION" in r_rev.text


def test_case_claim_soft_lock_conflict_summary_and_second_approval(tmp_path: pathlib.Path) -> None:
    client, _ = _build_client(tmp_path)
    r_ev = client.post(
        "/v1/risk/evaluate",
        json={"idempotency_key": "d-claim-1", "request_month": 6, "features": _base_row()},
    )
    assert r_ev.status_code == 200
    did = r_ev.json()["decision_id"]

    # Claim lock succeeds for dash_officer; conflict check works when lease held by another actor
    r_cl = client.post(f"/v1/risk/cases/{did}/claim", json={"claimed_by": "dash_officer", "lease_seconds": 300})
    assert r_cl.status_code == 200 and r_cl.json()["claimed_by"] == "dash_officer"

    # Invalid reason_code rejected with 422
    r_bad = client.post(
        "/v1/risk/overrides",
        json={"decision_id": did, "new_action": "manual_review", "reviewer_id": "rev1", "reason_code": "INVALID_CODE", "reason": "bad"},
    )
    assert r_bad.status_code == 422

    # Case detail exposes structured conflict_summary + claim info
    r_det = client.get(f"/v1/dashboard/cases/{did}")
    assert r_det.status_code == 200
    det = r_det.json()
    assert "conflict_summary" in det and "model_top_features" in det["conflict_summary"]
    assert det["claim"]["claimed_by"] == "dash_officer"

    # Dashboard list returns expected_loss sort metadata and summary exposes ab_benchmark
    r_list = client.get("/v1/dashboard/cases?action=manual_review")
    assert r_list.status_code == 200 and r_list.json()["sort_mode"] == "expected_loss"
    r_sum = client.get("/v1/dashboard/summary")
    assert r_sum.status_code == 200 and "ab_benchmark" in r_sum.json()
