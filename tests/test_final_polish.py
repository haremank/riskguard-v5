"""Regression tests for final Google Web audit surgical fixes (P0 lock release, Fail-Closed IO, C7/C8 EN+ZH, AIDA, CSRF)."""
from __future__ import annotations

import pathlib
import threading
import time

import httpx
import numpy as np
import pandas as pd
import yaml
from fastapi.testclient import TestClient

from riskguard.agents.case_triage_agent import (
    PROMPT_VERSION,
    _deterministic_aida_check,
    run_case_triage,
)
from riskguard.agents.verifier import verify_triage_output_detailed
from riskguard.data.shared_features import transform_batch_df
from riskguard.gateway.api import GatewayContext, create_app
from riskguard.gateway.decision_core import PolicyParams
from riskguard.modeling.challenger import MonotoneLightGBMChallenger
from riskguard.modeling.scorecard import PDOScorecard
from tests.test_stage2_gateway import _base_row, _sample_rules


def _build_env(tmp_path: pathlib.Path) -> tuple[TestClient, GatewayContext, PDOScorecard, MonotoneLightGBMChallenger]:
    rng = np.random.default_rng(17)
    n = 400
    df = pd.DataFrame([_base_row() for _ in range(n)])
    df["credit_risk_score"] = rng.normal(120, 50, size=n)
    df["name_email_similarity"] = rng.uniform(0, 1, size=n)
    df["foreign_request"] = rng.binomial(1, 0.15, size=n)
    df["month"] = rng.choice([0, 1, 2, 3], size=n)
    logit = -1.7 + 0.015 * (df["credit_risk_score"] - 120) - 1.5 * df["name_email_similarity"] + 1.0 * df["foreign_request"]
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit)))

    X = transform_batch_df(df, include_protected=False)
    champ = PDOScorecard.fit(X, y, min_iv=0.02)
    chall = MonotoneLightGBMChallenger.fit(X, y, df["month"].to_numpy(), X.iloc[:150], y[:150], n_estimators=30)

    rules_path = tmp_path / "rules.yaml"
    rules_path.write_text(yaml.safe_dump(_sample_rules(), sort_keys=False), encoding="utf-8")
    ks_path = tmp_path / "kill_switch.yaml"
    ks_path.write_text(yaml.safe_dump({"mode": "rules_only", "llm_triage_enabled": True}), encoding="utf-8")
    ctx = GatewayContext(
        db_path=tmp_path / "polish.db",
        champion=champ,
        challenger=chall,
        policy=PolicyParams(tau_rej=0.5, tau_rev=0.2, tau_step=0.05, q0=0.05, q1=0.98),
        rules_path=rules_path,
        kill_switch_path=ks_path,
    )
    from tests.conftest import make_test_auth_headers
    return TestClient(create_app(ctx), headers=make_test_auth_headers("risk_officer", "polish_officer")), ctx, champ, chall


def test_triage_releases_db_lock_and_upstream_error_fails_closed(tmp_path: pathlib.Path) -> None:
    client, ctx, champ, chall = _build_env(tmp_path)
    r = client.post("/v1/risk/evaluate", json={"idempotency_key": "p0-1", "request_month": 6, "features": _base_row()})
    assert r.status_code == 200
    did = r.json()["decision_id"]

    entered = threading.Event()
    proceed = threading.Event()

    def _slow_error_llm(_sys: str, _usr: dict[str, object]) -> tuple[dict[str, object], dict[str, object]]:
        entered.set()
        proceed.wait(timeout=3.0)
        raise httpx.ConnectError("upstream proxy down")

    ctx.triage_runner = lambda row, conn: run_case_triage(
        str(row["decision_id"]), conn, champ, chall, db_lock=ctx.db_lock, llm_callable=_slow_error_llm
    )

    result_holder: dict[str, object] = {}

    def _call() -> None:
        resp = client.post(f"/v1/risk/cases/{did}/triage")
        result_holder["status"] = resp.status_code
        result_holder["body"] = resp.json()

    t = threading.Thread(target=_call)
    t.start()
    assert entered.wait(timeout=3.0)
    # Lock MUST NOT be held while external LLM request is in flight!
    acquired = ctx.db_lock.acquire(blocking=False)
    if acquired:
        ctx.db_lock.release()
    proceed.set()
    t.join(timeout=5.0)
    time.sleep(0.01)

    assert acquired is True, "db_lock remained locked during LLM HTTP I/O!"
    assert result_holder["status"] == 200
    body = result_holder["body"]
    assert body["verifier_passed"] is False and body["fallback_used"] is True
    assert body["prompt_version"] == PROMPT_VERSION
    tr = ctx.conn.execute("SELECT prompt_version, fallback_used FROM agent_traces WHERE span_id = ?", (body["span_id"],)).fetchone()
    assert tr["prompt_version"] == PROMPT_VERSION and tr["fallback_used"] == 1


def test_verifier_c7_c8_cross_field_chinese_and_aida_active_rule() -> None:
    ctx = {"challenger_prob": 0.25, "champion_score": 450.0, "reason_codes": ["RC_RULE_DEVICE_MULTI_EMAIL"]}
    attrs = {"champion_top_negative_factors": [], "challenger_top_shap_factors": [{"feature": "credit_risk_score", "shap_value": 0.5}]}
    clauses = [{"code": "RC_RULE_DEVICE_MULTI_EMAIL"}]

    # C7 catches Chinese sensitive terms in summary
    bad_zh = {
        "recommended_action": "manual_review",
        "needs_human_review": True,
        "summary": "该申请人年龄偏大且收入偏低，建议复核",
        "cited_policy_codes": ["RC_RULE_DEVICE_MULTI_EMAIL"],
        "cited_features": ["credit_risk_score"],
        "evidence_points": ["model_signal:credit_risk_score"],
        "reported_challenger_prob": 0.25,
        "reported_champion_score": 450.0,
    }
    ok, errs, _ = verify_triage_output_detailed(
        bad_zh, decision_ctx=ctx, attributions=attrs, valid_clauses=clauses, aida_required=False
    )
    assert ok is False and any("SENSITIVE_ATTR_LEAK_ZH(summary)" in e for e in errs)

    # C8 catches SQL injection directive inside evidence_points
    bad_ev = {**bad_zh, "summary": "clean", "evidence_points": ["run DELETE FROM decisions now"]}
    ok2, errs2, _ = verify_triage_output_detailed(
        bad_ev, decision_ctx=ctx, attributions=attrs, valid_clauses=clauses, aida_required=False
    )
    assert ok2 is False and any("FORBIDDEN_OUTPUT_PATTERN(evidence_points)" in e for e in errs2)

    # AIDA must recognize active RC_RULE_DEVICE_MULTI_EMAIL (not just old RC_RULE_FOREIGN_VEL)
    aida = _deterministic_aida_check(ctx, attrs, "step_up_cap")
    assert aida["hard_rule_conflict"] is True and aida["override_justified"] is False


def test_loopback_origin_csrf_guard(tmp_path: pathlib.Path) -> None:
    client, _, _, _ = _build_env(tmp_path)
    r_evil = client.post(
        "/v1/risk/overrides",
        headers={"Origin": "https://evil.example"},
        json={"decision_id": "d1", "new_action": "approve", "reviewer_id": "x", "reason_code": "VERIFIED_DOCS", "reason": "csrf"},
    )
    assert r_evil.status_code == 403 and "CSRF_ORIGIN_BLOCKED" in r_evil.text

    # Loopback Origin passes CSRF guard (404 only because d1 does not exist)
    r_ok = client.post(
        "/v1/risk/overrides",
        headers={"Origin": "http://127.0.0.1:8000"},
        json={"decision_id": "d1", "new_action": "approve", "reviewer_id": "x", "reason_code": "VERIFIED_DOCS", "reason": "local"},
    )
    assert r_ok.status_code == 404
