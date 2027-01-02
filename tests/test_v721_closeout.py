"""Closeout regression tests for v7.2.1 (Round-4 audit P1/P2 fixes)."""
from __future__ import annotations

import pathlib
import sqlite3
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from riskguard.db import connect_audit_db
from riskguard.gateway.api import create_app
from riskguard.governance.shadow_pnl import (
    UnitEconomics,
    compute_shadow_pnl,
    render_shadow_pnl_markdown,
    run_shadow_pnl_from_file,
)
from riskguard.modeling.shift_estimators import (
    density_ratio_weights_from_domain_prob,
    estimate_target_prior_mlls,
)
from tests.conftest import make_test_auth_headers


class _DummyManifestPredictor:
    def __init__(self, prob: float | None = 0.25) -> None:
        self._prob = prob

    def predict_one(self, features: dict[str, Any]) -> dict[str, Any]:
        return {
            "dataset_id": "dummy",
            "model_version": "dummy-v1",
            "policy_version": "dummy-pol-v1",
            "prob": self._prob,
            "conformal_set": "{0,1}",
            "action": "approve",
            "reason_codes": [],
        }


def _make_byom_app(tmp_path: pathlib.Path, prob: float | None = 0.25) -> Any:
    db_path = tmp_path / f"byom_{uuid.uuid4().hex[:8]}.db"
    rules_p = tmp_path / "rules.yaml"
    rules_p.write_text("version: rules-dummy\nrules: []\n", encoding="utf-8")
    ks_p = tmp_path / "ks.yaml"
    ks_p.write_text("mode: normal\nllm_triage_enabled: false\n", encoding="utf-8")
    from riskguard.gateway.api import GatewayContext
    from riskguard.gateway.decision_core import PolicyParams

    ctx = GatewayContext(
        db_path=db_path,
        champion=None,
        challenger=None,
        policy=PolicyParams(
            tau_rej=0.5, tau_rev=0.25, tau_step=0.1, q0=0.1, q1=0.9,
            cp_gray_zone_triggers_step_up=False, model_version="byom", policy_version="byom-v1",
        ),
        rules_path=rules_p,
        kill_switch_path=ks_p,
    )
    ctx._manifest_predictor = _DummyManifestPredictor(prob=prob)  # type: ignore[attr-defined]
    return create_app(ctx), ctx.conn


def test_byom_legacy_route_returns_503_and_manifest_schema_matches(tmp_path: pathlib.Path) -> None:
    app, conn = _make_byom_app(tmp_path, prob=0.25)
    try:
        client = TestClient(app)
        h = make_test_auth_headers(role="risk_officer")
        r_legacy = client.post("/v1/risk/evaluate", json={"features": {"x": 1}}, headers={**h, "Idempotency-Key": "leg1"})
        assert r_legacy.status_code == 503
        assert r_legacy.json()["detail"] == "DEFAULT_MODELS_NOT_CONFIGURED"

        r1 = client.post("/v1/manifest/evaluate", json={"x": 1}, headers={**h, "Idempotency-Key": "mf1"})
        r2 = client.post("/v1/manifest/evaluate", json={"x": 1}, headers={**h, "Idempotency-Key": "mf1"})
        assert r1.status_code == 200 and r2.status_code == 200
        assert r2.headers.get("X-Idempotent-Replay") == "true"
        assert set(r1.json().keys()) == set(r2.json().keys())
        assert r1.json()["idempotent_replay"] is False
        assert r2.json()["idempotent_replay"] is True
    finally:
        conn.close()


def test_manifest_non_finite_prob_fails_closed_to_manual_review(tmp_path: pathlib.Path) -> None:
    app, conn = _make_byom_app(tmp_path, prob=float("nan"))
    try:
        client = TestClient(app)
        h = make_test_auth_headers(role="risk_officer")
        r = client.post("/v1/manifest/evaluate", json={"x": 1}, headers={**h, "Idempotency-Key": "nan1"})
        assert r.status_code == 200
        body = r.json()
        assert body["action"] == "manual_review"
        assert body["challenger_prob"] is None
        assert "RC_NON_FINITE_FAIL_CLOSED" in body["reason_codes"]
    finally:
        conn.close()


def test_outcome_events_idempotency_conflict_future_filter_over_reversal_and_batch_reconciliation(
    tmp_path: pathlib.Path,
) -> None:
    app, conn = _make_byom_app(tmp_path, prob=0.1)
    try:
        client = TestClient(app)
        h = make_test_auth_headers(role="risk_officer")

        # Create 100 decisions
        dec_ids: list[str] = []
        for i in range(100):
            r = client.post("/v1/manifest/evaluate", json={"idx": i}, headers={**h, "Idempotency-Key": f"d_{i}"})
            assert r.status_code == 200
            dec_ids.append(r.json()["decision_id"])

        # Same idempotency key with DIFFERENT amount -> 409 conflict
        ev_base = {
            "event_idempotency_key": "k_conflict",
            "decision_id": dec_ids[0],
            "event_type": "chargeback_filed",
            "label_state": 1,
            "delta_loss_amount": 500.0,
        }
        assert client.post("/v1/risk/outcome-events", json=ev_base, headers=h).status_code == 200
        r_dup = client.post("/v1/risk/outcome-events", json=ev_base, headers=h)
        assert r_dup.status_code == 200 and r_dup.headers.get("X-Idempotent-Replay") == "true"
        r_bad = client.post("/v1/risk/outcome-events", json={**ev_base, "delta_loss_amount": 999.0}, headers=h)
        assert r_bad.status_code == 409

        # Future-dated event should NOT appear in current summary
        future_iso = (datetime.now(UTC) + timedelta(days=30)).isoformat()
        assert client.post(
            "/v1/risk/outcome-events",
            headers=h,
            json={
                "event_idempotency_key": "k_future",
                "decision_id": dec_ids[1],
                "event_type": "chargeback_filed",
                "label_state": 1,
                "delta_loss_amount": 10000.0,
                "effective_at": future_iso,
            },
        ).status_code == 200

        # Over-reversal on dec_ids[2] must be explicitly counted in over_reversed_decisions_count
        assert client.post("/v1/risk/outcome-events", headers=h, json={
            "event_idempotency_key": "k_rev_a", "decision_id": dec_ids[2],
            "event_type": "chargeback_filed", "label_state": 1, "delta_loss_amount": 200.0,
        }).status_code == 200
        assert client.post("/v1/risk/outcome-events", headers=h, json={
            "event_idempotency_key": "k_rev_b", "decision_id": dec_ids[2],
            "event_type": "chargeback_reversed", "label_state": 0, "delta_loss_amount": -350.0,
        }).status_code == 200

        # Batch lifecycle across dec_ids[3..99]: expected net fraud loss = 500 + 0 + 97*125 = 12,625.00
        for i in range(3, 100):
            assert client.post("/v1/risk/outcome-events", headers=h, json={
                "event_idempotency_key": f"b_{i}_cb", "decision_id": dec_ids[i],
                "event_type": "chargeback_filed", "label_state": 1, "delta_loss_amount": 300.0,
            }).status_code == 200
            assert client.post("/v1/risk/outcome-events", headers=h, json={
                "event_idempotency_key": f"b_{i}_rec", "decision_id": dec_ids[i],
                "event_type": "partial_recovery", "label_state": 1, "delta_loss_amount": -175.0,
            }).status_code == 200

        s = client.get("/v1/risk/outcome-events/summary", headers=h).json()
        assert s["n_decisions_with_events"] == 99  # dec_ids[1] excluded as future effective_at
        assert s["over_reversed_decisions_count"] == 1
        assert s["net_fraud_loss"] == pytest.approx(500.0 + 97 * 125.0, abs=0.01)
        assert s["raw_signed_net_loss"] == pytest.approx(500.0 - 150.0 + 97 * 125.0, abs=0.01)
    finally:
        conn.close()


def test_concurrent_outcome_events_and_manifest_evaluate_no_500(tmp_path: pathlib.Path) -> None:
    app, conn = _make_byom_app(tmp_path, prob=0.2)
    try:
        client = TestClient(app)
        h = make_test_auth_headers(role="risk_officer")

        def _hit_mf(_: int) -> int:
            return client.post("/v1/manifest/evaluate", json={"z": 7}, headers={**h, "Idempotency-Key": "race_mf"}).status_code

        with ThreadPoolExecutor(max_workers=2) as pool:
            codes = list(pool.map(_hit_mf, range(2)))
        assert codes == [200, 200]

        dec_id = client.post("/v1/manifest/evaluate", json={"z": 7}, headers={**h, "Idempotency-Key": "race_mf"}).json()["decision_id"]
        payload = {
            "event_idempotency_key": "race_oe",
            "decision_id": dec_id,
            "event_type": "chargeback_filed",
            "label_state": 1,
            "delta_loss_amount": 100.0,
        }
        with ThreadPoolExecutor(max_workers=2) as pool:
            oe_codes = list(pool.map(lambda _: client.post("/v1/risk/outcome-events", json=payload, headers=h).status_code, range(2)))
        assert oe_codes == [200, 200]
    finally:
        conn.close()


def test_shadow_pnl_stratified_validation_and_shift_finite_guards(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError, match="must be finite and >= 0"):
        UnitEconomics(fraud_loss_per_case=-1.0)
    with pytest.raises(ValueError, match="must be in \\[0, 1\\]"):
        UnitEconomics(step_up_good_dropout=1.5)

    y = np.array([0] * 90 + [1] * 10)
    acts = np.array(["approve"] * 85 + ["reject"] * 15)
    rep = compute_shadow_pnl(y, acts, econ=UnitEconomics(), n_boot=100, seed=7)
    assert rep["riskguard_tiered"]["bootstrap"]["stratified"] is True
    md = render_shadow_pnl_markdown(rep)
    assert "analyst_review_catch_rate=" in md
    assert "analyst_good_release_rate=" in md

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("fraud_bool,action\n1.0,approve\n", encoding="utf-8")
    with pytest.raises(ValueError, match="INVALID_BINARY_LABEL"):
        run_shadow_pnl_from_file(bad_csv)

    with pytest.raises(ValueError, match="non-empty and finite"):
        estimate_target_prior_mlls(np.array([0.05, 0.1]), np.array([0.1, float("nan")]), pi_source=0.01)
    with pytest.raises(ValueError, match="non-empty and finite"):
        density_ratio_weights_from_domain_prob(np.array([]))
    with pytest.raises(ValueError, match="non-empty and finite"):
        density_ratio_weights_from_domain_prob(np.array([0.2, float("inf")]))


def test_sqlite_immutable_triggers_on_agent_traces_and_cb_events(tmp_path: pathlib.Path) -> None:
    conn = connect_audit_db(tmp_path / "trg.db", init_schema=True)
    try:
        conn.execute(
            """
            INSERT INTO agent_traces (
                span_id, trace_id, decision_id, agent_kind, tool_calls_json, output_json, created_at
            ) VALUES ('s1', 't1', NULL, 'case_triage', '[]', '{"needs_human_review": 1}', '2027-01-01T00:00:00Z')
            """
        )
        conn.execute(
            """
            INSERT INTO circuit_breaker_events (
                event_id, tier, metric_name, previous_mode, new_mode, action_taken, reason, created_at
            ) VALUES ('c1', 'p0_realtime_15m', 'p99_ms', 'normal', 'champion_only', 'trip', 'test', '2027-01-01T00:00:00Z')
            """
        )
        conn.commit()
        with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE_VIOLATION"):
            conn.execute("UPDATE agent_traces SET agent_kind='rule_proposer' WHERE span_id='s1'")
        with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE_VIOLATION"):
            conn.execute("DELETE FROM agent_traces WHERE span_id='s1'")
        with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE_VIOLATION"):
            conn.execute("UPDATE circuit_breaker_events SET reason='tamper' WHERE event_id='c1'")
        with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE_VIOLATION"):
            conn.execute("DELETE FROM circuit_breaker_events WHERE event_id='c1'")
    finally:
        conn.close()
