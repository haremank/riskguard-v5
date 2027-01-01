"""Regression tests for RiskGuard v6.0 10-way independent audit hardening & universal contracts."""
from __future__ import annotations

import json
import math
import pathlib
import time

import httpx
import jwt
import numpy as np
import pandas as pd
import polars as pl
import pytest
from fastapi import HTTPException
from starlette.requests import Request

from riskguard.agents.verifier import verify_triage_output
from riskguard.cli import main as cli_main
from riskguard.config import REPO_ROOT
from riskguard.data.adapter import ArtifactManifest, verify_artifact_manifest
from riskguard.data.blind_lock import BlindLockError, BlindLockGuard
from riskguard.data.manifest import DatasetManifest, SchemaRegistry
from riskguard.data.pit_join import assert_no_future_leak, point_in_time_asof_join
from riskguard.data.shared_features import transform_batch_df, transform_single_row
from riskguard.data.splitter import apply_label_maturity_filter, split_by_manifest
from riskguard.db import connect_audit_db
from riskguard.gateway.auth import ROLE_OFFICER, authenticate_request
from riskguard.gateway.decision_core import PolicyParams, decide_single
from riskguard.gateway.platform_runtime import (
    dispatch_pending_outbox,
    enqueue_outbox_event,
)
from riskguard.gateway.replay_cli import load_policy_bundle
from riskguard.modeling.conformal_adaptive import fit_weighted_mondrian_quantiles
from riskguard.modeling.shift_estimators import density_ratio_weights_from_domain_prob
from riskguard.modeling.stability_metrics import compute_gini_stability
from riskguard.observability.otel_genai import (
    JsonlGenAISpanEmitter,
    build_genai_attributes,
)
from riskguard.scenarios.ieee_cis.features import (
    EntityStatsEncoder,
    add_base_time_and_uid_features,
    compute_causal_uid_velocity,
)


def _sample_baf_raw(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "customer_age": 35, "income": 0.5, "name_email_similarity": 0.7,
        "prev_address_months_count": 12.0, "current_address_months_count": 24.0,
        "days_since_request": 1.0, "intended_balcon_amount": -1.0, "payment_type": "AA",
        "zip_count_4w": 500.0, "velocity_6h": 1000.0, "velocity_24h": 2000.0, "velocity_4w": 4000.0,
        "bank_branch_count_8w": 1.0, "date_of_birth_distinct_emails_4w": 2.0, "employment_status": "CA",
        "credit_risk_score": 120.0, "email_is_free": 0.0, "housing_status": "BA",
        "phone_home_valid": 1.0, "phone_mobile_valid": 1.0, "bank_months_count": 10.0,
        "has_other_cards": 1.0, "proposed_credit_limit": 500.0, "foreign_request": 0.0,
        "source": "INTERNET", "session_length_in_minutes": 5.0, "device_os": "linux",
        "keep_alive_session": 1.0, "device_distinct_emails_8w": 1.0,
    }
    row.update(overrides)
    return row


def test_otel_preserves_operation_name_and_redacts_nested(tmp_path: pathlib.Path) -> None:
    sink = tmp_path / "otel.jsonl"
    emitter = JsonlGenAISpanEmitter(sink)
    with emitter.start_span(
        "triage.op",
        attributes=build_genai_attributes(
            system="openai_compatible",
            model="test-m",
            operation="chat",
            input_tokens=10,
            output_tokens=5,
            extra={
                "nested": {"api_key": "sk-secret-value", "ok": 42},
                "applicant_name": "Alice",
            },
        ),
    ):
        pass
    rec = json.loads(sink.read_text(encoding="utf-8").strip())
    assert rec["attributes"]["gen_ai.operation.name"] == "chat"
    assert rec["attributes"]["applicant_name"] == "[REDACTED]"
    assert rec["attributes"]["nested"]["api_key"] == "[REDACTED]"
    assert rec["attributes"]["nested"]["ok"] == 42


def test_decision_core_nan_fail_closed_p0_no_llm_and_rules_only_fallback() -> None:
    rules = {
        "version": "rules-v6",
        "rules": [
            {
                "id": "R_HARD",
                "priority": 10,
                "enabled": True,
                "status": "approved",
                "action": "reject",
                "reason_code": "RC_HARD",
                "conditions": {"foreign_request": 1},
            }
        ],
    }
    pol = PolicyParams(
        tau_rej=0.2, tau_rev=0.1, tau_step=0.05, q0=0.04, q1=0.99,
        cp_gray_zone_triggers_step_up=False, rules_only_fallback_action="step_up_cap",
    )
    # NaN / Inf / out-of-range fail closed instead of falling through to P5_AUTO_APPROVE
    for bad_p in (float("nan"), float("inf"), 1.5, -0.1):
        res = decide_single(features=_sample_baf_raw(), champion_prob=0.01, challenger_prob=bad_p, rule_config=rules, policy=pol)
        assert res.action == "manual_review"
        assert res.priority_level == "P1_INVALID_MODEL_SCORE"
        assert "RC_INVALID_MODEL_SCORE" in res.reason_codes

    # P0 hard reject must NOT trigger LLM triage
    res_p0 = decide_single(features=_sample_baf_raw(foreign_request=1), champion_prob=0.01, challenger_prob=0.01, rule_config=rules, policy=pol)
    assert res_p0.action == "reject" and res_p0.needs_llm_triage is False

    # Configurable rules_only fallback avoids 99% manual queue avalanche
    res_ro = decide_single(
        features=_sample_baf_raw(proposed_credit_limit=0.0), champion_prob=0.01, challenger_prob=0.01,
        rule_config=rules, policy=pol, kill_switch_mode="rules_only",
    )
    assert res_ro.action == "step_up_cap" and res_ro.needs_llm_triage is False
    assert res_ro.effective_limit == 190.0  # clamped min_product_limit

    # Implicit challenger_prob=None fallback is explicitly audited
    res_fb = decide_single(features=_sample_baf_raw(), champion_prob=0.01, challenger_prob=None, rule_config=rules, policy=pol)
    assert res_fb.effective_execution_mode == "champion_only"
    assert res_fb.fallback_reason == "CHALLENGER_PROB_MISSING"


def test_verifier_dual_mode_adverse_action_vs_internal_evidence() -> None:
    dctx = {"decision_id": "d1", "action": "manual_review", "challenger_prob": 0.12, "champion_score": 500.0}
    attrs = {"challenger_top_shap_factors": [{"feature": "credit_risk_score"}]}
    clauses = [{"code": "RC_SHAP_RISK_FACTOR"}]
    out = {
        "decision_id": "d1",
        "recommended_action": "manual_review",
        "needs_human_review": True,
        "summary": "VERIFIED_INCOME_MATCH: 收入证明与银行流水一致。",
        "cited_policy_codes": ["RC_SHAP_RISK_FACTOR"],
        "cited_features": ["credit_risk_score"],
        "evidence_points": ["monthly salary matches payslip"],
        "reported_challenger_prob": 0.12,
        "reported_champion_score": 500.0,
    }
    ok_adv, errs_adv = verify_triage_output(out, decision_ctx=dctx, attributions=attrs, valid_clauses=clauses, aida_required=False, mode="adverse_action")
    assert ok_adv is False and any("SENSITIVE_ATTR_LEAK" in e for e in errs_adv)

    ok_int, errs_int = verify_triage_output(out, decision_ctx=dctx, attributions=attrs, valid_clauses=clauses, aida_required=False, mode="internal_evidence")
    assert ok_int is True, errs_int

    # Protected age term MUST STILL fail even in internal_evidence mode
    out_age = dict(out, summary="Applicant is 62 years old (年满62岁).")
    ok_age, errs_age = verify_triage_output(out_age, decision_ctx=dctx, attributions=attrs, valid_clauses=clauses, aida_required=False, mode="internal_evidence")
    assert ok_age is False and any("SENSITIVE_ATTR_LEAK" in e for e in errs_age)


def test_pg16_and_sqlite_schema_parity() -> None:
    sql_txt = (REPO_ROOT / "src" / "riskguard" / "schema.sql").read_text(encoding="utf-8")
    pg_txt = (REPO_ROOT / "src" / "riskguard" / "pg_schema.sql").read_text(encoding="utf-8")
    for tbl in (
        "decisions", "agent_traces", "rule_candidates", "human_overrides",
        "circuit_breaker_events", "outbox_events", "revoked_jtis",
        "approval_nonces", "triage_jobs", "case_claims",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {tbl}" in sql_txt, f"SQLite missing {tbl}"
        assert f"CREATE TABLE IF NOT EXISTS {tbl}" in pg_txt, f"PG16 missing {tbl}"
    for col in ("amount_proxy", "reason_code", "pending_second_approval", "next_retry_at", "lease_expires_at"):
        assert col in sql_txt and col in pg_txt, f"Schema parity missing col {col}"
    assert "trg_pg_rule_refusal_no_reinsert" in pg_txt


def test_outbox_retry_backoff_and_dead_letter(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    conn = connect_audit_db(tmp_path / "ob.db")
    lock = threading.RLock()
    eid = enqueue_outbox_event(conn, event_type="DecisionFlagged", aggregate_id="d1", payload={"x": 1})

    class _FailClient:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return None
        def post(self, *args, **kwargs):
            raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "Client", _FailClient)
    r1 = dispatch_pending_outbox(conn, lock, webhook_url="http://example.invalid/hook", max_attempts=2, base_backoff_s=0.0)
    assert r1["failed"] == 1 and r1["dead_letter"] == 0
    row1 = conn.execute("SELECT delivery_status, attempts, next_retry_at FROM outbox_events WHERE event_id=?", (eid,)).fetchone()
    assert row1["delivery_status"] == "pending" and row1["attempts"] == 1 and row1["next_retry_at"] is not None

    r2 = dispatch_pending_outbox(conn, lock, webhook_url="http://example.invalid/hook", max_attempts=2, base_backoff_s=0.0)
    assert r2["dead_letter"] == 1
    row2 = conn.execute("SELECT delivery_status, attempts FROM outbox_events WHERE event_id=?", (eid,)).fetchone()
    assert row2["delivery_status"] == "dead_letter" and row2["attempts"] == 2
    conn.close()


def test_auth_rejects_unknown_kid_and_missing_jti_with_revocation(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RISKGUARD_AUTH_REQUIRED", "true")
    monkeypatch.setenv("RISKGUARD_JWT_SECRET_CURRENT", "cur-secret-32-bytes-minimum-test!!")
    monkeypatch.setenv("RISKGUARD_JWT_KID_CURRENT", "k-cur")

    bad_kid = jwt.encode(
        {"sub": "u1", "role": ROLE_OFFICER, "exp": int(time.time()) + 300, "jti": "j1"},
        "cur-secret-32-bytes-minimum-test!!", algorithm="HS256", headers={"kid": "k-unknown"},
    )
    req1 = Request({"type": "http", "method": "POST", "path": "/", "headers": [(b"authorization", f"Bearer {bad_kid}".encode())], "client": ("127.0.0.1", 1)})
    with pytest.raises(HTTPException) as ei1:
        authenticate_request(req1, allowed_roles=frozenset({ROLE_OFFICER}))
    assert ei1.value.status_code == 401

    no_jti = jwt.encode(
        {"sub": "u1", "role": ROLE_OFFICER, "exp": int(time.time()) + 300},
        "cur-secret-32-bytes-minimum-test!!", algorithm="HS256", headers={"kid": "k-cur"},
    )
    conn = connect_audit_db(tmp_path / "rev.db")
    req2 = Request({"type": "http", "method": "POST", "path": "/", "headers": [(b"authorization", f"Bearer {no_jti}".encode())], "client": ("127.0.0.1", 1)})
    with pytest.raises(HTTPException):
        authenticate_request(req2, allowed_roles=frozenset({ROLE_OFFICER}), revocation_conn=conn)
    conn.close()


def test_shared_features_dirty_data_parity_and_ieee_fixes(tmp_path: pathlib.Path) -> None:
    dirty = _sample_baf_raw(credit_risk_score="not-a-number", velocity_6h=float("inf"), payment_type=float("nan"), source="  ")
    with pytest.raises(ValueError):
        transform_single_row(dirty, include_protected=False, strict=True)
    single = transform_single_row(dirty, include_protected=False, strict=False)
    batch = transform_batch_df(pd.DataFrame([dirty]), include_protected=False).iloc[0].to_dict()
    for k in single:
        sv, bv = single[k], batch[k]
        if isinstance(sv, float) and math.isnan(sv):
            assert isinstance(bv, float) and math.isnan(bv)
        else:
            assert sv == bv, f"mismatch {k}: {sv!r} != {bv!r}"

    # IEEE-CIS: missing card1/addr1 never collapse to '-1_-1_NA'; duplicate TransactionID not double-counted; save/load parity
    df = pd.DataFrame([
        {"TransactionID": 1, "TransactionDT": 100.0, "TransactionAmt": 50.0, "card1": None, "addr1": None, "D1": -1.0, "P_emaildomain": "a.com", "R_emaildomain": "a.com", "ProductCD": "W"},
        {"TransactionID": 2, "TransactionDT": 200.0, "TransactionAmt": 60.0, "card1": None, "addr1": None, "D1": -1.0, "P_emaildomain": "a.com", "R_emaildomain": "a.com", "ProductCD": "W"},
        {"TransactionID": 10, "TransactionDT": 1000.0, "TransactionAmt": 100.0, "card1": 13926.0, "addr1": 315.0, "D1": 5.0, "P_emaildomain": "a.com", "R_emaildomain": "b.com", "ProductCD": "W"},
        {"TransactionID": 10, "TransactionDT": 1005.0, "TransactionAmt": 100.0, "card1": 13926, "addr1": 315, "D1": 5.0, "P_emaildomain": "a.com", "R_emaildomain": "b.com", "ProductCD": "W"},
        {"TransactionID": 11, "TransactionDT": 1200.0, "TransactionAmt": 150.0, "card1": 13926, "addr1": 315, "D1": 5.0, "P_emaildomain": "a.com", "R_emaildomain": "b.com", "ProductCD": "W"},
    ])
    f = compute_causal_uid_velocity(add_base_time_and_uid_features(df))
    assert f.loc[0, "uid"] == "" and math.isnan(f.loc[0, "uid_tx_cnt_1h"])
    assert f.loc[4, "uid_tx_cnt_1h"] == 1.0  # dup tx id=10 NOT double-counted!

    enc = EntityStatsEncoder.fit(f)
    enc_path = tmp_path / "enc.json"
    sha = enc.save(enc_path)
    enc2 = EntityStatsEncoder.load(enc_path)
    assert enc2.state_sha256() == sha
    row_dict = f.iloc[4].to_dict()
    one = enc2.transform_single(row_dict)
    bat = enc2.transform(f.iloc[[4]]).iloc[0].to_dict()
    assert abs(one["amt_to_uid_mean"] - bat["amt_to_uid_mean"]) < 1e-12


def test_universal_manifests_splitter_pit_blind_lock_and_cli(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    reg = SchemaRegistry()
    ids = reg.list_ids()
    assert {"baf", "ieee_cis", "ulb_cc", "home_credit", "gmsc", "content_moderation_template"}.issubset(set(ids))

    # GMSC must honestly downgrade to cross_sectional_iid_only
    gmsc = reg.get("gmsc")
    synth_gmsc = pl.DataFrame({
        "SeriousDlqin2yrs": [0, 1] * 200,
        "RevolvingUtilizationOfUnsecuredLines": [0.1] * 400,
        "age": [40] * 400,
        "DebtRatio": [0.3] * 400,
    })
    sp = split_by_manifest(synth_gmsc, gmsc, unlock_blind=False)
    assert sp.evaluation_validity == "CROSS_SECTIONAL_IID_ONLY"
    assert sp.oot_metrics_applicable is False
    assert sp.blind_split_name == "blind_holdout_iid"
    assert sp.blind_holdout is None

    # Invalid temporal honesty combination rejected
    bad_dict = gmsc.model_dump()
    bad_dict["split"]["strategy"] = "explicit_period"
    with pytest.raises(ValueError, match="TEMPORAL_HONESTY_VIOLATION"):
        DatasetManifest.model_validate(bad_dict)

    # Label maturity filter drops immature tail
    df_mat = pl.DataFrame({"t": [0.0, 10.0, 50.0, 90.0], "y": [0, 1, 0, 0]})
    kept, dropped = apply_label_maturity_filter(df_mat, event_time_col="t", maturity_window_days=30, cutoff_time=100.0, time_unit="days")
    assert kept.height == 3 and dropped == 1

    # Point-in-time ASOF join blocks future timestamps
    base = pl.DataFrame({"uid": ["u1", "u1"], "t": [10.0, 20.0]})
    aux = pl.DataFrame({"uid": ["u1", "u1", "u1"], "t_aux": [5.0, 15.0, 25.0], "bureau_score": [600, 650, 700]})
    joined = point_in_time_asof_join(base, aux, by_keys=["uid"], base_time_col="t", aux_time_col="t_aux")
    assert joined["bureau_score"].to_list() == [600, 650]
    assert_no_future_leak(joined, decision_time_col="t", feature_available_time_col="t_aux")

    # BlindLockGuard hash chain + locked protected report + reused warning
    guard = BlindLockGuard(tmp_path / "ledger.jsonl")
    with pytest.raises(BlindLockError, match="BLIND_REPORT_IMMUTABLE"):
        guard.record_unlock(dataset_id="baf", eval_id="e1", model_sha256="m1", threshold_lock_sha256="t1", target_report_rel="reports/m7_blind_test_result.json")
    u1 = guard.record_unlock(dataset_id="ieee_cis", eval_id="e1", model_sha256="m1", threshold_lock_sha256="t1")
    u2 = guard.record_unlock(dataset_id="ieee_cis", eval_id="e2", model_sha256="m2", threshold_lock_sha256="t2")
    assert u1["reused_warning"] is False and u2["reused_warning"] is True
    ok_chain, n_entries = guard.verify_chain()
    assert ok_chain is True and n_entries == 2

    # ArtifactManifest fail-closed mismatch
    art = ArtifactManifest(
        dataset_id="baf", schema_sha256="deadbeef", state_sha256="s1",
        feature_names=["a"], model_version="v1", model_sha256="m1",
        policy_version="p1", created_at="2027-01-01T00:00:00Z",
    )
    ap = tmp_path / "art.json"
    ap.write_text(art.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="ARTIFACT_SCHEMA_SHA_MISMATCH"):
        verify_artifact_manifest(ap, expected_dataset_manifest=reg.get("baf"))

    # CLI smoke checks
    assert cli_main(["datasets", "list", "--json"]) == 0
    ds_out = json.loads(capsys.readouterr().out)
    assert ds_out["count"] >= 6
    assert cli_main(["eval-report", "--dataset", "gmsc", "--json"]) == 0
    er_out = json.loads(capsys.readouterr().out)
    assert er_out["evaluation_validity"] == "CROSS_SECTIONAL_IID_ONLY"


def test_cp_ess_class_conditional_and_gini_time_spacing() -> None:
    p_ext = np.concatenate([np.full(198, 0.001), np.full(2, 0.999)])
    dr = density_ratio_weights_from_domain_prob(p_ext, clip_low=0.01, clip_high=100.0, min_ess_ratio=0.20)
    assert dr["fallback_mode"] == "CONSERVATIVE_SAFE_MODE"

    rng = np.random.default_rng(3)
    y = rng.binomial(1, 0.2, 600)
    p = np.clip(np.where(y == 1, 0.7, 0.2) + rng.normal(0, 0.1, 600), 0.01, 0.99)
    q = fit_weighted_mondrian_quantiles(y, p, np.ones(600), min_positives=50, test_weight_bound=1.0)
    assert "class0_ess" in q and "class1_ess" in q and q["test_weight_bound"] == 1.0

    gs = compute_gini_stability(np.array([0, 0, 2, 2, 5, 5] * 20), np.array([0, 1] * 60), np.array([0.1, 0.9] * 60))
    assert gs["low_period_count_warning"] is True

    # Shared policy loader loads v2 fields properly
    v2 = REPO_ROOT / "reports" / "frozen_policy_m6_v2.json"
    if v2.exists():
        _, _, pol, _ = load_policy_bundle(v2)
        assert pol.policy_version == "policy-m6-v2"
        assert pol.cp_gray_zone_triggers_step_up is False
