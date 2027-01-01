"""Regression tests for v6.3 comparative external audit fixes."""
from __future__ import annotations

import math
import pathlib
import zipfile
from datetime import UTC, datetime, timedelta

import jwt
import pandas as pd
import polars as pl
import pytest
from fastapi.testclient import TestClient

from riskguard.agents.gray_zone_loop import run_one_way_skeptic
from riskguard.agents.verifier import verify_triage_output_detailed
from riskguard.cli import _safe_extract_zip
from riskguard.data.manifest import DatasetManifest
from riskguard.data.splitter import split_by_manifest
from riskguard.domains.collections.dpd_guard import check_fdcpa_reg_f_contact
from riskguard.domains.content_safety.schemas import aggregate_tiered_enforcement
from riskguard.domains.origination.waterfall import (
    OriginationRequest,
    run_origination_waterfall,
)
from riskguard.gateway.api import create_app
from riskguard.gateway.auth import ROLE_ANALYST, ROLE_OFFICER, revoke_jti
from riskguard.gateway.decision_core import PolicyParams, decide_single
from riskguard.gateway.rule_guards import validate_rule_config
from riskguard.observability.otel_genai import _sanitize_attributes
from riskguard.scenarios.ieee_cis.features import (
    EntityStatsEncoder,
    add_base_time_and_uid_features,
)


def _sample_policy() -> PolicyParams:
    return PolicyParams(
        policy_version="test-v1",
        model_version="m-v1",
        tau_rej=0.17,
        tau_rev=0.09,
        tau_step=0.02,
        q0=0.04,
        q1=0.99,
        cp_gray_zone_triggers_step_up=False,
    )


def _sample_rules() -> dict:
    return {
        "version": "rules-test",
        "rules": [
            {
                "id": "R1",
                "priority": 10,
                "status": "approved",
                "enabled": False,
                "action": "manual_review",
                "conditions": {"x": 1},
            }
        ],
    }


def test_gray_zone_skeptic_preserves_reject_on_all_vetoes() -> None:
    def _veto_llm(_payload: dict) -> dict:
        return {"veto_relaxation": True, "reason_code": "INSUFFICIENT_MITIGATING_SIGNAL"}

    def _boom_llm(_payload: dict) -> dict:
        raise RuntimeError("upstream down")

    for prob, gray, llm in (
        (0.25, False, None),       # high prob deterministic floor
        (0.12, False, _veto_llm),  # LLM veto
        (0.12, False, _boom_llm),  # fail-closed exception
        (0.12, True, None),        # deterministic gray-zone veto
    ):
        res = run_one_way_skeptic(
            {
                "original_action": "reject",
                "proposed_action": "step_up_cap",
                "challenger_prob": prob,
                "conformal_set": "{0,1}" if gray else "{1}",
                "hard_rule_hits": [],
                "top_shap_factors": [],
            },
            skeptic_llm=llm,
        )
        assert res["final_action"] == "reject", f"reject downgraded for {(prob, gray, llm)}: {res}"


def test_verifier_blocks_nan_and_extended_ecoa_and_high_risk_step_up() -> None:
    valid_clauses = [{"code": "POL_1", "text": "ok"}]
    ctx = {"decision_id": "d1", "action": "manual_review", "challenger_prob": 0.22, "champion_score": 600.0}
    out = {
        "decision_id": "d1",
        "recommended_action": "step_up_cap",
        "reported_challenger_prob": float("nan"),
        "reported_champion_score": 600.0,
        "cited_policy_codes": ["POL_1"],
        "cited_features": [],
        "evidence_points": ["Applicant gender and 婚姻状况 noted"],
        "summary": "Review summary",
    }
    ok, errs, _ = verify_triage_output_detailed(
        out,
        decision_ctx=ctx,
        attributions={},
        valid_clauses=valid_clauses,
        aida_required=False,
        mode="internal_evidence",
    )
    assert ok is False
    assert any("PROB_NON_FINITE" in e for e in errs)
    assert any("SENSITIVE_ATTR_LEAK_EN" in e for e in errs)
    assert any("SENSITIVE_ATTR_LEAK_ZH" in e for e in errs)
    assert any("ASYMMETRIC_RELAXATION_WITHOUT_AIDA" in e for e in errs)


def test_otel_value_scrubbing() -> None:
    fake_sk = "sk-" + "1234567890abcdef"
    fake_mail = "user" + "@" + "example.test"
    cleaned = _sanitize_attributes({
        "detail": f"err Bearer abcdef1234567890 key {fake_sk} email {fake_mail} ssn 123-45-6789"
    })
    s = cleaned["detail"]
    assert "abcdef1234567890" not in s
    assert fake_sk not in s
    assert fake_mail not in s
    assert "123-45-6789" not in s


def test_decision_core_skips_llm_triage_for_model_reject_and_step_up() -> None:
    d_rej = decide_single(
        features={"proposed_credit_limit": 500.0},
        champion_prob=0.3,
        challenger_prob=0.25,
        rule_config=_sample_rules(),
        policy=_sample_policy(),
    )
    assert d_rej.action == "reject"
    assert d_rej.needs_llm_triage is False

    d_rev = decide_single(
        features={"proposed_credit_limit": 500.0},
        champion_prob=0.12,
        challenger_prob=0.12,
        rule_config=_sample_rules(),
        policy=_sample_policy(),
    )
    assert d_rev.action == "manual_review"
    assert d_rev.needs_llm_triage is True


def test_validate_rule_config_rejects_invalid_action_and_deep_dag() -> None:
    with pytest.raises(ValueError, match="invalid action"):
        validate_rule_config({"rules": [{"id": "R1", "priority": 1, "action": "allow_all"}]})

    deep_rules = [
        {
            "id": f"R{i}",
            "priority": i,
            "action": "manual_review",
            "depends_on": [f"R{i + 1}"] if i < 18 else [],
        }
        for i in range(19)
    ]
    with pytest.raises(ValueError, match="depth > 16"):
        validate_rule_config({"rules": deep_rules})


def test_splitter_converts_embargo_seconds_by_time_unit() -> None:
    manifest = DatasetManifest.model_validate({
        "dataset_id": "t_days",
        "display_name": "Test days",
        "domain": "credit_underwriting",
        "source": {"kind": "parquet", "paths": ["x.parquet"]},
        "roles": {"target_col": "y", "event_time_col": "day"},
        "split": {
            "strategy": "event_time_with_embargo",
            "has_temporal_axis": True,
            "time_unit": "days",
            "fractions": [0.5, 0.15, 0.15, 0.1, 0.1],
            "embargo_seconds": 86400.0,  # 1 day, NOT 86400 days!
            "min_positives_cal": 2,
        },
    })
    df = pl.DataFrame({"day": list(range(100)), "y": [1 if i % 10 == 0 else 0 for i in range(100)]})
    sp = split_by_manifest(df, manifest, unlock_blind=True)
    # 1-day embargo should leave nearly all validation rows intact (not empty!)
    assert sp.val.height >= 12


def test_ieee_encoder_norm_freq_and_transform_single() -> None:
    df_raw = pd.DataFrame({
        "TransactionDT": [1000.0, 2000.0, 3000.0],
        "TransactionAmt": [50.0, 120.5, 20.0],
        "D1": [5.0, 10.0, 0.0],
        "card1": [13926.0, 13926.0, 9999.0],
        "addr1": [315.0, 315.0, 200.0],
        "P_emaildomain": ["gmail.com", "yahoo.com", "gmail.com"],
        "R_emaildomain": ["gmail.com", None, "gmail.com"],
    })
    df_feat = add_base_time_and_uid_features(df_raw)
    df_feat["uid_tx_cnt_1h"] = 0.0
    df_feat["uid_tx_cnt_24h"] = 0.0
    df_feat["uid_prev_amt_diff"] = float("nan")
    enc = EntityStatsEncoder.fit(df_feat)
    # '13926' int and '13926.0' float must produce identical card1_fe
    out_int = enc.transform_single({"TransactionDT": 4000, "TransactionAmt": 60.0, "D1": 5, "card1": 13926, "addr1": 315})
    out_flt = enc.transform_single({"TransactionDT": 4000, "TransactionAmt": 60.0, "D1": 5, "card1": 13926.0, "addr1": 315.0})
    assert out_int["card1_fe"] > 0.5
    assert math.isclose(out_int["card1_fe"], out_flt["card1_fe"], rel_tol=1e-9)


def test_safe_extract_zip_blocks_sibling_prefix(tmp_path: pathlib.Path) -> None:
    zpath = tmp_path / "evil.zip"
    dest = tmp_path / "unpack"
    dest.mkdir()
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("../unpack_evil/pwn.txt", "boom")
    with pytest.raises(ValueError, match="ZIP_SLIP_BLOCKED"):
        _safe_extract_zip(zpath, dest)


def test_domains_nan_ecoa_collections_and_content_fail_closed() -> None:
    class _FakeBureau:
        def __init__(self, pd_val: float) -> None:
            self.pd_val = pd_val

        def soft_pull(self, _tok: str) -> dict[str, float]:
            return {"pd_12m": self.pd_val}

        def hard_pull(self, _tok: str, *, consent_granted: bool) -> dict[str, float]:
            assert consent_granted
            return {"pd_12m": self.pd_val}

    # NaN fraud_score -> fail-closed S0, 0 bureau calls
    d_nan = run_origination_waterfall(
        OriginationRequest("t1", 2000.0, 6000.0, 500.0, fraud_score=float("nan")),
        _FakeBureau(0.05),
    )
    assert d_nan.action == "manual_review" and d_nan.soft_pull_called is False

    # DTI OK, PD=0.20 -> counteroffer must report HIGH_DELINQUENCY_RISK, NOT DTI_EXCEEDS_POLICY_LIMIT
    d_pd = run_origination_waterfall(
        OriginationRequest("t2", 2000.0, 10000.0, 200.0, hard_pull_consent=True),
        _FakeBureau(0.20),
    )
    assert d_pd.action == "counteroffer"
    assert "HIGH_DELINQUENCY_RISK" in d_pd.internal_reason_codes
    assert "DTI_EXCEEDS_POLICY_LIMIT" not in d_pd.internal_reason_codes

    # Collections expanded statutory guards
    assert check_fdcpa_reg_f_contact(
        days_past_due=20, calls_last_7_days=0, local_hour_24=14, cease_and_desist=False,
        bankruptcy_automatic_stay=True,
    ).reason == "BANKRUPTCY_AUTO_STAY_ACTIVE"
    assert check_fdcpa_reg_f_contact(
        days_past_due=20, calls_last_7_days=0, local_hour_24=14, cease_and_desist=False,
        attorney_represented=True,
    ).reason == "ATTORNEY_REPRESENTED_BLOCKED"
    assert check_fdcpa_reg_f_contact(
        days_past_due=20, calls_last_7_days=0, local_hour_24=14, cease_and_desist=False,
        borrower_local_hour_24=22,
    ).reason == "QUIET_HOURS_BORROWER_TZ_BLOCKED"
    assert check_fdcpa_reg_f_contact(
        days_past_due=20, calls_last_7_days=3, local_hour_24=14, cease_and_desist=False,
        state_call_cap_7d=3,
    ).reason == "STATE_CALL_CAP_EXCEEDED"

    # Content safety empty prefilter hits route to secondary eval without deadlocking normal UGC
    v_empty = aggregate_tiered_enforcement("item_unknown", [])
    assert v_empty.final_actions == ["pass"]
    assert v_empty.needs_secondary_eval is True
    assert v_empty.send_to_external_vlm is False


def test_dashboard_auth_revocation_and_second_approval_gate(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    secret = "v63-test-secret-key-at-least-32-bytes!"
    monkeypatch.setenv("RISKGUARD_AUTH_REQUIRED", "true")
    monkeypatch.setenv("RISKGUARD_JWT_SECRET", secret)
    monkeypatch.setenv("RISKGUARD_JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("RISKGUARD_AUDIT_HMAC_KEY", "test-hmac-key-v63")

    from tests.test_enterprise_platform import _build_ctx, _make_sample_row

    ctx = _build_ctx(tmp_path)
    app = create_app(ctx)
    client = TestClient(app)

    # Dashboard routes & /metrics must reject unauthenticated requests when auth required
    assert client.get("/v1/dashboard/counts").status_code == 401
    assert client.get("/metrics").status_code == 401

    exp = datetime.now(UTC) + timedelta(minutes=15)
    tok_a = jwt.encode({"sub": "analyst_1", "role": ROLE_ANALYST, "exp": exp, "jti": "j_a_ok"}, secret, algorithm="HS256")
    tok_o1 = jwt.encode({"sub": "officer_1", "role": ROLE_OFFICER, "exp": exp, "jti": "j_o1"}, secret, algorithm="HS256")
    tok_o2 = jwt.encode({"sub": "officer_2", "role": ROLE_OFFICER, "exp": exp, "jti": "j_o2"}, secret, algorithm="HS256")
    assert client.get("/v1/dashboard/counts", headers={"Authorization": f"Bearer {tok_a}"}).status_code == 200

    # Revoked JTI must be rejected immediately via wired revocation_conn
    revoke_jti(ctx.conn, "j_a_ok", exp.timestamp(), "test_revoke")
    assert client.get("/v1/dashboard/counts", headers={"Authorization": f"Bearer {tok_a}"}).status_code == 401

    # Seed decision & verify pending_second_approval emits OverridePendingSecondApproval and requires 2nd officer
    r_ev = client.post(
        "/v1/risk/evaluate",
        json={"request_month": 6, "features": _make_sample_row()},
        headers={"Authorization": f"Bearer {tok_o1}", "Idempotency-Key": "k-v63-1"},
    )
    assert r_ev.status_code == 200
    # Insert immutable manual_review row (prob=0.12) directly to test pending_second_approval gate.
    did2 = "dec_v63_pending"
    ctx.conn.execute(
        """
        INSERT INTO decisions (
            decision_id, idempotency_key, feature_sha256, features_json, request_month,
            policy_version, rule_version, model_version, champion_score, challenger_prob,
            conformal_set, action, limit_multiplier, effective_limit, amount_proxy,
            reason_codes_json, hard_rule_hits_json, appeal_eligibility, kill_switch_mode,
            latency_ms, trace_id, created_at
        ) VALUES (?, 'k-v63-2', 'fh', '{}', 6, 'p', 'r', 'm', 600.0, 0.12, '{0,1}',
                  'manual_review', 0.0, 0.0, 500.0, '[]', '[]', 'SOFT_REVIEW_APPEALABLE',
                  'normal', 1.0, 'tr_v63', ?)
        """,
        (did2, datetime.now(UTC).isoformat()),
    )
    r_ovr = client.post(
        "/v1/risk/overrides",
        json={"decision_id": did2, "new_action": "approve", "reviewer_id": "officer_1", "reason_code": "VERIFIED_DOCS", "reason": "verified"},
        headers={"Authorization": f"Bearer {tok_o1}"},
    )
    assert r_ovr.status_code == 200 and r_ovr.json()["pending_second_approval"] is True
    ovr_id = r_ovr.json()["override_id"]
    ev_types = [
        r[0] for r in ctx.conn.execute(
            "SELECT event_type FROM outbox_events WHERE aggregate_id = ?", (ovr_id,)
        ).fetchall()
    ]
    assert ev_types == ["OverridePendingSecondApproval"]

    # Same officer cannot self-approve 2nd step (four-eyes)
    assert client.post(
        f"/v1/risk/overrides/{ovr_id}/approve-second",
        headers={"Authorization": f"Bearer {tok_o1}"},
    ).status_code == 409

    # Different officer confirms -> emits OverrideApplied
    r_2nd = client.post(
        f"/v1/risk/overrides/{ovr_id}/approve-second",
        headers={"Authorization": f"Bearer {tok_o2}"},
    )
    assert r_2nd.status_code == 200 and r_2nd.json()["pending_second_approval"] is False
    ev_types_2 = [
        r[0] for r in ctx.conn.execute(
            "SELECT event_type FROM outbox_events WHERE aggregate_id = ?", (r_2nd.json()["override_id"],)
        ).fetchall()
    ]
    assert ev_types_2 == ["OverrideApplied"]
    ctx.conn.close()
