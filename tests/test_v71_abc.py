"""Regression tests for RiskGuard v7.1.0 (Batch A + B + C product hardening & pilot loop)."""
from __future__ import annotations

import json
import pathlib
import sqlite3
from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from riskguard.agents.kairos_sandbox import (
    AgentExperimentProposal,
    KairosExperimentSandbox,
)
from riskguard.agents.verifier import verify_triage_output_detailed
from riskguard.cli import main as cli_main
from riskguard.gateway.api import GatewayContext, create_app, resolve_active_rules_path
from riskguard.gateway.decision_core import (
    PolicyParams,
    decide_single,
    evaluate_hard_rules,
)
from riskguard.gateway.zen_rules import ZenRuleEngineAdapter
from riskguard.governance.shadow_pnl import UnitEconomics, compute_shadow_pnl
from riskguard.modeling.dollar_crc import (
    evaluate_dollar_crc,
    fit_dollar_crc_threshold,
    simulate_censored_delayed_aci,
)
from riskguard.modeling.online_state_and_graph import (
    InMemoryVelocityStore,
    SqliteVelocityStore,
)
from tests.test_stage2_gateway import _base_row, _sample_rules


def _v71_parity_rules() -> dict:
    return {
        "version": "rules-parity-v71",
        "rules": [
            {
                "id": "R_PARENT",
                "priority": 20,
                "enabled": True,
                "status": "approved",
                "mode": "enforce",
                "action": "manual_review",
                "reason_code": "RC_PARENT",
                "conditions": {"velocity_ge": 3.0},
            },
            {
                "id": "R_CHILD_LOW_PRIO",
                "priority": 1,  # Lower numeric priority than parent -> requires topological order!
                "enabled": True,
                "status": "approved",
                "mode": "enforce",
                "depends_on": ["R_PARENT"],
                "action": "reject",
                "reason_code": "RC_CHILD",
                "conditions": {"amount_gt": 100.0},
            },
            {
                "id": "R_SHADOW",
                "priority": 30,
                "enabled": True,
                "status": "approved",
                "mode": "shadow",
                "action": "reject",
                "reason_code": "RC_SHADOW",
                "conditions": {"amount_gt": 50.0},
            },
            {
                "id": "R_EXPIRED",
                "priority": 40,
                "enabled": True,
                "status": "approved",
                "mode": "enforce",
                "expires_at": "2020-01-01T00:00:00+00:00",
                "action": "reject",
                "reason_code": "RC_EXPIRED",
                "conditions": {"amount_gt": 1.0},
            },
            {
                "id": "R_BAD_TTL",
                "priority": 50,
                "enabled": True,
                "status": "approved",
                "mode": "enforce",
                "expires_at": "not-a-timestamp",
                "action": "reject",
                "reason_code": "RC_BAD_TTL",
                "conditions": {"amount_gt": 1.0},
            },
            {
                "id": "R_CANARY",
                "priority": 60,
                "enabled": True,
                "status": "approved",
                "mode": "canary",
                "traffic_pct": 10.0,
                "action": "step_up_cap",
                "reason_code": "RC_CANARY",
                "conditions": {"amount_gt": 10.0},
            },
        ],
    }


def test_zen_and_python_rule_engine_exact_parity() -> None:
    rules = _v71_parity_rules()
    now_utc = datetime(2027, 1, 2, tzinfo=UTC)
    zen_adapter = ZenRuleEngineAdapter(rules, include_shadow=False, now_utc=now_utc)

    # 1) Missing routing_key -> canary fails closed (0% instead of collapsing to 100%); parent false blocks child
    no_key_cases = [
        {"velocity": 1.0, "amount": 500.0},
        {"velocity": 5.0, "amount": 500.0},
        {"velocity": 5.0, "amount": 60.0},
    ]
    for feats in no_key_cases:
        py_hits, _, _ = evaluate_hard_rules(feats, rules, include_shadow=False, now_utc=now_utc)
        zen_hits = zen_adapter.evaluate(feats, now_utc=now_utc)
        assert [str(h["id"]) for h in py_hits] == [str(h["rule_id"]) for h in zen_hits]

    # Verify child fires when parent fires even though child priority=1 < parent priority=20
    both_hits, _, _ = evaluate_hard_rules({"velocity": 5.0, "amount": 500.0}, rules, now_utc=now_utc)
    assert {str(h["id"]) for h in both_hits} == {"R_PARENT", "R_CHILD_LOW_PRIO"}

    # Verify 10% canary distributes strictly between 0 and 100% when routing_key is provided
    canary_hits = 0
    for i in range(400):
        feats = {"routing_key": f"acct_{i}", "velocity": 0.0, "amount": 50.0}
        py_h, _, _ = evaluate_hard_rules(feats, rules, include_shadow=False, now_utc=now_utc)
        zen_h = zen_adapter.evaluate(feats, now_utc=now_utc)
        assert [str(h["id"]) for h in py_h] == [str(h["rule_id"]) for h in zen_h]
        if any(h["id"] == "R_CANARY" for h in py_h):
            canary_hits += 1
    assert 15 <= canary_hits <= 75


def test_decision_core_preserves_shadow_hits_on_early_exits() -> None:
    rules = {
        "version": "rules-shd-v1",
        "rules": [
            {
                "id": "SHD_1",
                "priority": 10,
                "enabled": True,
                "status": "approved",
                "mode": "shadow",
                "action": "reject",
                "conditions": {"proposed_credit_limit_gt": 10.0},
            }
        ],
    }
    policy = PolicyParams(tau_rej=0.20, tau_rev=0.08, tau_step=0.02, q0=0.04, q1=0.99)
    feats = {"proposed_credit_limit": 500.0}
    r_ro = decide_single(
        features=feats, champion_prob=0.01, challenger_prob=0.01,
        rule_config=rules, policy=policy, kill_switch_mode="rules_only",
    )
    assert r_ro.shadow_rule_hits == ["SHD_1"]
    r_nan = decide_single(
        features=feats, champion_prob=float("nan"), challenger_prob=float("nan"),
        rule_config=rules, policy=policy,
    )
    assert r_nan.priority_level == "P1_INVALID_MODEL_SCORE" and r_nan.shadow_rule_hits == ["SHD_1"]


def test_dollar_crc_honest_underpowered_and_degenerate_flags() -> None:
    rng = np.random.default_rng(7)
    y = np.array([0] * 80 + [1] * 12)
    p = rng.uniform(0.0, 1.0, size=len(y))
    amt = rng.uniform(50.0, 500.0, size=len(y))
    res_small = fit_dollar_crc_threshold(y, p, amt, budget_alpha=0.10)
    assert res_small.underpowered is True
    ev_small = evaluate_dollar_crc(y, p, amt, res_small)
    assert ev_small["status"] == "UNDERPOWERED"
    assert ev_small["budget_satisfied"] is False

    # Degenerate all-reject with enough positives (tau=0.0)
    res_zero = fit_dollar_crc_threshold(np.array([0] * 50 + [1] * 60), np.full(110, 0.9), np.full(110, 100.0), budget_alpha=0.05)
    ev_zero = evaluate_dollar_crc(np.array([0] * 50 + [1] * 60), np.full(110, 0.9), np.full(110, 100.0), res_zero)
    assert ev_zero["degenerate_all_reject"] is True
    assert ev_zero["budget_satisfied"] is False
    assert ev_zero["status"] == "DEGENERATE_ALL_REJECT"

    aci = simulate_censored_delayed_aci(
        y, p, amt, init_y_cal=y, init_p_cal=p, init_amt_cal=amt, budget_alpha=0.10, n_batches=3, seed=7
    )
    assert "status" in aci and "degenerate_all_reject" in aci


def test_velocity_store_eviction_and_out_of_order_safety(tmp_path: pathlib.Path) -> None:
    mem = InMemoryVelocityStore(max_entities=3)
    for i in range(10):
        mem.observe(f"u_{i}", 1000.0 + i, 50.0)
    assert len(mem) == 3

    mem.observe("ooo", 2000.0, 100.0)
    snap_late = mem.observe("ooo", 1000.0, 40.0)
    assert snap_late.time_since_last_sec is None or snap_late.time_since_last_sec >= 0.0

    sq = SqliteVelocityStore(tmp_path / "vel_v71.db")
    try:
        sq.observe("ooo", 2000.0, 100.0)
        sq_late = sq.observe("ooo", 1500.0, 60.0)
        assert sq_late.time_since_last_sec is None or sq_late.time_since_last_sec >= 0.0
        sq_after = sq.observe("ooo", 2100.0, 120.0)
        assert sq_after.cnt_1h == 2 and sq_after.time_since_last_sec == 100.0
    finally:
        sq.close()


def test_kairos_blind_ledger_guard_and_verifier_dynamic_tau() -> None:
    class _MutatingGuard:
        def __init__(self) -> None:
            self.n = 0

        def verify_chain(self) -> tuple[bool, int]:
            self.n += 1
            return True, self.n

    sb = KairosExperimentSandbox(baseline_pr_auc=0.5, baseline_roc_auc=0.9, blind_guard=_MutatingGuard())
    p_tok = AgentExperimentProposal(
        proposal_id="p_m7", dataset_id="baf", hypothesis="inspect month 7", feature_or_rule_summary="tune tau"
    )
    assert sb.evaluate_proposal(p_tok, lambda _: {"pr_auc": 0.9, "roc_auc": 0.95}).status == "blocked_blind_lock"
    p_ok = AgentExperimentProposal(
        proposal_id="p_ok", dataset_id="baf", hypothesis="tune window on m0-m3", feature_or_rule_summary="add lag"
    )
    assert sb.evaluate_proposal(p_ok, lambda _: {"pr_auc": 0.6, "roc_auc": 0.92}).status == "blocked_blind_lock"

    # Verifier respects dynamic high_risk_prob_threshold (0.20 allows 0.16 without AIDA, 0.15 blocks)
    out = {
        "decision_id": "dec_1",
        "needs_human_review": True,
        "recommended_action": "approve",
        "reported_challenger_prob": 0.16,
        "reported_champion_score": 520.0,
        "cited_features": [],
        "cited_policy_codes": ["CL_01"],
        "summary": "Review note.",
        "evidence_points": ["Clean history."],
    }
    ctx = {"decision_id": "dec_1", "challenger_prob": 0.16, "champion_score": 520.0, "action": "manual_review"}
    clauses = [{"code": "CL_01", "text": "Baseline review clause"}]
    ok_strict, errs_s, _ = verify_triage_output_detailed(
        out, decision_ctx=ctx,
        attributions={}, valid_clauses=clauses, aida_required=False, high_risk_prob_threshold=0.15,
    )
    ok_dyn, errs_d, _ = verify_triage_output_detailed(
        out, decision_ctx=ctx,
        attributions={}, valid_clauses=clauses, aida_required=False, high_risk_prob_threshold=0.20,
    )
    assert not ok_strict and "ASYMMETRIC_RELAXATION_WITHOUT_AIDA" in errs_s
    assert ok_dyn, f"expected ok_dyn=True, got errs={errs_d}"


def test_demo_cli_and_shadow_pnl(tmp_path: pathlib.Path) -> None:
    rc = cli_main(["demo", "--out-dir", str(tmp_path / "demo"), "--rows", "1800"])
    assert rc == 0
    summary = json.loads((tmp_path / "demo" / "demo_summary.json").read_text(encoding="utf-8"))
    assert summary["rule_engine_parity"]["zen_vs_python_mismatches"] == 0
    assert (tmp_path / "demo" / "demo_shadow_pnl.md").exists()

    df = pl.DataFrame({"fraud_bool": [1, 1, 0, 0], "action": ["reject", "approve", "approve", "reject"], "amt": [1000.0, 500.0, 100.0, 100.0]})
    pq = tmp_path / "scored.parquet"
    df.write_parquet(pq)
    rc_pnl = cli_main(["shadow-pnl", "--data", str(pq), "--amount-col", "amt", "--out-dir", str(tmp_path / "pnl")])
    assert rc_pnl == 0
    pnl = json.loads((tmp_path / "pnl" / "shadow_pnl.json").read_text(encoding="utf-8"))
    assert pnl["baseline_approve_all"]["fraud_loss"] == 1500.0
    assert pnl["riskguard_tiered"]["fraud_dollars_saved"] == 1000.0

    # Pure helper check
    p_direct = compute_shadow_pnl(np.array([1, 0]), np.array(["reject", "approve"]), econ=UnitEconomics(fraud_loss_per_case=1000.0))
    assert p_direct["riskguard_tiered"]["net_savings_vs_approve_all"] > 1000.0


def test_outcomes_feedback_persisted_kill_switch_and_rules_pointer(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pandas as pd
    import yaml

    from riskguard.data.shared_features import transform_batch_df
    from riskguard.gateway import api as api_mod
    from riskguard.modeling.challenger import MonotoneLightGBMChallenger
    from riskguard.modeling.scorecard import PDOScorecard
    from tests.conftest import make_test_auth_headers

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
    rules_path.write_text(yaml.safe_dump(_sample_rules()), encoding="utf-8")
    ks_path = tmp_path / "ks.yaml"
    ks_path.write_text("mode: normal\nllm_triage_enabled: false\n", encoding="utf-8")
    db_path = tmp_path / "audit.db"
    policy = PolicyParams(tau_rej=0.40, tau_rev=0.15, tau_step=0.05, q0=0.04, q1=0.99)

    ctx = GatewayContext(
        db_path=db_path, champion=champ, challenger=chall,
        policy=policy, rules_path=rules_path, kill_switch_path=ks_path,
    )
    client = TestClient(create_app(ctx), headers=make_test_auth_headers("risk_officer", "gw_officer"))

    r_eval = client.post("/v1/risk/evaluate", json={"idempotency_key": "k_out_1", "features": _base_row()})
    assert r_eval.status_code == 200
    dec_id = r_eval.json()["decision_id"]

    r_miss = client.post("/v1/risk/outcomes", json={"decision_id": "dec_missing", "true_label": 1, "loss_amount": 50.0})
    assert r_miss.status_code == 404

    r_ok = client.post("/v1/risk/outcomes", json={"decision_id": dec_id, "true_label": 1, "loss_amount": 420.5})
    assert r_ok.status_code == 200
    r_dup = client.post("/v1/risk/outcomes", json={"decision_id": dec_id, "true_label": 1, "loss_amount": 420.5})
    assert r_dup.status_code == 409

    # Immutable trigger blocks mutation on outcomes
    with pytest.raises(sqlite3.IntegrityError):
        ctx.conn.execute("UPDATE outcomes SET true_label = 0 WHERE decision_id = ?", (dec_id,))

    r_sum = client.get("/v1/risk/outcomes/summary")
    assert r_sum.status_code == 200 and r_sum.json()["n_matured"] == 1 and r_sum.json()["total_fraud_loss"] == 420.5

    # Persist kill-switch runtime override & survive GatewayContext reload
    ctx.persist_runtime_override("champion_only", False)
    ctx.conn.close()
    ctx2 = GatewayContext(
        db_path=db_path, champion=champ, challenger=chall,
        policy=policy, rules_path=rules_path, kill_switch_path=ks_path,
    )
    assert ctx2.read_kill_switch() == ("champion_only", False)
    ctx2.conn.close()

    # resolve_active_rules_path reads pointer cleanly
    fake_root = tmp_path / "repo"
    (fake_root / "configs").mkdir(parents=True)
    alt = fake_root / "configs" / "alt_rules.yaml"
    alt.write_text(yaml.safe_dump(_sample_rules()), encoding="utf-8")
    (fake_root / "configs" / "rules_active.json").write_text(
        json.dumps({"active_rules_path": str(alt)}), encoding="utf-8"
    )
    monkeypatch.setattr(api_mod, "REPO_ROOT", fake_root)
    assert resolve_active_rules_path() == alt


def test_v711_round2_hardening_regressions(tmp_path: pathlib.Path) -> None:
    from riskguard.agents.verifier import verify_triage_output
    from riskguard.gateway.api import create_manifest_app

    # 1) Verifier AIDA fail-closed when override_justified omitted or None; wrapper forwards threshold
    out = {
        "decision_id": "d_aida",
        "needs_human_review": True,
        "recommended_action": "approve",
        "reported_challenger_prob": 0.30,
        "reported_champion_score": 410.0,
        "cited_features": [],
        "cited_policy_codes": ["CL_01"],
        "summary": "Review.",
        "evidence_points": ["Checked."],
    }
    ctx_d = {"decision_id": "d_aida", "challenger_prob": 0.30, "champion_score": 410.0, "action": "manual_review"}
    clauses = [{"code": "CL_01", "text": "Clause"}]
    for bad_aida in (
        {"counter_evidence_checked": True, "risk_signals_reviewed": ["high_prob"]},
        {"counter_evidence_checked": True, "risk_signals_reviewed": ["high_prob"], "override_justified": None},
        {"counter_evidence_checked": True, "risk_signals_reviewed": ["high_prob"], "override_justified": False},
    ):
        ok, errs = verify_triage_output(
            out, decision_ctx=ctx_d, attributions={}, valid_clauses=clauses,
            aida_required=True, aida_result=bad_aida,
        )
        assert not ok and "AIDA_BLOCKED_UNJUSTIFIED_RELAXATION" in errs
    with pytest.raises(ValueError, match="INVALID_HIGH_RISK_PROB_THRESHOLD"):
        verify_triage_output(
            out, decision_ctx=ctx_d, attributions={}, valid_clauses=clauses,
            aida_required=False, high_risk_prob_threshold=True,  # type: ignore[arg-type]
        )

    # 2) ZenEngine numeric string coercion parity with Python decision_core
    rules_num = {
        "version": "rules-num-v1",
        "rules": [
            {
                "id": "R_NUM", "priority": 10, "enabled": True, "status": "approved",
                "action": "manual_review", "conditions": {"amount_gt": 100.0},
            }
        ],
    }
    py_h, _, _ = evaluate_hard_rules({"amount": "150.5"}, rules_num)
    zen_h = ZenRuleEngineAdapter(rules_num).evaluate({"amount": "150.5"})
    assert [h["id"] for h in py_h] == ["R_NUM"] and [h["rule_id"] for h in zen_h] == ["R_NUM"]

    # 3) Kairos detects blind_guard ledger tamper even when eval_fn raises!
    class _TamperRaiseGuard:
        def __init__(self) -> None:
            self.n = 0

        def verify_chain(self) -> tuple[bool, int]:
            return True, self.n

    g = _TamperRaiseGuard()
    sb = KairosExperimentSandbox(baseline_pr_auc=0.5, baseline_roc_auc=0.9, blind_guard=g)

    def _boom(_: AgentExperimentProposal) -> dict[str, float]:
        g.n += 1
        raise RuntimeError("boom after tamper")

    v = sb.evaluate_proposal(
        AgentExperimentProposal(
            proposal_id="p_boom", dataset_id="baf", hypothesis="test raise", feature_or_rule_summary="tamper check"
        ),
        _boom,
    )
    assert v.status == "blocked_blind_lock"

    # 4) Dollar-CRC non-zero loss bound when tau=0 exceeds budget + Shadow P&L fail-closed & incumbent
    res_hi = fit_dollar_crc_threshold(
        np.array([0] * 50 + [1] * 60), np.full(110, 0.9), np.array([10.0] * 109 + [1000.0]), budget_alpha=0.01
    )
    assert res_hi.tau_auto_approve == 0.0 and res_hi.cal_dollar_loss_bound > 0.01

    with pytest.raises(ValueError, match="UNKNOWN_ACTION"):
        compute_shadow_pnl(np.array([1, 0]), np.array(["decline", "approve"]))
    with pytest.raises(ValueError, match="amounts must be finite"):
        compute_shadow_pnl(np.array([1, 0]), np.array(["reject", "approve"]), amounts=np.array([float("nan"), 10.0]))
    pnl_inc = compute_shadow_pnl(
        np.array([1, 0, 1, 0]),
        np.array(["reject", "approve", "approve", "approve"]),
        baseline_actions=np.array(["approve", "approve", "approve", "approve"]),
        econ=UnitEconomics(fraud_loss_per_case=1000.0),
    )
    assert pnl_inc["incumbent_comparison"]["incremental_net_savings"] > 0.0

    # 5) create_manifest_app fails closed without env vars (no silent BAF fallback)
    with pytest.raises(RuntimeError, match="MISSING_MANIFEST_ENV"):
        create_manifest_app("", "")

    # 6) SqliteVelocityStore drops out-of-window events & caps max_events_per_entity
    sq = SqliteVelocityStore(tmp_path / "vel_cap.db", max_events_per_entity=5)
    try:
        for i in range(10):
            sq.observe("e1", 1_000_000.0 + i, 10.0)
        sq.observe("e1", 100.0, 10.0)  # way older than 7d window -> dropped
        snap = sq.observe("e1", 1_000_020.0, 10.0)
        assert snap.cnt_1h == 5
    finally:
        sq.close()


def test_v720_outcome_events_raw_ess_demo_html_and_csv_pnl(tmp_path: pathlib.Path) -> None:
    from riskguard.gateway.api import GatewayContext, create_app
    from riskguard.governance.shadow_pnl import run_shadow_pnl_from_file
    from riskguard.modeling.shift_estimators import (
        density_ratio_weights_from_domain_prob,
    )
    from tests.conftest import make_test_auth_headers

    # 1) raw_ess_ratio < 0.05 triggers hard fallback EVEN IF clipped_ess_ratio >= 0.20!
    extreme_dom = np.concatenate([np.full(990, 0.01), np.full(10, 0.995)])
    w_info = density_ratio_weights_from_domain_prob(extreme_dom, clip_low=0.2, clip_high=5.0, min_ess_ratio=0.20)
    assert w_info["raw_ess_ratio"] < 0.05
    assert w_info["raw_ess_guard_triggered"] is True
    assert w_info["ess_guard_triggered_fallback"] is True
    assert w_info["fallback_mode"] == "CONSERVATIVE_SAFE_MODE"
    assert w_info["recommended_action"] == "DISABLE_WEIGHTING_FALLBACK_CONSERVATIVE_ACI"
    assert np.allclose(w_info["weights"], 1.0)

    # 2) demo outputs demo_scored.csv + demo_report.html and chains seamlessly into shadow-pnl (stdlib CSV)
    demo_dir = tmp_path / "demo72"
    assert cli_main(["demo", "--out-dir", str(demo_dir), "--rows", "1800"]) == 0
    scored_csv = demo_dir / "demo_scored.csv"
    report_html = demo_dir / "demo_report.html"
    assert scored_csv.exists() and report_html.exists()
    html_txt = report_html.read_text(encoding="utf-8")
    assert "<svg" in html_txt and "RiskGuard v7.2.1" in html_txt

    pnl_dir = tmp_path / "pnl72"
    assert cli_main([
        "shadow-pnl", "--data", str(scored_csv),
        "--baseline-action-col", "incumbent_action", "--amount-col", "amount",
        "--bootstrap-iters", "200", "--out-dir", str(pnl_dir),
    ]) == 0
    pnl_data = json.loads((pnl_dir / "shadow_pnl.json").read_text(encoding="utf-8"))
    assert "bootstrap" in pnl_data["riskguard_tiered"] and "incumbent_comparison" in pnl_data

    # Fail-closed on explicit missing column names
    with pytest.raises(ValueError, match="MISSING_COLUMN\\(baseline_action_col\\)"):
        run_shadow_pnl_from_file(scored_csv, baseline_action_col="no_such_col")
    with pytest.raises(ValueError, match="MISSING_COLUMN\\(amount_col\\)"):
        run_shadow_pnl_from_file(scored_csv, amount_col="no_such_amt")

    # 3) outcome_events append-only lifecycle (chargeback + partial recovery + representment reversal + idempotent replay)
    ctx = GatewayContext(
        db_path=tmp_path / "oe.db",
        champion=None,
        challenger=None,
        policy=PolicyParams(tau_rej=0.4, tau_rev=0.15, tau_step=0.05, q0=0.04, q1=0.99),
        rules_path=pathlib.Path("configs/hard_rules_v1.yaml"),
        kill_switch_path=pathlib.Path("configs/kill_switch.yaml"),
    )
    ctx.conn.execute(
        """
        INSERT INTO decisions (
            decision_id, idempotency_key, request_month, features_json, feature_sha256,
            model_version, rule_version, policy_version, champion_score, conformal_set,
            action, limit_multiplier, reason_codes_json, kill_switch_mode, latency_ms, trace_id, created_at
        ) VALUES ('dec_oe1', 'ik_oe1', 0, '{}', 'sha', 'm', 'r', 'p', 0.0, '{0}',
                  'approve', 1.0, '[]', 'normal', 1.0, 'tr', '2027-01-01T00:00:00+00:00')
        """
    )
    client = TestClient(create_app(ctx), headers=make_test_auth_headers("risk_officer", "oe_officer"))
    r1 = client.post("/v1/risk/outcome-events", json={
        "event_idempotency_key": "evt_1", "decision_id": "dec_oe1",
        "event_type": "chargeback_filed", "label_state": 1, "delta_loss_amount": 1000.0,
        "effective_at": "2026-12-10T00:00:00Z",
    })
    assert r1.status_code == 200 and r1.json()["idempotent_replay"] is False
    r1_rep = client.post("/v1/risk/outcome-events", json={
        "event_idempotency_key": "evt_1", "decision_id": "dec_oe1",
        "event_type": "chargeback_filed", "label_state": 1, "delta_loss_amount": 1000.0,
    })
    assert r1_rep.status_code == 200 and r1_rep.json()["idempotent_replay"] is True
    r2 = client.post("/v1/risk/outcome-events", json={
        "event_idempotency_key": "evt_2", "decision_id": "dec_oe1",
        "event_type": "partial_recovery", "label_state": 1, "delta_loss_amount": -350.0,
        "effective_at": "2026-12-20T00:00:00Z",
    })
    assert r2.status_code == 200
    s_mid = client.get("/v1/risk/outcome-events/summary").json()
    assert s_mid["n_events"] == 2 and s_mid["n_net_fraud"] == 1 and s_mid["net_fraud_loss"] == 650.0
    r3 = client.post("/v1/risk/outcome-events", json={
        "event_idempotency_key": "evt_3", "decision_id": "dec_oe1",
        "event_type": "representment_won", "label_state": 0, "delta_loss_amount": -650.0,
        "effective_at": "2026-12-28T00:00:00Z",
    })
    assert r3.status_code == 200
    s_end = client.get("/v1/risk/outcome-events/summary").json()
    assert s_end["n_net_fraud"] == 0 and s_end["net_fraud_loss"] == 0.0
    with pytest.raises(sqlite3.IntegrityError):
        ctx.conn.execute("DELETE FROM outcome_events WHERE event_idempotency_key = 'evt_1'")
    ctx.conn.close()
