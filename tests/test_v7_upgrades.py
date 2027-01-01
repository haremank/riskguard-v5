"""Comprehensive unit tests for RiskGuard v7.0 upgrades (A1-A3, B1-B4, C1-C4)."""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import polars as pl
import yaml

from riskguard.agents.kairos_sandbox import (
    AgentExperimentProposal,
    KairosExperimentSandbox,
    compute_dual_signal_agent_drift,
)
from riskguard.causal.dr_policy_eval import run_cross_fitted_dr_ope
from riskguard.cli import main as cli_main
from riskguard.data.manifest import SchemaRegistry
from riskguard.domains.origination.adverse_action import build_adverse_action_notice
from riskguard.domains.origination.waterfall import (
    OriginationRequest,
    run_origination_waterfall,
)
from riskguard.gateway.decision_core import PolicyParams, decide_single
from riskguard.gateway.universal_serving import GenericManifestPredictor
from riskguard.modeling.competition_upgrades import (
    _causal_multi_window_stats,
    screen_feature_time_consistency,
)
from riskguard.modeling.dollar_crc import (
    evaluate_dollar_crc,
    fit_dollar_crc_threshold,
    simulate_censored_delayed_aci,
)
from riskguard.modeling.online_state_and_graph import (
    InMemoryVelocityStore,
    SqliteVelocityStore,
    build_bounded_1hop_entity_features,
)
from riskguard.modeling.universal_pipeline import run_universal_train_eval


def _base_policy(**overrides) -> PolicyParams:
    kw = {
        "policy_version": "v7-test",
        "model_version": "m-v7",
        "tau_rej": 0.20,
        "tau_rev": 0.10,
        "tau_step": 0.03,
        "q0": 0.04,
        "q1": 0.99,
        "cp_gray_zone_triggers_step_up": False,
    }
    kw.update(overrides)
    return PolicyParams(**kw)


def test_a1_a2_shadow_canary_depends_on_ttl_and_constraint_downgrade() -> None:
    rules = {
        "version": "rules-v7",
        "rules": [
            {"id": "R_BASE", "priority": 1, "status": "approved", "enabled": True, "action": "step_up_cap", "conditions": {"x_gt": 1}},
            {"id": "R_DEP", "priority": 2, "status": "approved", "enabled": True, "depends_on": ["R_BASE"], "action": "manual_review", "conditions": {"y_gt": 2}},
            {"id": "R_SHADOW", "priority": 3, "status": "approved", "enabled": True, "mode": "shadow", "action": "reject", "conditions": {"z_gt": 0}},
            {"id": "R_EXPIRED", "priority": 4, "status": "approved", "enabled": True, "expires_at": "2020-01-01T00:00:00Z", "action": "reject", "conditions": {"z_gt": 0}},
        ],
    }
    # R_SHADOW logs without rejecting; R_EXPIRED ignored; R_DEP fires only when R_BASE matches
    d1 = decide_single(features={"x": 0, "y": 5, "z": 1}, champion_prob=0.01, challenger_prob=0.01, rule_config=rules, policy=_base_policy())
    assert d1.action == "approve"
    assert d1.hard_rule_hits == []
    assert d1.shadow_rule_hits == ["R_SHADOW"]

    # Shadow rule hit MUST NOT satisfy downstream enforce rule's depends_on!
    rules_sh_dep = {
        "version": "rules-v7-sd",
        "rules": [
            {"id": "R_SH", "priority": 1, "status": "approved", "enabled": True, "mode": "shadow", "action": "step_up_cap", "conditions": {"x_gt": 0}},
            {"id": "R_ENF", "priority": 2, "status": "approved", "enabled": True, "depends_on": ["R_SH"], "action": "reject", "conditions": {"x_gt": 0}},
            {"id": "R_BAD_TTL", "priority": 3, "status": "approved", "enabled": True, "expires_at": "not-a-date", "action": "reject", "conditions": {"x_gt": 0}},
        ],
    }
    ds = decide_single(features={"x": 5}, champion_prob=0.01, challenger_prob=0.01, rule_config=rules_sh_dep, policy=_base_policy())
    assert ds.action == "approve" and ds.hard_rule_hits == [] and ds.shadow_rule_hits == ["R_SH"]

    d2 = decide_single(features={"x": 5, "y": 5, "z": 1}, champion_prob=0.01, challenger_prob=0.01, rule_config=rules, policy=_base_policy())
    assert d2.action == "manual_review"
    assert d2.hard_rule_hits == ["R_BASE", "R_DEP"]

    # Policy constraint violation downgrade prevents silent auto-reject
    pol_dg = _base_policy(policy_constraint_violated=True, constraint_violation_action="manual_review")
    d3 = decide_single(features={"x": 0, "y": 0, "z": 0}, champion_prob=0.35, challenger_prob=0.35, rule_config=rules, policy=pol_dg)
    assert d3.action == "manual_review"
    assert d3.priority_level == "P2_CONSTRAINT_DOWNGRADE"


def test_a3_cli_rules_replay_and_atomic_rollback(tmp_path: pathlib.Path, capsys) -> None:
    rules_path = tmp_path / "r.yaml"
    rules_path.write_text(
        yaml.safe_dump({
            "version": "rv7",
            "rules": [
                {"id": "R1", "priority": 1, "status": "approved", "enabled": True, "action": "manual_review", "conditions": {"score_gt": 0.5}},
                {"id": "R2", "priority": 2, "status": "approved", "enabled": True, "mode": "shadow", "action": "reject", "conditions": {"score_gt": 0.2}},
            ],
        }),
        encoding="utf-8",
    )
    pq_path = tmp_path / "d.parquet"
    pl.DataFrame({"score": [0.1, 0.3, 0.8, 0.9], "fraud_bool": [0, 0, 1, 0]}).write_parquet(pq_path)
    assert cli_main(["rules", "replay", "--rules", str(rules_path), "--data", str(pq_path), "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["enforced_hits"] == 2 and rep["shadow_hits"] == 3 and rep["recall"] == 1.0

    ptr = tmp_path / "active.json"
    assert cli_main(["rules", "rollback", "--target", str(rules_path), "--pointer", str(ptr), "--json"]) == 0
    saved = json.loads(ptr.read_text(encoding="utf-8"))
    assert saved["rule_version"] == "rv7"


def test_b1_causal_first_tx_counted_and_drift_screener() -> None:
    dts = np.array([100.0, 200.0, 500.0])
    keys = ["u1", "u1", "u2"]
    amts = np.array([10.0, 20.0, 30.0])
    out = _causal_multi_window_stats(dts, keys, amts, prefix="u")
    # First tx for u1 has 0 prior; 2nd tx MUST see 1st tx inside 1h/24h/7d!
    assert out["u_cnt_1h"][0] == 0.0
    assert out["u_cnt_1h"][1] == 1.0
    assert out["u_cnt_24h"][1] == 1.0
    assert out["u_cnt_7d"][1] == 1.0
    assert out["u_cnt_1h"][2] == 0.0

    rng = np.random.default_rng(0)
    months = np.array([0] * 300 + [2] * 300)
    drift_col = months.astype(np.float64) + rng.normal(0, 0.1, 600)
    stable_col = rng.normal(0, 1.0, 600)
    dropped = screen_feature_time_consistency(
        np.column_stack([drift_col, stable_col]), months, ["anchor_day", "stable_feat"], max_single_feature_auc=0.80
    )
    assert "anchor_day" in dropped and "stable_feat" not in dropped


def test_b2_dollar_crc_and_censored_delayed_aci() -> None:
    # Verify finite-sample CRC expectation guarantee across multiple random splits
    leak_rates = []
    auto_rates = []
    for sd in range(10):
        rng = np.random.default_rng(100 + sd)
        n = 3000
        y = (rng.random(n) < 0.08).astype(np.int64)
        p = np.clip(y * rng.uniform(0.15, 0.95, n) + (1 - y) * rng.uniform(0.0, 0.30, n), 0.0, 1.0)
        amt = np.where(y == 1, rng.uniform(100.0, 1000.0, n), rng.uniform(10.0, 100.0, n))
        res = fit_dollar_crc_threshold(y[:1500], p[:1500], amt[:1500], budget_alpha=0.10, min_positives=10)
        assert res.cal_dollar_loss_bound <= 0.10
        ev = evaluate_dollar_crc(y[1500:], p[1500:], amt[1500:], res)
        leak_rates.append(ev["dollar_leakage_rate"])
        auto_rates.append(ev["auto_approve_rate"])
    assert float(np.mean(leak_rates)) <= 0.10
    assert float(np.mean(auto_rates)) > 0.50

    rng = np.random.default_rng(42)
    n = 3000
    y = (rng.random(n) < 0.08).astype(np.int64)
    p = np.clip(y * rng.uniform(0.15, 0.95, n) + (1 - y) * rng.uniform(0.0, 0.30, n), 0.0, 1.0)
    amt = np.where(y == 1, rng.uniform(100.0, 1000.0, n), rng.uniform(10.0, 100.0, n))
    aci = simulate_censored_delayed_aci(
        y[1500:], p[1500:], amt[1500:],
        init_y_cal=y[:1500], init_p_cal=p[:1500], init_amt_cal=amt[:1500],
        budget_alpha=0.15, n_batches=5, mean_lag_batches=1.0,
    )
    assert len(aci["batches"]) == 5
    assert "censored_fraud_events_unobserved" in aci


def test_b3_velocity_stores_and_bounded_1hop(tmp_path: pathlib.Path) -> None:
    mem = InMemoryVelocityStore()
    s1 = mem.observe("card_1", 1000.0, 50.0)
    s2 = mem.observe("card_1", 1500.0, 80.0)
    assert s1.cnt_1h == 0 and s2.cnt_1h == 1 and s2.prev_amt_diff == 30.0

    sq = SqliteVelocityStore(tmp_path / "vel.db")
    try:
        q1 = sq.observe("card_1", 1000.0, 50.0)
        q2 = sq.observe("card_1", 1500.0, 80.0)
        assert q1.cnt_1h == 0 and q2.cnt_1h == 1 and q2.prev_amt_diff == 30.0
    finally:
        sq.close()

    df = pd.DataFrame({
        "card1": ["c1", "c1", "c2", "c1"],
        "addr1": ["a1", "a2", "a1", "a3"],
        "P_emaildomain": ["g", "g", "y", "g"],
    })
    hop = build_bounded_1hop_entity_features(df, max_degree=2)
    assert hop["hop1_card1_uniq_addr1"].iloc[0] == 2.0  # bounded at max_degree=2!


def test_b4_cross_fitted_dr_ope() -> None:
    rng = np.random.default_rng(7)
    n = 1200
    y = (rng.random(n) < 0.03).astype(np.int64)
    p = np.clip(0.01 + 0.25 * y + rng.uniform(0, 0.04, n), 1e-4, 0.99)
    res = run_cross_fitted_dr_ope(p, y, n_folds=4, censor_rejected=True)
    assert res["cross_fitted_folds"] == 4 and res["censor_rejected"] is True
    assert "dr" in res and "oracle_value" in res


def test_c1_generic_manifest_serving_roundtrip(tmp_path: pathlib.Path) -> None:
    gmsc = SchemaRegistry().get("gmsc")
    n = 500
    synth = pl.DataFrame({
        "SeriousDlqin2yrs": [1 if i % 6 == 0 else 0 for i in range(n)],
        "RevolvingUtilizationOfUnsecuredLines": [0.9 if i % 6 == 0 else 0.1 for i in range(n)],
        "age": [30 + (i % 35) for i in range(n)],
        "DebtRatio": [0.8 if i % 6 == 0 else 0.2 for i in range(n)],
    })
    art_dir = tmp_path / "gmsc_v7"
    run_universal_train_eval(synth, gmsc, out_dir=art_dir, n_estimators=25)
    pred = GenericManifestPredictor.load_from_dir(art_dir, expected_dataset_manifest=gmsc)
    hi = pred.predict_one({"RevolvingUtilizationOfUnsecuredLines": 0.95, "DebtRatio": 0.9})
    lo = pred.predict_one({"RevolvingUtilizationOfUnsecuredLines": 0.02, "DebtRatio": 0.05})
    assert hi["prob"] > lo["prob"] and hi["dataset_id"] == "gmsc"


def test_c3_kairos_lite_sandbox_and_dual_signal_drift(tmp_path: pathlib.Path) -> None:
    otel_path = tmp_path / "otel.jsonl"
    sb = KairosExperimentSandbox(baseline_pr_auc=0.50, baseline_roc_auc=0.90, otel_sink_path=otel_path, max_experiments=2)

    # Blind-split proposal hard blocked
    v_blk = sb.evaluate_proposal(
        AgentExperimentProposal(proposal_id="p_blind", dataset_id="ieee_cis", hypothesis="peek test", feature_or_rule_summary="feat_x", touches_blind_split=True),
        lambda _p: {"pr_auc": 0.99, "roc_auc": 0.99},
    )
    assert v_blk.status == "blocked_blind_lock"

    # Winning proposal -> pending_human_approval (never auto-deployed)
    v_ok = sb.evaluate_proposal(
        AgentExperimentProposal(proposal_id="p_win", dataset_id="ieee_cis", hypothesis="1-hop degree", feature_or_rule_summary="card-addr"),
        lambda _p: {"pr_auc": 0.515, "roc_auc": 0.902},
    )
    assert v_ok.status == "pending_human_approval"
    assert otel_path.exists() and "kairos.evaluate_proposal" in otel_path.read_text(encoding="utf-8")

    # Budget enforced
    sb.evaluate_proposal(
        AgentExperimentProposal(proposal_id="p_2", dataset_id="ieee_cis", hypothesis="minor", feature_or_rule_summary="feat_y"),
        lambda _p: {"pr_auc": 0.500, "roc_auc": 0.900},
    )
    v_bud = sb.evaluate_proposal(
        AgentExperimentProposal(proposal_id="p_3", dataset_id="ieee_cis", hypothesis="over budget", feature_or_rule_summary="feat_z"),
        lambda _p: {"pr_auc": 0.99, "roc_auc": 0.99},
    )
    assert v_bud.status == "blocked_budget"

    # Dual-signal drift detector
    d = compute_dual_signal_agent_drift(
        np.full(100, 0.2), np.full(100, 0.9),
        ["approve"] * 80 + ["reject"] * 20,
        ["approve"] * 20 + ["reject"] * 80,
    )
    assert d["drift_alert"] is True and d["confidence_psi"] > 0.20

    d_empty = compute_dual_signal_agent_drift(np.array([np.nan]), np.array([0.5]), ["approve"], ["approve"])
    assert d_empty["drift_alert"] is True and d_empty["recommendation"] == "INSUFFICIENT_DATA"


def test_c4_origination_counteroffer_haircut_and_adverse_fallback() -> None:
    class _B:
        def soft_pull(self, _tok: str) -> dict[str, float]:
            return {"pd_12m": 0.20}

        def hard_pull(self, _tok: str, *, consent_granted: bool) -> dict[str, float]:
            assert consent_granted
            return {"pd_12m": 0.20}

    dec = run_origination_waterfall(
        OriginationRequest("tok", 2000.0, 10000.0, 200.0, hard_pull_consent=True),
        _B(),
    )
    assert dec.action == "counteroffer"
    assert dec.counteroffer_limit is not None and dec.counteroffer_limit < 2000.0

    notice = build_adverse_action_notice(
        jurisdiction="US", action_taken="decline", internal_codes=["UNMAPPED_CUSTOM_CODE", "customer_age"], bureau_used=True
    )
    assert len(notice.principal_reasons) == 1
    assert notice.principal_reasons[0]["code"] == "UNMAPPED_CUSTOM_CODE"
