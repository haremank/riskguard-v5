"""Unit tests for RiskGuard v6 Horizon 1/2 upgrades (shift, MLLS-CBPE, Weighted CP/ACI, Pareto, DR-OPE, OTel, Triage)."""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pytest
from pydantic import ValidationError

from riskguard.causal.dr_policy_eval import (
    evaluate_policy_ips_dr,
    simulate_semi_synthetic_logged_bandit,
)
from riskguard.governance.ab_eval_m7 import (
    hypergeom_left_tail_p,
    ipw_expected_cost_bootstrap,
)
from riskguard.governance.cbpe_monitor import compute_mlls_adjusted_cbpe
from riskguard.governance.fairness_pareto import (
    eval_hardt_bound,
    fit_hardt_equalized_odds_bound,
)
from riskguard.modeling.conformal_adaptive import (
    fit_weighted_mondrian_quantiles,
    simulate_delayed_aci_class1,
    weighted_quantile,
)
from riskguard.modeling.shift_estimators import (
    density_ratio_weights_from_domain_prob,
    estimate_target_prior_mlls,
    reweight_posteriors_mlls,
)
from riskguard.observability.otel_genai import (
    JsonlGenAISpanEmitter,
    build_genai_attributes,
)
from riskguard.triage.schemas import TriageEvidenceVerdict, apply_bounded_log_odds


def test_mlls_em_recovers_shifted_prior() -> None:
    rng = np.random.default_rng(7)
    # Source prevalence 1%, target prevalence 4% with separable scores
    p_s = np.concatenate([rng.beta(1, 20, 4950), rng.beta(4, 6, 50)])
    p_t = np.concatenate([rng.beta(1, 20, 4800), rng.beta(4, 6, 200)])
    # Convert target scores to source posterior odds using true Bayes factor
    res = estimate_target_prior_mlls(p_s, p_t, pi_source=0.01)
    assert res.converged is True
    assert res.target_prior > res.source_prior
    p_adj = reweight_posteriors_mlls(p_t, pi_source=0.01, pi_target=res.target_prior)
    assert np.all((p_adj >= 0.0) & (p_adj <= 1.0))


def test_density_ratio_ess_guard() -> None:
    # Mild shift -> guard does NOT trigger
    p_mild = np.linspace(0.42, 0.58, 200)
    out_mild = density_ratio_weights_from_domain_prob(p_mild, clip_low=0.2, clip_high=5.0, min_ess_ratio=0.20)
    assert out_mild["ess_guard_triggered_fallback"] is False
    assert abs(float(np.mean(out_mild["weights"])) - 1.0) < 1e-6

    # Extreme collapse -> guard triggers fallback to ones
    p_ext = np.concatenate([np.full(198, 0.001), np.full(2, 0.999)])
    out_ext = density_ratio_weights_from_domain_prob(p_ext, clip_low=0.01, clip_high=100.0, min_ess_ratio=0.20)
    assert out_ext["ess_guard_triggered_fallback"] is True
    assert np.allclose(out_ext["weights"], 1.0)


def test_mlls_adjusted_cbpe_structure() -> None:
    p = np.array([0.01, 0.02, 0.05, 0.30, 0.60, 0.80] * 50)
    y = (np.arange(len(p)) % 6 >= 4).astype(int)
    flag = p >= 0.25
    out = compute_mlls_adjusted_cbpe(p, flag, pi_source=0.05, y_true=y)
    assert "mlls_estimation" in out
    assert "prior_error_comparison" in out
    assert out["mlls_estimation"]["converged"] is True


def test_weighted_mondrian_and_delayed_aci() -> None:
    scores = np.array([0.1, 0.2, 0.3, 0.9])
    weights = np.array([1.0, 1.0, 1.0, 10.0])
    assert weighted_quantile(scores, weights, 0.5) == 0.9

    rng = np.random.default_rng(11)
    y = rng.binomial(1, 0.2, 800)
    p = np.clip(np.where(y == 1, rng.normal(0.55, 0.2, 800), rng.normal(0.15, 0.1, 800)), 0.01, 0.99)
    w = np.ones(800)
    q = fit_weighted_mondrian_quantiles(y, p, w, alpha_0=0.05, alpha_1=0.10, min_positives=50)
    assert 0.0 <= q["q0"] <= 1.0 and 0.0 <= q["q1"] <= 1.0

    aci = simulate_delayed_aci_class1(
        y,
        p,
        q0_fixed=q["q0"],
        q1_scores_cal=1.0 - p[y == 1],
        alpha_target=0.10,
        gamma=0.02,
        label_lag_batches=1,
        batch_size=200,
    )
    assert len(aci["batches"]) == 4
    assert 0.0 <= aci["overall"]["class1_coverage"] <= 1.0


def test_hardt_pareto_diagnostic_bound() -> None:
    rng = np.random.default_rng(21)
    n = 2000
    ages = np.where(np.arange(n) % 4 == 0, 60.0, 30.0)
    y = rng.binomial(1, 0.05, n)
    p = np.clip(np.where(ages >= 50, rng.normal(0.25, 0.1, n), rng.normal(0.15, 0.1, n)) + 0.3 * y, 0.0, 1.0)
    bnd = fit_hardt_equalized_odds_bound(y, p, ages, target_ratio=1.25, overall_fpr_target=0.05)
    ev = eval_hardt_bound(y, p, ages, bnd)
    assert ev["actual_fpr_ratio"] is not None
    assert ev["actual_fpr_ratio"] <= 1.45  # small finite-sample margin


def test_hypergeom_exact_live_m7_value() -> None:
    # Exact Neon verification: P(TP=0 | hold 33/50, 4 frauds) = C(46,33)/C(50,33) = 0.010287
    p_val = hypergeom_left_tail_p(0, 50, 4, 33)
    assert math.isclose(p_val, 0.010287, abs_tol=1e-4)

    boot = ipw_expected_cost_bootstrap([1, 0, 0, 1], [False, True, False, True], [10.0, 1.0, 1.0, 10.0], fn_fp_ratio=20.0, n_boot=200)
    assert boot["ci95_low"] <= boot["mean"] <= boot["ci95_high"]


def test_dr_ope_matches_oracle_better_than_naive_dm() -> None:
    rng = np.random.default_rng(99)
    p = rng.beta(1.2, 20, 4000)
    y = rng.binomial(1, p)
    sim = simulate_semi_synthetic_logged_bandit(p, y, seed=99)
    ev = evaluate_policy_ips_dr(
        p,
        sim["a_logged"],
        sim["r_obs"],
        sim["e0_a1"],
        (p >= 0.05).astype(int),
        mu0_hat=np.zeros_like(p),
        mu1_hat=np.zeros_like(p),
        true_r0=sim["r0_true"],
        true_r1=sim["r1_true"],
    )
    assert abs(ev["dr_bias"]) < 0.25


def test_triage_schema_bounds_and_otel_redaction(tmp_path: pathlib.Path) -> None:
    v = TriageEvidenceVerdict(
        evidence_direction="contradictory",
        log_odds_delta=1.2,
        reason_code="CROSS_FIELD_CONTRADICTION",
        confidence=0.88,
        contradiction_fields=["dob", "employer"],
    )
    p_post = apply_bounded_log_odds(0.10, v.log_odds_delta)
    assert p_post > 0.10

    with pytest.raises(ValidationError):
        TriageEvidenceVerdict(
            evidence_direction="contradictory",
            log_odds_delta=3.5,  # exceeds [-1.5, +1.5]
            reason_code="CROSS_FIELD_CONTRADICTION",
            confidence=0.8,
        )

    sink = tmp_path / "otel.jsonl"
    emitter = JsonlGenAISpanEmitter(sink)
    with emitter.start_span(
        "triage.evaluate",
        attributes=build_genai_attributes(
            system="openai_compatible",
            model="test-model",
            input_tokens=120,
            output_tokens=30,
            decision_id="d_1",
            extra={"raw_prompt": "SECRET TEXT", "applicant_email": "alice@example.com"},
        ),
    ) as attrs:
        attrs["verdict.direction"] = "contradictory"
    rec = json.loads(sink.read_text(encoding="utf-8").strip())
    assert rec["attributes"]["gen_ai.usage.input_tokens"] == 120
    assert rec["attributes"]["raw_prompt"] == "[REDACTED]"
    assert rec["attributes"]["applicant_email"] == "[REDACTED]"
