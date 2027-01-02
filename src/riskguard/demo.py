"""Zero-data 60-second `riskguard demo` runner (synthetic drift-aware sample, zero real PII).

Showcases RiskGuard's full governance loop without downloading Kaggle datasets:
1. Generates a deterministic 3,600-row synthetic account/transaction stream with temporal drift.
2. Runs strict causal split (train / cal / OOT blind).
3. Fits calibrated scoring model (LogisticRegression baseline, zero heavy-extra lock-in).
4. Computes Mondrian CP coverage vs Marginal CP collapse + Dollar-CRC / Delayed-ACI exposure budget.
5. Verifies GoRules ZenEngine vs decision_core.evaluate_hard_rules() 100% parity (shadow/canary/TTL/depends_on).
6. Emits Shadow P&L Markdown + JSON summary into `--out-dir` and prints a concise terminal overview.
"""
from __future__ import annotations

import json
import pathlib
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from riskguard.gateway.decision_core import (
    PolicyParams,
    decide_single,
    evaluate_hard_rules,
)
from riskguard.gateway.zen_rules import ZenRuleEngineAdapter
from riskguard.governance.shadow_pnl import (
    UnitEconomics,
    compute_shadow_pnl,
    render_shadow_pnl_markdown,
)
from riskguard.modeling.dollar_crc import (
    evaluate_dollar_crc,
    fit_dollar_crc_threshold,
    simulate_censored_delayed_aci,
)
from riskguard.modeling.mondrian_cp import (
    evaluate_conformal_coverage,
    fit_marginal_quantile,
    fit_mondrian_quantiles,
    mondrian_predict_sets_batch,
)


def _generate_synthetic_stream(n_rows: int = 3600, seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    period = np.repeat(np.arange(6), n_rows // 6)
    if len(period) < n_rows:
        period = np.concatenate([period, np.full(n_rows - len(period), 5)])

    velocity = rng.gamma(shape=2.0, scale=1.5, size=n_rows)
    # Introduce realistic covariate drift in OOT period 5
    velocity[period >= 5] *= 1.35
    device_emails = rng.poisson(lam=1.1 + 0.12 * period, size=n_rows)
    name_email_sim = np.clip(rng.beta(a=3.5, b=1.6, size=n_rows), 0.0, 1.0)
    amount = np.round(np.clip(rng.lognormal(mean=4.8, sigma=0.9, size=n_rows), 20.0, 5000.0), 2)

    logit = (
        -4.4
        + 0.42 * velocity
        + 0.72 * np.maximum(device_emails - 1, 0)
        - 2.4 * name_email_sim
        + 0.00055 * amount
        + 0.14 * (period >= 5)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, prob).astype(np.int64)
    return {
        "period": period,
        "velocity": velocity,
        "device_emails": device_emails,
        "name_email_sim": name_email_sim,
        "amount": amount,
        "y": y,
    }


def _demo_rules() -> dict[str, Any]:
    return {
        "version": "demo-rules-v1",
        "rules": [
            {
                "id": "DEMO_MULTI_EMAIL",
                "priority": 10,
                "enabled": True,
                "status": "approved",
                "mode": "enforce",
                "action": "manual_review",
                "reason_code": "RC_DEMO_MULTI_EMAIL",
                "conditions": {"device_distinct_emails_8w_ge": 3, "name_email_similarity_lt": 0.35},
            },
            {
                "id": "DEMO_SHADOW_EXPERIMENT",
                "priority": 20,
                "enabled": True,
                "status": "approved",
                "mode": "shadow",
                "action": "reject",
                "reason_code": "RC_DEMO_SHADOW",
                "conditions": {"velocity_ge": 4.0},
            },
            {
                "id": "DEMO_EXPIRED_RULE",
                "priority": 30,
                "enabled": True,
                "status": "approved",
                "mode": "enforce",
                "expires_at": "2020-01-01T00:00:00+00:00",
                "action": "reject",
                "reason_code": "RC_DEMO_EXPIRED",
                "conditions": {"amount_gt": 1.0},
            },
            {
                "id": "DEMO_FOLLOWUP_GATE",
                "priority": 5,  # Intentionally LOWER priority number than parent DEMO_MULTI_EMAIL!
                "enabled": True,
                "status": "approved",
                "mode": "enforce",
                "depends_on": ["DEMO_MULTI_EMAIL"],
                "action": "reject",
                "reason_code": "RC_DEMO_ESCALATE",
                "conditions": {"amount_gt": 800.0},
            },
            {
                "id": "DEMO_CANARY_RULE",
                "priority": 40,
                "enabled": True,
                "status": "approved",
                "mode": "canary",
                "traffic_pct": 10.0,
                "action": "step_up_cap",
                "reason_code": "RC_DEMO_CANARY",
                "conditions": {"velocity_ge": 2.5},
            },
        ],
    }


def run_demo(*, out_dir: pathlib.Path, n_rows: int = 3600, seed: int = 42) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = _generate_synthetic_stream(n_rows=n_rows, seed=seed)
    X = np.column_stack([data["velocity"], data["device_emails"], data["name_email_sim"], np.log1p(data["amount"])])
    y = data["y"]
    p = data["period"]
    amt = data["amount"]

    tr = p <= 2
    cal = (p == 3) | (p == 4)
    oot = p == 5

    clf = LogisticRegression(max_iter=500)
    clf.fit(X[tr], y[tr])
    p_cal = clf.predict_proba(X[cal])[:, 1]
    p_oot = clf.predict_proba(X[oot])[:, 1]
    y_cal, y_oot = y[cal], y[oot]
    amt_cal, amt_oot = amt[cal], amt[oot]

    # 1) Mondrian vs Marginal CP
    mq = fit_mondrian_quantiles(y_cal, p_cal, alpha_0=0.05, alpha_1=0.10, min_positives=20)
    q0, q1 = mq.q0, mq.q1
    q_marg = fit_marginal_quantile(y_cal, p_cal, alpha=0.10)
    mond_sets = mondrian_predict_sets_batch(p_oot, q0, q1)
    marg_sets = mondrian_predict_sets_batch(p_oot, q_marg, q_marg)
    mond_cov = evaluate_conformal_coverage(y_oot, mond_sets)
    marg_cov = evaluate_conformal_coverage(y_oot, marg_sets)

    # 2) Dollar-CRC & Right-Censored Delayed-ACI
    crc = fit_dollar_crc_threshold(y_cal, p_cal, amt_cal, budget_alpha=0.15, min_positives=20)
    crc_eval = evaluate_dollar_crc(y_oot, p_oot, amt_oot, crc)
    aci_eval = simulate_censored_delayed_aci(
        y_oot, p_oot, amt_oot,
        init_y_cal=y_cal, init_p_cal=p_cal, init_amt_cal=amt_cal,
        budget_alpha=0.15, n_batches=4, gamma=0.04, mean_lag_batches=1.0, seed=seed,
    )

    # 3) GoRules ZenEngine vs decision_core exact semantic parity (shadow / expired / topological depends_on)
    rules = _demo_rules()
    now_utc = datetime.now(UTC)
    zen_adapter = ZenRuleEngineAdapter(rules, now_utc=now_utc)
    policy = PolicyParams(
        tau_rej=0.35, tau_rev=0.14, tau_step=0.06, q0=q0, q1=q1,
        cp_gray_zone_triggers_step_up=False, policy_version="demo-policy-v1",
    )
    oot_idx = np.where(oot)[0]
    actions: list[str] = []
    parity_mismatches = 0
    shadow_hits = 0
    for k, i in enumerate(oot_idx):
        feats = {
            "routing_key": f"demo_req_{i}",
            "device_distinct_emails_8w": int(data["device_emails"][i]),
            "name_email_similarity": float(data["name_email_sim"][i]),
            "velocity": float(data["velocity"][i]),
            "amount": float(amt[i]),
            "proposed_credit_limit": float(amt[i]),
        }
        py_hits, _, _ = evaluate_hard_rules(feats, rules, include_shadow=False, now_utc=now_utc)
        zen_hits = zen_adapter.evaluate(feats, now_utc=now_utc)
        if [str(h["id"]) for h in py_hits] != [str(h["rule_id"]) for h in zen_hits]:
            parity_mismatches += 1
        dec = decide_single(
            features=feats, champion_prob=float(p_oot[k]), challenger_prob=float(p_oot[k]),
            rule_config=rules, policy=policy,
        )
        actions.append(dec.action)
        if dec.shadow_rule_hits:
            shadow_hits += 1

    # 4) Shadow P&L financial summary
    pnl = compute_shadow_pnl(y_oot, np.array(actions), amounts=amt_oot, econ=UnitEconomics())

    report: dict[str, Any] = {
        "ok": True,
        "generated_at": now_utc.isoformat(),
        "data_regime": "SYNTHETIC_DEMO_ZERO_PII",
        "splits": {"train_rows": int(tr.sum()), "cal_rows": int(cal.sum()), "oot_rows": int(oot.sum()), "oot_fraud": int(y_oot.sum())},
        "oot_metrics": {
            "roc_auc": round(float(roc_auc_score(y_oot, p_oot)), 4),
            "pr_auc": round(float(average_precision_score(y_oot, p_oot)), 4),
        },
        "conformal_comparison": {
            "mondrian_minority_coverage": round(float(mond_cov["class1_coverage"]), 4),
            "marginal_minority_coverage": round(float(marg_cov["class1_coverage"]), 4),
            "mondrian_gray_zone_rate": round(float(mond_cov["gray_zone_rate"]), 4),
        },
        "dollar_crc_oot": crc_eval,
        "censored_delayed_aci_oot": {
            "status": aci_eval["status"],
            "overall_dollar_leakage_rate": aci_eval["overall_dollar_leakage_rate"],
            "overall_auto_approve_rate": aci_eval["overall_auto_approve_rate"],
            "censored_fraud_events_unobserved": aci_eval["censored_fraud_events_unobserved"],
            "final_alpha_t": aci_eval["final_alpha_t"],
        },
        "rule_engine_parity": {
            "checked_rows": len(oot_idx),
            "zen_vs_python_mismatches": parity_mismatches,
            "shadow_rule_hits_logged": shadow_hits,
        },
        "shadow_pnl": pnl,
    }
    (out_dir / "demo_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "demo_shadow_pnl.md").write_text(render_shadow_pnl_markdown(pnl), encoding="utf-8")
    return report
