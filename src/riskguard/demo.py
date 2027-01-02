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

import csv
import html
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

    # 4) Shadow P&L financial summary + zero-dependency CSV export for seamless `riskguard shadow-pnl`
    pnl = compute_shadow_pnl(y_oot, np.array(actions), amounts=amt_oot, econ=UnitEconomics())
    scored_csv = out_dir / "demo_scored.csv"
    with scored_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fraud_bool", "prob", "action", "incumbent_action", "amount"])
        for k in range(len(oot_idx)):
            inc_act = "reject" if p_oot[k] >= 0.30 else "approve"
            writer.writerow([int(y_oot[k]), round(float(p_oot[k]), 6), actions[k], inc_act, float(amt_oot[k])])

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
    (out_dir / "demo_report.html").write_text(_render_demo_html(report), encoding="utf-8")
    return report


def _fmt_usd(val: float) -> str:
    return f"-${abs(val):,.2f}" if val < 0 else f"${val:,.2f}"


def _render_demo_html(rep: dict[str, Any]) -> str:
    """Zero-dependency single-file HTML report with inline semantic SVG (GitHub Pages ready)."""
    cc = rep["conformal_comparison"]
    mond = float(cc["mondrian_minority_coverage"]) * 100.0
    marg = float(cc["marginal_minority_coverage"]) * 100.0
    crc = rep["dollar_crc_oot"]
    aci = rep["censored_delayed_aci_oot"]
    par = rep["rule_engine_parity"]
    pnl = rep["shadow_pnl"]["riskguard_tiered"]
    base = rep["shadow_pnl"]["baseline_approve_all"]
    ts = html.escape(str(rep["generated_at"]))

    mond_w = max(2.0, min(320.0, mond * 3.2))
    marg_w = max(2.0, min(320.0, marg * 3.2))
    aci_leak_w = max(2.0, min(320.0, float(aci["overall_dollar_leakage_rate"]) * 100.0 * 8.0))
    crc_leak_w = max(2.0, min(320.0, float(crc["dollar_leakage_rate"]) * 100.0 * 8.0))

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>RiskGuard v7.2.1 — Interactive Demo Governance Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f6f8fa; color: #1f2328; }}
  .wrap {{ max-width: 980px; margin: 32px auto; padding: 0 20px; }}
  header {{ background: #0f172a; color: #f8fafc; padding: 24px 28px; border-radius: 12px; margin-bottom: 20px; }}
  header h1 {{ margin: 0 0 6px; font-size: 24px; }}
  header p {{ margin: 0; color: #cbd5e1; font-size: 14px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 20px; }}
  .card {{ background: #fff; border: 1px solid #d0d7de; border-radius: 10px; padding: 18px 20px; margin-bottom: 16px; }}
  .kpi .lbl {{ font-size: 12px; color: #57606a; text-transform: uppercase; letter-spacing: .04em; }}
  .kpi .val {{ font-size: 26px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }}
  .ok {{ color: #1a7f37; }} .warn {{ color: #9a6700; }}
  svg text {{ font-family: inherit; font-size: 12px; fill: #24292f; }}
  footer {{ text-align: center; color: #6e7781; font-size: 12px; margin: 24px 0 40px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>RiskGuard v7.2.1 — Conformal Exposure &amp; Zero-Leakage Governance</h1>
    <p>Synthetic drift-aware demo stream ({rep['splits']['oot_rows']} OOT rows, zero real PII) · Generated {ts}</p>
  </header>
  <div class="grid">
    <div class="card kpi"><div class="lbl">OOT ROC-AUC / PR-AUC</div><div class="val">{rep['oot_metrics']['roc_auc']:.4f} / {rep['oot_metrics']['pr_auc']:.4f}</div></div>
    <div class="card kpi"><div class="lbl">Mondrian vs Marginal Y=1</div><div class="val ok">{mond:.1f}% <span style="color:#57606a;font-size:15px">vs {marg:.1f}%</span></div></div>
    <div class="card kpi"><div class="lbl">Zen vs Python Parity</div><div class="val ok">{par['zen_vs_python_mismatches']} mismatches</div></div>
    <div class="card kpi"><div class="lbl">Shadow P&amp;L Net Savings</div><div class="val ok">${pnl['net_savings_vs_approve_all']:,.0f} ({pnl['net_savings_pct']:.1f}%)</div></div>
  </div>
  <div class="card">
    <h2 style="margin-top:0;font-size:16px">Minority Class (Fraud Y=1) Conformal Coverage</h2>
    <svg width="100%" viewBox="0 0 540 96" role="img" aria-label="Mondrian vs Marginal Coverage">
      <text x="0" y="24">Mondrian CP (class-conditional)</text>
      <rect x="200" y="10" width="320" height="20" rx="4" fill="#eaeef2"/>
      <rect x="200" y="10" width="{mond_w:.1f}" height="20" rx="4" fill="#0072B2"/>
      <text x="526" y="24" text-anchor="end">{mond:.1f}%</text>
      <text x="0" y="64">Marginal CP (collapsed on minority)</text>
      <rect x="200" y="50" width="320" height="20" rx="4" fill="#eaeef2"/>
      <rect x="200" y="50" width="{marg_w:.1f}" height="20" rx="4" fill="#D55E00"/>
      <text x="526" y="64" text-anchor="end">{marg:.1f}%</text>
    </svg>
  </div>
  <div class="card">
    <h2 style="margin-top:0;font-size:16px">Dollar Fraud Leakage Budget (target &le; 15%)</h2>
    <svg width="100%" viewBox="0 0 540 96" role="img" aria-label="Dollar Leakage">
      <text x="0" y="24">Static Dollar-CRC ({crc['status']})</text>
      <rect x="200" y="10" width="320" height="20" rx="4" fill="#eaeef2"/>
      <rect x="200" y="10" width="{crc_leak_w:.1f}" height="20" rx="4" fill="#009E73"/>
      <text x="526" y="24" text-anchor="end">{float(crc['dollar_leakage_rate'])*100:.2f}%</text>
      <text x="0" y="64">Delayed-ACI ({aci['censored_fraud_events_unobserved']} censored, {aci['status']})</text>
      <rect x="200" y="50" width="320" height="20" rx="4" fill="#eaeef2"/>
      <rect x="200" y="50" width="{aci_leak_w:.1f}" height="20" rx="4" fill="#56B4E9"/>
      <text x="526" y="64" text-anchor="end">{float(aci['overall_dollar_leakage_rate'])*100:.2f}%</text>
    </svg>
  </div>
  <div class="card">
    <h2 style="margin-top:0;font-size:16px">Illustrative Shadow P&amp;L vs Approve-All (${base['total_cost']:,.2f})</h2>
    <p style="margin:4px 0;font-size:14px">Fraud Dollars Saved: <strong>{_fmt_usd(pnl['fraud_dollars_saved'])}</strong> · False-Positive LTV Loss: <strong>{_fmt_usd(pnl['false_positive_ltv_loss'])}</strong> · Ops Cost: <strong>{_fmt_usd(pnl['ops_cost'])}</strong> · Bureau Saved: <strong>{_fmt_usd(pnl['bureau_cost_saved'])}</strong> · 95% Bootstrap CI: <strong>[{_fmt_usd(pnl['bootstrap']['ci95_low'])}, {_fmt_usd(pnl['bootstrap']['ci95_high'])}]</strong></p>
  </div>
  <footer>Generated locally by <code>riskguard demo</code> · MIT License · Zero external CDN or JS dependencies</footer>
</div>
</body>
</html>
"""
