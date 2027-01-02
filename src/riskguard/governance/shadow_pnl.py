"""CRO-ready Shadow P&L financial replay calculator (zero fake bank rates; all assumptions explicit)."""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl


@dataclass(frozen=True)
class UnitEconomics:
    """Buyer-supplied unit economics assumptions (explicitly printed in every report)."""

    fraud_loss_per_case: float = 1200.0
    good_ltv_per_account: float = 180.0
    manual_review_cost: float = 8.5
    step_up_cost: float = 1.2
    step_up_good_dropout: float = 0.08
    step_up_fraud_deterrence: float = 0.35
    bureau_cost_saved_per_fast_reject: float = 2.5
    analyst_review_catch_rate: float = 0.85
    analyst_good_release_rate: float = 0.94


def compute_shadow_pnl(
    y_true: np.ndarray,
    actions: np.ndarray,
    *,
    amounts: np.ndarray | None = None,
    econ: UnitEconomics | None = None,
) -> dict[str, Any]:
    """Compare tiered RiskGuard actions against approve-all baseline using buyer unit economics."""
    e = econ or UnitEconomics()
    y = np.asarray(y_true, dtype=np.int64)
    act = np.asarray([str(a) for a in actions], dtype=object)
    n = len(y)
    if n == 0:
        raise ValueError("Shadow P&L requires at least 1 row")

    fraud_loss_vec = (
        np.maximum(np.nan_to_num(np.asarray(amounts, dtype=np.float64), nan=0.0), 0.0)
        if amounts is not None
        else np.full(n, e.fraud_loss_per_case, dtype=np.float64)
    )

    is_fraud = y == 1
    is_good = ~is_fraud
    is_app = act == "approve"
    is_step = act == "step_up_cap"
    is_rev = act == "manual_review"
    is_rej = act == "reject"

    # Baseline: approve all (zero review/step-up/bureau cost savings, 100% fraud leaks).
    base_fraud_loss = float(np.sum(fraud_loss_vec[is_fraud]))
    base_total_cost = base_fraud_loss

    # Tiered policy realized expectations.
    leaked_fraud_loss = float(
        np.sum(fraud_loss_vec[is_fraud & is_app])
        + (1.0 - e.step_up_fraud_deterrence) * np.sum(fraud_loss_vec[is_fraud & is_step])
        + (1.0 - e.analyst_review_catch_rate) * np.sum(fraud_loss_vec[is_fraud & is_rev])
    )
    false_pos_ltv_loss = float(
        np.sum(is_good & is_rej) * e.good_ltv_per_account
        + np.sum(is_good & is_rev) * (1.0 - e.analyst_good_release_rate) * e.good_ltv_per_account
        + np.sum(is_good & is_step) * e.step_up_good_dropout * e.good_ltv_per_account
    )
    ops_cost = float(np.sum(is_rev) * e.manual_review_cost + np.sum(is_step) * e.step_up_cost)
    bureau_saved = float(np.sum(is_rej) * e.bureau_cost_saved_per_fast_reject)

    tiered_total_cost = leaked_fraud_loss + false_pos_ltv_loss + ops_cost - bureau_saved
    net_savings = base_total_cost - tiered_total_cost
    fraud_saved = base_fraud_loss - leaked_fraud_loss

    tiers = {
        k: {
            "count": int(np.sum(act == k)),
            "share": round(float(np.mean(act == k)), 6),
            "fraud_rate": round(float(np.mean(y[act == k])) if np.any(act == k) else 0.0, 6),
        }
        for k in ("approve", "step_up_cap", "manual_review", "reject")
    }

    return {
        "n_rows": n,
        "n_fraud": int(np.sum(is_fraud)),
        "fraud_rate": round(float(np.mean(is_fraud)), 6),
        "uses_transaction_amounts": amounts is not None,
        "unit_economics_assumptions": {
            "fraud_loss_per_case": e.fraud_loss_per_case,
            "good_ltv_per_account": e.good_ltv_per_account,
            "manual_review_cost": e.manual_review_cost,
            "step_up_cost": e.step_up_cost,
            "step_up_good_dropout": e.step_up_good_dropout,
            "step_up_fraud_deterrence": e.step_up_fraud_deterrence,
            "bureau_cost_saved_per_fast_reject": e.bureau_cost_saved_per_fast_reject,
            "analyst_review_catch_rate": e.analyst_review_catch_rate,
            "analyst_good_release_rate": e.analyst_good_release_rate,
        },
        "baseline_approve_all": {
            "fraud_loss": round(base_fraud_loss, 2),
            "total_cost": round(base_total_cost, 2),
        },
        "riskguard_tiered": {
            "leaked_fraud_loss": round(leaked_fraud_loss, 2),
            "fraud_dollars_saved": round(fraud_saved, 2),
            "false_positive_ltv_loss": round(false_pos_ltv_loss, 2),
            "ops_cost": round(ops_cost, 2),
            "bureau_cost_saved": round(bureau_saved, 2),
            "total_cost": round(tiered_total_cost, 2),
            "net_savings_vs_approve_all": round(net_savings, 2),
            "net_savings_pct": round((net_savings / base_total_cost) * 100.0, 2) if base_total_cost > 0 else 0.0,
        },
        "tiers": tiers,
    }


def render_shadow_pnl_markdown(report: dict[str, Any]) -> str:
    rg = report["riskguard_tiered"]
    base = report["baseline_approve_all"]
    a = report["unit_economics_assumptions"]
    lines = [
        "# RiskGuard Shadow P&L Replay Summary",
        "",
        f"> **Disclaimer**: Illustrative P&L using explicit caller-supplied assumptions (`uses_transaction_amounts={report['uses_transaction_amounts']}`). Replace with your institution's realized unit economics before budget sign-off.",
        "",
        f"- **Volume**: `{report['n_rows']:,}` decisions (`{report['n_fraud']:,}` frauds, `{report['fraud_rate']*100:.2f}%` rate)",
        "",
        "| Line Item | Approve-All Baseline | RiskGuard Tiered |",
        "| --- | ---: | ---: |",
        f"| Fraud Loss | ${base['fraud_loss']:,.2f} | ${rg['leaked_fraud_loss']:,.2f} |",
        f"| Fraud Dollars Saved | — | ${rg['fraud_dollars_saved']:,.2f} |",
        f"| False-Positive LTV Loss | $0.00 | ${rg['false_positive_ltv_loss']:,.2f} |",
        f"| Review + Step-Up Ops Cost | $0.00 | ${rg['ops_cost']:,.2f} |",
        f"| Bureau Pull Cost Saved | $0.00 | ${rg['bureau_cost_saved']:,.2f} |",
        f"| **Net Total Cost** | **${base['total_cost']:,.2f}** | **${rg['total_cost']:,.2f}** |",
        f"| **Net Savings vs Approve-All** | — | **${rg['net_savings_vs_approve_all']:,.2f} ({rg['net_savings_pct']:.1f}%)** |",
        "",
        "## Tier Breakdown",
        "",
        "| Action | Count | Share | Fraud Rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for k in ("approve", "step_up_cap", "manual_review", "reject"):
        t = report["tiers"][k]
        lines.append(f"| `{k}` | {t['count']:,} | {t['share']*100:.2f}% | {t['fraud_rate']*100:.2f}% |")
    lines.extend([
        "",
        "## Explicit Unit Economics Assumptions",
        "",
        f"- `fraud_loss_per_case=${a['fraud_loss_per_case']:.2f}`, `good_ltv=${a['good_ltv_per_account']:.2f}`, `manual_review_cost=${a['manual_review_cost']:.2f}`, `step_up_cost=${a['step_up_cost']:.2f}`",
        f"- `step_up_good_dropout={a['step_up_good_dropout']:.0%}`, `step_up_fraud_deterrence={a['step_up_fraud_deterrence']:.0%}`, `bureau_saved_per_reject=${a['bureau_cost_saved_per_fast_reject']:.2f}`",
    ])
    return "\n".join(lines) + "\n"


def run_shadow_pnl_from_file(
    data_path: pathlib.Path,
    *,
    label_col: str = "fraud_bool",
    action_col: str = "action",
    amount_col: str | None = None,
    econ: UnitEconomics | None = None,
    out_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    df = pl.read_parquet(data_path) if data_path.suffix.lower() == ".parquet" else pl.read_csv(data_path)
    y = df[label_col].to_numpy()
    actions = df[action_col].to_numpy()
    amounts = df[amount_col].to_numpy() if (amount_col and amount_col in df.columns) else None
    rep = compute_shadow_pnl(y, actions, amounts=amounts, econ=econ)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "shadow_pnl.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        (out_dir / "shadow_pnl.md").write_text(render_shadow_pnl_markdown(rep), encoding="utf-8")
    return rep
