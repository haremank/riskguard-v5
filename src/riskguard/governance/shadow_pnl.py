"""CRO-ready Shadow P&L financial replay calculator.

- Zero required heavy dependency for CSV inputs (uses stdlib `csv`; Parquet imports `polars` lazily).
- Fail-closed on unknown action strings, non-binary labels, non-finite/negative amounts, or missing explicit columns.
- Supports incumbent policy comparison (`baseline_actions`) with stratified Bootstrap 95% CI & p-value.
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
from dataclasses import dataclass
from typing import Any

import numpy as np

_VALID_ACTIONS = frozenset({"approve", "step_up_cap", "manual_review", "reject"})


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

    def __post_init__(self) -> None:
        for name in (
            "fraud_loss_per_case",
            "good_ltv_per_account",
            "manual_review_cost",
            "step_up_cost",
            "bureau_cost_saved_per_fast_reject",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"UnitEconomics.{name} must be finite and >= 0, got {val}")
        for name in (
            "step_up_good_dropout",
            "step_up_fraud_deterrence",
            "analyst_review_catch_rate",
            "analyst_good_release_rate",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"UnitEconomics.{name} must be in [0, 1], got {val}")


def _fmt_usd(val: float) -> str:
    return f"-${abs(val):,.2f}" if val < 0 else f"${val:,.2f}"


def _per_row_cost(
    y: np.ndarray,
    act: np.ndarray,
    fraud_loss_vec: np.ndarray,
    e: UnitEconomics,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    is_fraud = y == 1
    is_good = ~is_fraud
    is_app = act == "approve"
    is_step = act == "step_up_cap"
    is_rev = act == "manual_review"
    is_rej = act == "reject"

    leaked = np.where(
        is_fraud & is_app,
        fraud_loss_vec,
        np.where(
            is_fraud & is_step,
            (1.0 - e.step_up_fraud_deterrence) * fraud_loss_vec,
            np.where(is_fraud & is_rev, (1.0 - e.analyst_review_catch_rate) * fraud_loss_vec, 0.0),
        ),
    )
    fp_ltv = np.where(
        is_good & is_rej,
        e.good_ltv_per_account,
        np.where(
            is_good & is_rev,
            (1.0 - e.analyst_good_release_rate) * e.good_ltv_per_account,
            np.where(is_good & is_step, e.step_up_good_dropout * e.good_ltv_per_account, 0.0),
        ),
    )
    ops = np.where(is_rev, e.manual_review_cost, np.where(is_step, e.step_up_cost, 0.0))
    bureau_saved = np.where(is_rej, e.bureau_cost_saved_per_fast_reject, 0.0)
    return leaked, fp_ltv, ops, bureau_saved


def _validate_actions(arr: np.ndarray, name: str) -> np.ndarray:
    norm = np.asarray([str(a).strip() for a in arr], dtype=object)
    bad = sorted({str(a) for a in norm if a not in _VALID_ACTIONS})
    if bad:
        raise ValueError(f"UNKNOWN_ACTION_IN_{name.upper()}: {bad}; allowed={sorted(_VALID_ACTIONS)}")
    return norm


def _bootstrap_savings_ci(
    diff_per_row: np.ndarray,
    *,
    y_true: np.ndarray | None = None,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Memory-bounded O(n) stratified bootstrap CI with continuity-corrected one-sided p-value."""
    n = len(diff_per_row)
    if n == 0 or n_boot <= 0:
        return {"ci95_low": 0.0, "ci95_high": 0.0, "p_value_one_sided": 1.0, "n_boot": 0, "stratified": False}
    rng = np.random.default_rng(seed)
    totals = np.empty(n_boot, dtype=np.float64)
    stratified = False
    if y_true is not None:
        pos_d = diff_per_row[y_true == 1]
        neg_d = diff_per_row[y_true == 0]
        if pos_d.size > 0 and neg_d.size > 0:
            stratified = True
            n_pos, n_neg = pos_d.size, neg_d.size
            for b in range(n_boot):
                totals[b] = float(np.sum(pos_d[rng.integers(0, n_pos, size=n_pos)])) + float(
                    np.sum(neg_d[rng.integers(0, n_neg, size=n_neg)])
                )
    if not stratified:
        for b in range(n_boot):
            totals[b] = float(np.sum(diff_per_row[rng.integers(0, n, size=n)]))
    lo, hi = np.percentile(totals, [2.5, 97.5])
    p_one = (float(np.sum(totals <= 0.0)) + 1.0) / (float(n_boot) + 1.0)
    return {
        "ci95_low": round(float(lo), 2),
        "ci95_high": round(float(hi), 2),
        "p_value_one_sided": round(p_one, 6),
        "n_boot": int(n_boot),
        "stratified": stratified,
    }


def compute_shadow_pnl(
    y_true: np.ndarray,
    actions: np.ndarray,
    *,
    amounts: np.ndarray | None = None,
    baseline_actions: np.ndarray | None = None,
    econ: UnitEconomics | None = None,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare tiered RiskGuard actions against approve-all (and optional incumbent policy) fail-closed."""
    e = econ or UnitEconomics()
    y = np.asarray(y_true, dtype=np.int64)
    act = _validate_actions(actions, "actions")
    n = len(y)
    if n == 0:
        raise ValueError("Shadow P&L requires at least 1 row")
    if len(act) != n:
        raise ValueError("y_true and actions must have identical length")
    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("y_true must contain strictly binary 0/1 labels")

    if amounts is not None:
        raw_amt = np.asarray(amounts, dtype=np.float64)
        if len(raw_amt) != n or not np.all(np.isfinite(raw_amt)) or np.any(raw_amt < 0.0):
            raise ValueError("amounts must be finite, non-negative, and match y_true length")
        fraud_loss_vec = raw_amt
    else:
        fraud_loss_vec = np.full(n, e.fraud_loss_per_case, dtype=np.float64)

    base_loss_row = np.where(y == 1, fraud_loss_vec, 0.0)
    base_fraud_loss = float(np.sum(base_loss_row))

    lk, fp, op, bs = _per_row_cost(y, act, fraud_loss_vec, e)
    rg_row_cost = lk + fp + op - bs
    rg_total = float(np.sum(rg_row_cost))
    net_savings = base_fraud_loss - rg_total

    tiers = {
        k: {
            "count": int(np.sum(act == k)),
            "share": round(float(np.mean(act == k)), 6),
            "fraud_rate": round(float(np.mean(y[act == k])) if np.any(act == k) else 0.0, 6),
        }
        for k in ("approve", "step_up_cap", "manual_review", "reject")
    }

    out: dict[str, Any] = {
        "n_rows": n,
        "n_fraud": int(np.sum(y == 1)),
        "fraud_rate": round(float(np.mean(y == 1)), 6),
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
            "total_cost": round(base_fraud_loss, 2),
        },
        "riskguard_tiered": {
            "leaked_fraud_loss": round(float(np.sum(lk)), 2),
            "fraud_dollars_saved": round(base_fraud_loss - float(np.sum(lk)), 2),
            "false_positive_ltv_loss": round(float(np.sum(fp)), 2),
            "ops_cost": round(float(np.sum(op)), 2),
            "bureau_cost_saved": round(float(np.sum(bs)), 2),
            "total_cost": round(rg_total, 2),
            "net_savings_vs_approve_all": round(net_savings, 2),
            "net_savings_pct": round((net_savings / base_fraud_loss) * 100.0, 2) if base_fraud_loss > 0 else 0.0,
            "bootstrap": _bootstrap_savings_ci(base_loss_row - rg_row_cost, y_true=y, n_boot=n_boot, seed=seed),
        },
        "tiers": tiers,
    }
    if baseline_actions is not None:
        b_act = _validate_actions(baseline_actions, "baseline_actions")
        if len(b_act) != n:
            raise ValueError("baseline_actions must match y_true length")
        i_lk, i_fp, i_op, i_bs = _per_row_cost(y, b_act, fraud_loss_vec, e)
        inc_row_cost = i_lk + i_fp + i_op - i_bs
        inc_total = float(np.sum(inc_row_cost))
        inc_net = inc_total - rg_total
        out["incumbent_comparison"] = {
            "incumbent_total_cost": round(inc_total, 2),
            "incumbent_leaked_fraud_loss": round(float(np.sum(i_lk)), 2),
            "incremental_net_savings": round(inc_net, 2),
            "incremental_savings_pct": round((inc_net / inc_total) * 100.0, 2) if inc_total > 0 else 0.0,
            "bootstrap": _bootstrap_savings_ci(inc_row_cost - rg_row_cost, y_true=y, n_boot=n_boot, seed=seed),
        }
    return out


def render_shadow_pnl_markdown(report: dict[str, Any]) -> str:
    rg = report["riskguard_tiered"]
    base = report["baseline_approve_all"]
    a = report["unit_economics_assumptions"]
    ci = rg.get("bootstrap") or {}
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
    ]
    if ci.get("n_boot"):
        lines.append(
            f"- **95% Bootstrap CI (vs Approve-All)**: `[{_fmt_usd(ci['ci95_low'])}, {_fmt_usd(ci['ci95_high'])}]`, one-sided `p = {ci['p_value_one_sided']:.4f}` (`B = {ci['n_boot']}`, stratified={ci.get('stratified', False)})"
        )
    if "incumbent_comparison" in report:
        ic = report["incumbent_comparison"]
        ici = ic.get("bootstrap") or {}
        lines.extend([
            "",
            f"- **Incremental Net Savings vs Incumbent Policy**: **{_fmt_usd(ic['incremental_net_savings'])} ({ic['incremental_savings_pct']:.1f}%)** (incumbent total cost `{_fmt_usd(ic['incumbent_total_cost'])}`)",
        ])
        if ici.get("n_boot"):
            lines.append(
                f"  - 95% Bootstrap CI: `[{_fmt_usd(ici['ci95_low'])}, {_fmt_usd(ici['ci95_high'])}]`, one-sided `p = {ici['p_value_one_sided']:.4f}`"
            )
    lines.extend([
        "",
        "## Tier Breakdown",
        "",
        "| Action | Count | Share | Fraud Rate |",
        "| --- | ---: | ---: | ---: |",
    ])
    for k in ("approve", "step_up_cap", "manual_review", "reject"):
        t = report["tiers"][k]
        lines.append(f"| `{k}` | {t['count']:,} | {t['share']*100:.2f}% | {t['fraud_rate']*100:.2f}% |")
    lines.extend([
        "",
        "## Explicit Unit Economics Assumptions",
        "",
        f"- `fraud_loss_per_case=${a['fraud_loss_per_case']:.2f}`, `good_ltv=${a['good_ltv_per_account']:.2f}`, `manual_review_cost=${a['manual_review_cost']:.2f}`, `step_up_cost=${a['step_up_cost']:.2f}`",
        f"- `step_up_good_dropout={a['step_up_good_dropout']:.0%}`, `step_up_fraud_deterrence={a['step_up_fraud_deterrence']:.0%}`, `bureau_saved_per_reject=${a['bureau_cost_saved_per_fast_reject']:.2f}`",
        f"- `analyst_review_catch_rate={a['analyst_review_catch_rate']:.0%}`, `analyst_good_release_rate={a['analyst_good_release_rate']:.0%}`",
    ])
    return "\n".join(lines) + "\n"


def _load_table_columns(path: pathlib.Path) -> tuple[list[str], dict[str, list[Any]]]:
    suf = path.suffix.lower()
    if suf == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            cols = list(reader.fieldnames or [])
            data: dict[str, list[Any]] = {c: [] for c in cols}
            for row in reader:
                for c in cols:
                    data[c].append(row[c])
        return cols, data
    if suf == ".parquet":
        try:
            import polars as pl
        except ImportError as exc:
            raise ImportError(
                "Reading .parquet requires the [modeling] extra: pip install -e '.[modeling]'. "
                "Alternatively pass a .csv file (zero extra dependencies)."
            ) from exc
        df = pl.read_parquet(path)
        return list(df.columns), {c: df[c].to_list() for c in df.columns}
    raise ValueError(f"Unsupported file format: {suf}; expected .csv or .parquet")


def run_shadow_pnl_from_file(
    data_path: pathlib.Path,
    *,
    label_col: str = "fraud_bool",
    action_col: str = "action",
    baseline_action_col: str | None = None,
    amount_col: str | None = None,
    econ: UnitEconomics | None = None,
    n_boot: int = 500,
    out_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    cols, table = _load_table_columns(data_path)
    for req_name, req_col in (("label_col", label_col), ("action_col", action_col)):
        if req_col not in table:
            raise ValueError(f"MISSING_COLUMN({req_name}): {req_col!r} not in {cols}")
    if baseline_action_col and baseline_action_col not in table:
        raise ValueError(f"MISSING_COLUMN(baseline_action_col): {baseline_action_col!r} not in {cols}")
    if amount_col and amount_col not in table:
        raise ValueError(f"MISSING_COLUMN(amount_col): {amount_col!r} not in {cols}")

    parsed_y: list[int] = []
    for i, raw_v in enumerate(table[label_col]):
        s = str(raw_v).strip()
        if s in ("0", "1"):
            parsed_y.append(int(s))
        else:
            raise ValueError(f"INVALID_BINARY_LABEL at row {i}: {raw_v!r}; expected '0' or '1'")
    y = np.asarray(parsed_y, dtype=np.int64)
    actions = np.asarray(table[action_col], dtype=object)
    base_actions = np.asarray(table[baseline_action_col], dtype=object) if baseline_action_col else None
    amounts = np.asarray([float(v) for v in table[amount_col]], dtype=np.float64) if amount_col else None
    rep = compute_shadow_pnl(
        y, actions, amounts=amounts, baseline_actions=base_actions, econ=econ, n_boot=n_boot
    )
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "shadow_pnl.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        (out_dir / "shadow_pnl.md").write_text(render_shadow_pnl_markdown(rep), encoding="utf-8")
    return rep
