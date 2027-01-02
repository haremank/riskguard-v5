"""Dollar-Budget Adaptive Conformal Risk Control (CRC) & Censored Delayed-Feedback ACI.

Extends count-based Mondrian CP to control *expected fraud dollar exposure* leaking through
auto-approval (Angelopoulos et al. CRC finite-sample bound), plus right-censored, random-lag
adaptive updates matching real card/lending chargeback arrival dynamics.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DollarCRCResult:
    tau_auto_approve: float
    budget_alpha: float
    cal_dollar_loss_bound: float
    cal_auto_approve_rate: float
    n_cal_fraud: int
    total_cal_fraud_dollars: float
    underpowered: bool


def fit_dollar_crc_threshold(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    amt_cal: np.ndarray,
    *,
    budget_alpha: float = 0.10,
    min_positives: int = 50,
    n_grid: int = 400,
) -> DollarCRCResult:
    """Find largest auto-approve threshold tau whose finite-sample CRC fraud-dollar leakage <= budget_alpha."""
    y = np.asarray(y_cal, dtype=np.int64)
    p = np.asarray(p_cal, dtype=np.float64)
    amt = np.maximum(np.nan_to_num(np.asarray(amt_cal, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)

    pos_mask = y == 1
    n_pos = int(pos_mask.sum())
    fraud_amt = amt[pos_mask]
    fraud_p = p[pos_mask]
    total_fraud_amt = float(np.sum(fraud_amt))
    underpowered = n_pos < min_positives or total_fraud_amt <= 0.0

    if underpowered:
        return DollarCRCResult(
            tau_auto_approve=0.0,
            budget_alpha=budget_alpha,
            cal_dollar_loss_bound=1.0,
            cal_auto_approve_rate=0.0,
            n_cal_fraud=n_pos,
            total_cal_fraud_dollars=round(total_fraud_amt, 2),
            underpowered=True,
        )

    # Bounded CRC loss per positive event: L_i(tau) = min(amt_i, b_max) * 1[p_i < tau].
    # Clipping at b_max preserves the finite-sample CRC bound under heavy-tailed dollar losses.
    b_max = float(np.percentile(fraud_amt, 99.0)) if n_pos >= 20 else float(np.max(fraud_amt))
    b_max = max(b_max, 1e-6)
    fraud_amt_capped = np.minimum(fraud_amt, b_max)
    total_fraud_capped = float(np.sum(fraud_amt_capped))
    grid = np.unique(np.concatenate(([0.0], np.quantile(p, np.linspace(0.0, 1.0, n_grid)), [1.0])))

    best_tau = 0.0
    best_bound = b_max / (total_fraud_capped + b_max)
    for tau in grid:
        leaked_amt = float(np.sum(fraud_amt_capped[fraud_p < tau]))
        crc_bound = (leaked_amt + b_max) / (total_fraud_capped + b_max)
        if crc_bound <= budget_alpha:
            best_tau = float(tau)
            best_bound = crc_bound
        else:
            break

    auto_rate = float(np.mean(p < best_tau))
    return DollarCRCResult(
        tau_auto_approve=round(best_tau, 8),
        budget_alpha=budget_alpha,
        cal_dollar_loss_bound=round(best_bound, 6),
        cal_auto_approve_rate=round(auto_rate, 6),
        n_cal_fraud=n_pos,
        total_cal_fraud_dollars=round(total_fraud_amt, 2),
        underpowered=False,
    )


def evaluate_dollar_crc(
    y_test: np.ndarray,
    p_test: np.ndarray,
    amt_test: np.ndarray,
    res: DollarCRCResult,
) -> dict[str, Any]:
    """Evaluate frozen Dollar-CRC threshold on held-out/OOT split."""
    y = np.asarray(y_test, dtype=np.int64)
    p = np.asarray(p_test, dtype=np.float64)
    amt = np.maximum(np.nan_to_num(np.asarray(amt_test, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    approved = p < res.tau_auto_approve

    pos = y == 1
    tot_fraud_amt = float(np.sum(amt[pos]))
    leaked_amt = float(np.sum(amt[pos & approved]))
    tot_pos = max(int(pos.sum()), 1)
    leaked_cnt = int(np.sum(pos & approved))
    dollar_leak_rate = (leaked_amt / tot_fraud_amt) if tot_fraud_amt > 0 else 0.0
    count_leak_rate = leaked_cnt / tot_pos

    auto_approve_rate = float(np.mean(approved))
    degenerate_all_reject = bool(res.budget_alpha > 0.0 and auto_approve_rate < 0.05)
    if res.underpowered:
        status = "UNDERPOWERED"
    elif degenerate_all_reject:
        status = "DEGENERATE_ALL_REJECT"
    elif dollar_leak_rate <= res.budget_alpha:
        status = "OK"
    else:
        status = "BUDGET_EXCEEDED"

    return {
        "tau_auto_approve": res.tau_auto_approve,
        "budget_alpha": res.budget_alpha,
        "auto_approve_rate": round(auto_approve_rate, 6),
        "good_auto_approve_rate": round(float(np.mean(approved[~pos])) if np.any(~pos) else 0.0, 6),
        "dollar_leakage_rate": round(dollar_leak_rate, 6),
        "dollar_blocked_pct": round((1.0 - dollar_leak_rate) * 100.0, 3),
        "count_leakage_rate": round(count_leak_rate, 6),
        "leaked_fraud_dollars": round(leaked_amt, 2),
        "total_fraud_dollars": round(tot_fraud_amt, 2),
        "degenerate_all_reject": degenerate_all_reject,
        "budget_satisfied": bool((not degenerate_all_reject) and (not res.underpowered) and dollar_leak_rate <= res.budget_alpha),
        "status": status,
        "underpowered": res.underpowered,
    }


def simulate_censored_delayed_aci(
    y_stream: np.ndarray,
    p_stream: np.ndarray,
    amt_stream: np.ndarray,
    *,
    init_y_cal: np.ndarray,
    init_p_cal: np.ndarray,
    init_amt_cal: np.ndarray,
    budget_alpha: float = 0.10,
    n_batches: int = 8,
    gamma: float = 0.05,
    mean_lag_batches: float = 1.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate right-censored, random-chargeback-lag Adaptive Dollar-CRC.

    Crucial realism vs naive ACI:
    - Rejected / held transactions (`p >= tau_t`) produce NO fraud label (right-censoring!).
    - Approved transactions reveal chargeback labels only after a stochastic Poisson lag.
    - Threshold & rolling mature calibration pool update strictly from matured observed rows.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y_stream, dtype=np.int64)
    p = np.asarray(p_stream, dtype=np.float64)
    amt = np.maximum(np.nan_to_num(np.asarray(amt_stream, dtype=np.float64), nan=0.0), 0.0)
    n = len(y)
    edges = np.linspace(0, n, n_batches + 1, dtype=int)

    alpha_t = budget_alpha
    cal_y = list(np.asarray(init_y_cal, dtype=np.int64).tolist())
    cal_p = list(np.asarray(init_p_cal, dtype=np.float64).tolist())
    cal_amt = list(np.asarray(init_amt_cal, dtype=np.float64).tolist())
    _init_y_arr = np.asarray(cal_y, dtype=np.int64)
    _init_a_arr = np.maximum(np.nan_to_num(np.asarray(cal_amt, dtype=np.float64), nan=0.0), 0.0)
    init_fraud_dollar_share = max(float(np.sum(_init_a_arr[_init_y_arr == 1])) / max(float(np.sum(_init_a_arr)), 1e-6), 1e-6)
    max_cal = max(5000, len(cal_y))

    # Queue of (arrive_batch, y_obs, p_obs, amt_obs) ONLY for approved (uncensored) events!
    pending: list[tuple[int, int, float, float]] = []
    history: list[dict[str, Any]] = []
    tot_leaked = 0.0
    tot_fraud = 0.0
    censored_pos = 0

    for b in range(n_batches):
        # 1) Mature arrived chargeback labels into rolling calibration buffer + ACI step
        matured = [row for row in pending if row[0] <= b]
        pending = [row for row in pending if row[0] > b]
        if matured:
            my = np.array([r[1] for r in matured], dtype=np.int64)
            mp = np.array([r[2] for r in matured], dtype=np.float64)
            ma = np.array([r[3] for r in matured], dtype=np.float64)
            cal_y.extend(my.tolist())
            cal_p.extend(mp.tolist())
            cal_amt.extend(ma.tolist())
            if len(cal_y) > max_cal:
                cal_y = cal_y[-max_cal:]
                cal_p = cal_p[-max_cal:]
                cal_amt = cal_amt[-max_cal:]
            # Compare observed batch fraud-dollar leakage ratio against the *baseline expected fraud dollar pool*
            # (calibrated from initial matured pool fraud-rate * GMV), NOT total approved GMV!
            # Prevents the unit-mismatch bug where sum(fraud)/sum(all_GMV) ~= 0.005 << alpha relaxes tau_t!
            # Symmetric ACI update: zero-fraud matured batch observes 0 leakage and gently relaxes alpha_t.
            m_pos = int((my == 1).sum())
            if m_pos > 0:
                leaked_fraud_obs = float(np.sum(ma[my == 1]))
                est_total_fraud_amt = max(leaked_fraud_obs, float(np.sum(ma)) * init_fraud_dollar_share)
                obs_leak_share = leaked_fraud_obs / max(est_total_fraud_amt, 1e-6)
                err_w = min(1.0, m_pos / 5.0)
            else:
                obs_leak_share = 0.0
                err_w = 0.2
            alpha_t = float(np.clip(alpha_t + gamma * err_w * (budget_alpha - obs_leak_share), 0.01, 0.40))

        # 2) Fit current Dollar-CRC threshold from matured buffer only (min_positives=20 for rolling adaptation)
        crc = fit_dollar_crc_threshold(
            np.array(cal_y), np.array(cal_p), np.array(cal_amt), budget_alpha=alpha_t, min_positives=20
        )
        s, e = int(edges[b]), int(edges[b + 1])
        yb, pb, ab = y[s:e], p[s:e], amt[s:e]
        approved = pb < crc.tau_auto_approve

        # 3) Record true leakage & enqueue ONLY uncensored (approved) rows with random lag
        b_fraud_amt = float(np.sum(ab[yb == 1]))
        b_leak_amt = float(np.sum(ab[(yb == 1) & approved]))
        tot_fraud += b_fraud_amt
        tot_leaked += b_leak_amt
        censored_pos += int(np.sum((yb == 1) & (~approved)))

        for i in np.where(approved)[0]:
            lag = max(1, math.ceil(rng.poisson(mean_lag_batches) + 1))
            pending.append((b + lag, int(yb[i]), float(pb[i]), float(ab[i])))

        history.append({
            "batch": b,
            "alpha_t": round(alpha_t, 5),
            "tau_t": crc.tau_auto_approve,
            "auto_approve_rate": round(float(np.mean(approved)), 4),
            "dollar_leak_rate": round(b_leak_amt / b_fraud_amt, 4) if b_fraud_amt > 0 else 0.0,
            "n_matured_ingested": len(matured),
            "n_pending_censored_queue": len(pending),
        })

    overall_leak = tot_leaked / max(tot_fraud, 1e-6)
    overall_auto = float(np.mean([h["auto_approve_rate"] for h in history])) if history else 0.0
    degenerate_all_reject = bool(budget_alpha > 0.0 and overall_auto < 0.05)
    if degenerate_all_reject:
        status = "DEGENERATE_ALL_REJECT"
    elif overall_leak <= budget_alpha:
        status = "OK"
    else:
        status = "BUDGET_EXCEEDED"
    return {
        "budget_alpha": budget_alpha,
        "mean_lag_batches": mean_lag_batches,
        "overall_dollar_leakage_rate": round(overall_leak, 6),
        "overall_budget_satisfied": bool((not degenerate_all_reject) and overall_leak <= budget_alpha),
        "degenerate_all_reject": degenerate_all_reject,
        "status": status,
        "overall_auto_approve_rate": round(overall_auto, 6),
        "censored_fraud_events_unobserved": censored_pos,
        "final_alpha_t": round(alpha_t, 5),
        "batches": history,
    }
