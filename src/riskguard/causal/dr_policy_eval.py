"""Causal friction modeling & Doubly Robust Offline Policy Evaluation (DR-OPE).

DATA REGIME: `semi_synthetic_logged_propensity`
BAF is strictly observational with no randomized intervention logs for `step_up_cap` / `manual_review`.
We attach real BAF (X, y_true) to an explicitly synthetic logged propensity policy e_0(a|x),
realistic analyst review TPR/FPR/capacity (replacing the naive 100% accuracy assumption),
and synthetic friction drop-off / deterrence response functions to benchmark DR-OPE vs IPS.
"""
from __future__ import annotations

import json
import math
import pathlib
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from riskguard.config import REPO_ROOT, load_yaml
from riskguard.data.shared_features import extract_features_and_label
from riskguard.modeling.challenger import MonotoneLightGBMChallenger


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def simulate_semi_synthetic_logged_bandit(
    p_risk: np.ndarray,
    y_true: np.ndarray,
    *,
    fn_fp_ratio: float = 20.0,
    good_dropoff_step_up: float = 0.20,
    fraud_deterrence_step_up: float = 0.35,
    analyst_tpr: float = 0.82,
    analyst_fpr: float = 0.06,
    seed: int = 20270101,
) -> dict[str, Any]:
    """Generate semi-synthetic logged binary decision data (A in {0=approve, 1=step_up_or_review}).

    Reward R(x, a, y) is negative business loss normalized per applicant:
      - If a=0 (approve): good -> +1.0, fraud -> -fn_fp_ratio
      - If a=1 (step_up_cap with analyst escalation on top tail):
        good -> +(1 - dropoff) * 1.0 (or analyst false-reject cost), fraud -> - (1 - det) * fn_fp_ratio
    Also computes the TRUE oracle expected reward for both actions to verify DR estimator bias.
    """
    rng = np.random.default_rng(seed)
    p = np.clip(np.asarray(p_risk, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_true, dtype=np.int64)
    n = y.size

    # Behavior (logged) policy propensity e0(A=1|x) bounded strictly inside [0.05, 0.95] (positivity!)
    logit_e = 1.6 * (np.log(p / (1.0 - p)) + 3.0)
    e0_a1 = np.clip(_sigmoid(logit_e), 0.05, 0.95)
    a_logged = rng.binomial(1, e0_a1).astype(np.int64)

    # Effective mitigation combines step-up KYC deterrence and realistic imperfect analyst review
    eff_fraud_caught = 1.0 - (1.0 - fraud_deterrence_step_up) * (1.0 - 0.5 * analyst_tpr)
    eff_good_lost = 1.0 - (1.0 - good_dropoff_step_up) * (1.0 - 0.5 * analyst_fpr)

    # Realized noisy rewards for each potential outcome
    r0_expected = np.where(y == 1, -fn_fp_ratio, 1.0)
    r1_expected = np.where(
        y == 1,
        -(1.0 - eff_fraud_caught) * fn_fp_ratio,
        1.0 - eff_good_lost,
    )
    noise = rng.normal(0.0, 0.05, size=n)
    r_obs = np.where(a_logged == 1, r1_expected, r0_expected) + noise

    return {
        "p_risk": p,
        "y_true": y,
        "e0_a1": e0_a1,
        "a_logged": a_logged,
        "r_obs": r_obs,
        "r0_true": r0_expected,
        "r1_true": r1_expected,
        "params": {
            "fn_fp_ratio": fn_fp_ratio,
            "good_dropoff_step_up": good_dropoff_step_up,
            "fraud_deterrence_step_up": fraud_deterrence_step_up,
            "analyst_tpr": analyst_tpr,
            "analyst_fpr": analyst_fpr,
            "effective_fraud_caught": round(eff_fraud_caught, 4),
            "effective_good_lost": round(eff_good_lost, 4),
        },
    }


def evaluate_policy_ips_dr(
    p_risk: np.ndarray,
    a_logged: np.ndarray,
    r_obs: np.ndarray,
    e_hat_a1: np.ndarray,
    target_action: np.ndarray,
    *,
    mu0_hat: np.ndarray,
    mu1_hat: np.ndarray,
    true_r0: np.ndarray | None = None,
    true_r1: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare Direct Method (DM), Inverse Propensity Scoring (IPS), SNIPS, and Doubly Robust (DR-OPE)."""
    a = np.asarray(a_logged, dtype=np.int64)
    pi_t = np.asarray(target_action, dtype=np.int64)
    r = np.asarray(r_obs, dtype=np.float64)
    e1 = np.clip(np.asarray(e_hat_a1, dtype=np.float64), 0.02, 0.98)
    e_a = np.where(a == 1, e1, 1.0 - e1)
    match = (a == pi_t).astype(np.float64)
    w = match / e_a

    mu_pi = np.where(pi_t == 1, mu1_hat, mu0_hat)
    mu_a = np.where(a == 1, mu1_hat, mu0_hat)

    dm_est = float(np.mean(mu_pi))
    ips_est = float(np.mean(w * r))
    snips_est = float(np.sum(w * r) / max(float(np.sum(w)), 1e-9))
    dr_est = float(np.mean(mu_pi + w * (r - mu_a)))

    # Asymptotic standard errors (influence-function variance / n)
    dr_if = mu_pi + w * (r - mu_a) - dr_est
    dr_se = float(np.std(dr_if) / math.sqrt(max(len(r), 1)))
    ips_se = float(np.std(w * r - ips_est) / math.sqrt(max(len(r), 1)))

    out: dict[str, Any] = {
        "dm": round(dm_est, 5),
        "ips": round(ips_est, 5),
        "ips_se": round(ips_se, 5),
        "snips": round(snips_est, 5),
        "dr": round(dr_est, 5),
        "dr_se": round(dr_se, 5),
    }
    if true_r0 is not None and true_r1 is not None:
        oracle_val = float(np.mean(np.where(pi_t == 1, true_r1, true_r0)))
        out["oracle_value"] = round(oracle_val, 5)
        out["dm_bias"] = round(dm_est - oracle_val, 5)
        out["ips_bias"] = round(ips_est - oracle_val, 5)
        out["dr_bias"] = round(dr_est - oracle_val, 5)
        denom = max(abs(oracle_val), 1e-6)
        out["dr_rel_bias_pct"] = round(abs(dr_est - oracle_val) / denom * 100.0, 3)
        out["ips_rel_bias_pct"] = round(abs(ips_est - oracle_val) / denom * 100.0, 3)
    return out


def run_cross_fitted_dr_ope(
    p_risk: np.ndarray,
    y_true: np.ndarray,
    *,
    n_folds: int = 5,
    censor_rejected: bool = True,
    fn_fp_ratio: float = 20.0,
    seed: int = 20270107,
) -> dict[str, Any]:
    """K-fold cross-fitted DR-OPE eliminating in-sample propensity overfitting + optional censoring stress test."""
    rng = np.random.default_rng(seed)
    sim = simulate_semi_synthetic_logged_bandit(p_risk, y_true, fn_fp_ratio=fn_fp_ratio, seed=seed)
    p = sim["p_risk"]
    a = sim["a_logged"]
    r_obs = sim["r_obs"]
    n = len(p)
    feat = np.log(p / (1.0 - p)).reshape(-1, 1)
    # Optional realistic censoring: high-risk logged action=1 drops 40% of fraud labels
    if censor_rejected:
        obs_mask = ~((a == 1) & (y_true == 1) & (rng.random(n) < 0.40))
    else:
        obs_mask = np.ones(n, dtype=bool)

    e_oof = np.full(n, 0.5, dtype=np.float64)
    mu0_oof = np.zeros(n, dtype=np.float64)
    mu1_oof = np.zeros(n, dtype=np.float64)
    folds = rng.integers(0, n_folds, size=n)

    for k in range(n_folds):
        tr_all = folds != k
        va = folds == k
        # Propensity e(a|x) is ALWAYS observed even when outcome r is censored!
        lr_e = LogisticRegression(solver="lbfgs")
        lr_e.fit(feat[tr_all], a[tr_all])
        e_oof[va] = lr_e.predict_proba(feat[va])[:, 1]
        # Outcome models mu0(x), mu1(x) depend on risk score p (NOT collapsed global scalar mean!)
        # and train strictly on uncensored observed rows.
        from sklearn.linear_model import Ridge

        m0 = tr_all & obs_mask & (a == 0)
        m1 = tr_all & obs_mask & (a == 1)
        if m0.sum() >= 5:
            reg0 = Ridge(alpha=1.0).fit(np.column_stack([p[m0], feat[m0].ravel()]), r_obs[m0])
            mu0_oof[va] = reg0.predict(np.column_stack([p[va], feat[va].ravel()]))
        if m1.sum() >= 5:
            reg1 = Ridge(alpha=1.0).fit(np.column_stack([p[m1], feat[m1].ravel()]), r_obs[m1])
            mu1_oof[va] = reg1.predict(np.column_stack([p[va], feat[va].ravel()]))

    # Target policy: escalate top risk band (p >= 0.04)
    # Evaluate strictly on OBSERVED rows when censor_rejected=True (NO peeking at censored labels!).
    pi_target = (p >= 0.04).astype(np.int64)
    eval_mask = obs_mask if censor_rejected else np.ones(n, dtype=bool)
    res = evaluate_policy_ips_dr(
        p[eval_mask], a[eval_mask], r_obs[eval_mask], e_oof[eval_mask], pi_target[eval_mask],
        mu0_hat=mu0_oof[eval_mask], mu1_hat=mu1_oof[eval_mask],
        true_r0=None, true_r1=None,
    )
    res["oracle_value"] = round(float(np.mean(np.where(pi_target == 1, sim["r1_true"], sim["r0_true"]))), 5)
    res["dr_bias"] = round(res["dr"] - res["oracle_value"], 5)
    res["ips_bias"] = round(res["ips"] - res["oracle_value"], 5)
    res["dm_bias"] = round(res["dm"] - res["oracle_value"], 5)
    denom = max(abs(res["oracle_value"]), 1e-6)
    res["dr_rel_bias_pct"] = round(abs(res["dr_bias"]) / denom * 100.0, 3)
    res["ips_rel_bias_pct"] = round(abs(res["ips_bias"]) / denom * 100.0, 3)
    res["cross_fitted_folds"] = n_folds
    res["censor_rejected"] = censor_rejected
    res["unobserved_pct"] = round(float(1.0 - obs_mask.mean()) * 100.0, 2)
    return res


def run_dr_ope_benchmark(
    *,
    n_mc_trials: int = 20,
    sample_n: int = 25000,
    out_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    fp = json.loads((REPO_ROOT / "reports" / "frozen_policy_m6.json").read_text(encoding="utf-8"))
    policy_cfg = load_yaml("configs/split_policy.yaml")
    pq = REPO_ROOT / policy_cfg["dataset"]["path"]

    chall = MonotoneLightGBMChallenger.load(REPO_ROOT / fp["challenger_dir"])
    df_m7 = pl.read_parquet(pq).filter(pl.col("month") == 7)
    X_m7, y_m7 = extract_features_and_label(df_m7, include_protected=False)
    p_m7 = chall.predict_proba_batch(X_m7)

    rng = np.random.default_rng(20270101)
    idx = rng.choice(len(y_m7), size=min(sample_n, len(y_m7)), replace=False)
    p_sub = p_m7[idx]
    y_sub = y_m7[idx]
    # Target policy: RiskGuard Bayes-step-up cutoff p >= tau_step
    tau_step = float(fp["tau_step"])
    pi_target = (p_sub >= tau_step).astype(np.int64)

    dm_biases, ips_biases, dr_biases = [], [], []
    ips_ses, dr_ses = [], []
    last_eval: dict[str, Any] = {}
    last_params: dict[str, Any] = {}

    for t in range(n_mc_trials):
        sim = simulate_semi_synthetic_logged_bandit(p_sub, y_sub, seed=20270101 + t)
        a_log = sim["a_logged"]
        r_obs = sim["r_obs"]
        # Deliberately misspecify propensity slightly for IPS stress test (DR stays consistent!)
        feat_1d = np.log(np.clip(p_sub, 1e-6, 1 - 1e-6) / (1.0 - np.clip(p_sub, 1e-6, 1 - 1e-6))).reshape(-1, 1)
        lr_e = LogisticRegression(C=1.0).fit(feat_1d, a_log)
        e_hat = lr_e.predict_proba(feat_1d)[:, 1]
        # Cross-fit nuisance outcome models mu0(x), mu1(x)
        half = len(p_sub) // 2
        mu0_hat = np.empty_like(r_obs)
        mu1_hat = np.empty_like(r_obs)
        for tr_sl, te_sl in ((slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))):
            a_tr = a_log[tr_sl]
            r_tr = r_obs[tr_sl]
            # Ridge-smoothed linear-in-risk estimate per action
            for act_val, out_arr in ((0, mu0_hat), (1, mu1_hat)):
                m = a_tr == act_val
                xs = np.column_stack([np.ones(m.sum()), p_sub[tr_sl][m]])
                coef, *_ = np.linalg.lstsq(xs, r_tr[m], rcond=None)
                out_arr[te_sl] = coef[0] + coef[1] * p_sub[te_sl]
        ev = evaluate_policy_ips_dr(
            p_sub,
            a_log,
            r_obs,
            e_hat,
            pi_target,
            mu0_hat=mu0_hat,
            mu1_hat=mu1_hat,
            true_r0=sim["r0_true"],
            true_r1=sim["r1_true"],
        )
        dm_biases.append(ev["dm_bias"])
        ips_biases.append(ev["ips_bias"])
        dr_biases.append(ev["dr_bias"])
        ips_ses.append(ev["ips_se"])
        dr_ses.append(ev["dr_se"])
        last_eval = ev
        last_params = sim["params"]

    oracle_abs = max(abs(float(last_eval.get("oracle_value", 1.0))), 1e-6)
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "data_regime": "semi_synthetic_logged_propensity",
        "honest_boundary": (
            "BAF contains strictly observational (X, y) data without randomized friction logs. "
            "This module attaches a synthetic logged propensity policy and imperfect analyst TPR/FPR "
            "(replacing the naive 100% accuracy assumption) solely to validate Doubly Robust (DR-OPE) "
            "bias/variance behavior vs IPS/DM. It does NOT claim measured causal uplift on real BAF drop-offs."
        ),
        "n_mc_trials": n_mc_trials,
        "sample_n": len(y_sub),
        "target_policy": f"step_up_or_review if challenger_prob >= {tau_step}",
        "target_policy_flag_rate": round(float(pi_target.mean()), 4),
        "simulation_params": last_params,
        "monte_carlo_summary": {
            "oracle_value_example": last_eval["oracle_value"],
            "dm_mean_abs_bias": round(float(np.mean(np.abs(dm_biases))), 5),
            "ips_mean_abs_bias": round(float(np.mean(np.abs(ips_biases))), 5),
            "dr_mean_abs_bias": round(float(np.mean(np.abs(dr_biases))), 5),
            "dr_mean_rel_bias_pct": round(float(np.mean(np.abs(dr_biases))) / oracle_abs * 100.0, 3),
            "ips_mean_se": round(float(np.mean(ips_ses)), 5),
            "dr_mean_se": round(float(np.mean(dr_ses)), 5),
            "se_reduction_dr_vs_ips_pct": round(
                (1.0 - float(np.mean(dr_ses)) / max(float(np.mean(ips_ses)), 1e-9)) * 100.0, 2
            ),
        },
        "last_trial_detail": last_eval,
    }
    dest = out_path or (REPO_ROOT / "reports" / "v23_dr_ope_semisynthetic.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_dr_ope_benchmark()
    print(f"DR_OPE_OK regime={rep['data_regime']} summary={rep['monte_carlo_summary']}")
