"""FINAL SINGLE-RUN BLIND TEST ON M7 (month == 7). Never tune anything after viewing output!

Records exact execution timestamp, artifact SHA-256 fingerprints, CBPE reconciliation,
2-month Label-Lag comparison, Mondrian vs Marginal coverage, 4-tier funnel & 3x3 friction matrix,
fairness FPR_Ratio (no_age vs with_age), 1,000-row M7 parity check, and dumps model_card.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from riskguard.config import REPO_ROOT, load_yaml
from riskguard.data.shared_features import extract_features_and_label
from riskguard.gateway.decision_core import PolicyParams
from riskguard.gateway.replay_cli import run_parity_check
from riskguard.governance.model_card import build_model_card
from riskguard.modeling.challenger import MonotoneLightGBMChallenger
from riskguard.modeling.eval_frontier import (
    apply_policy_batch,
    compute_cbpe,
    compute_domain_auroc,
    compute_fairness_fpr_ratio,
    compute_funnel_and_friction,
    compute_psi,
)
from riskguard.modeling.mondrian_cp import (
    evaluate_conformal_coverage,
    mondrian_predict_sets_batch,
)
from riskguard.modeling.scorecard import PDOScorecard


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _ranking_metrics_no_ece(y_true: np.ndarray, p_pred: np.ndarray) -> dict[str, float]:
    """M7 ranking metrics WITHOUT ECE gating (per SPEC P4: ECE gate restricted to labeled M4/M6)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(p_pred, dtype=np.float64)
    fpr, tpr, _ = roc_curve(y, p)
    ks = float(np.max(np.abs(tpr - fpr)))
    rec_1 = float(np.max(tpr[fpr <= 0.01])) if np.any(fpr <= 0.01) else 0.0
    rec_5 = float(np.max(tpr[fpr <= 0.05])) if np.any(fpr <= 0.05) else 0.0
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 6),
        "pr_auc": round(float(average_precision_score(y, p)), 6),
        "ks": round(ks, 6),
        "recall_at_1pct_fpr": round(rec_1, 6),
        "recall_at_5pct_fpr": round(rec_5, 6),
    }


def run_blind_m7() -> dict[str, Any]:
    out_path = REPO_ROOT / "reports" / "m7_blind_test_result.json"
    if out_path.exists():
        raise RuntimeError(
            f"M7_SINGLE_RUN_LOCK: {out_path} already exists! Refusing to re-run blind test to prevent post-hoc tuning."
        )

    fp_path = REPO_ROOT / "reports" / "frozen_policy_m6.json"
    fp = json.loads(fp_path.read_text(encoding="utf-8"))
    policy_cfg = load_yaml("configs/split_policy.yaml")
    rule_cfg = load_yaml("configs/hard_rules_v1.yaml")
    eda_rep = json.loads((REPO_ROOT / "reports" / "day1_eda_audit.json").read_text(encoding="utf-8"))
    stage1_rep = json.loads((REPO_ROOT / "reports" / "stage1_training_report.json").read_text(encoding="utf-8"))
    stage2_rep = json.loads((REPO_ROOT / "reports" / "stage2_eval_report.json").read_text(encoding="utf-8"))
    # F-16: prefer latest live v2 harness evaluation when available.
    h_v2 = REPO_ROOT / "reports" / "eval_harness_live_zcode_v2.json"
    harness_path = h_v2 if h_v2.exists() else (REPO_ROOT / "reports" / "eval_harness_report.json")
    harness_rep = json.loads(harness_path.read_text(encoding="utf-8"))

    # Lock pre-blind checksums BEFORE loading M7
    pre_blind_sha = {
        "frozen_policy_m6_json": _sha256_file(fp_path),
        "hard_rules_v1_yaml": _sha256_file(REPO_ROOT / "configs" / "hard_rules_v1.yaml"),
        "champion_no_age_json": _sha256_file(REPO_ROOT / fp["champion_path"]),
        "challenger_no_age_booster": _sha256_file(REPO_ROOT / fp["challenger_dir"] / "lgbm_booster.txt"),
    }
    exec_ts = datetime.now(UTC).isoformat()

    champ_no_age = PDOScorecard.load(REPO_ROOT / fp["champion_path"])
    chall_no_age = MonotoneLightGBMChallenger.load(REPO_ROOT / fp["challenger_dir"])
    champ_with_age = PDOScorecard.load(REPO_ROOT / "reports" / "artifacts" / "champion_with_age.json")
    chall_with_age = MonotoneLightGBMChallenger.load(REPO_ROOT / "reports" / "artifacts" / "challenger_with_age")

    policy = PolicyParams(
        tau_rej=float(fp["tau_rej"]),
        tau_rev=float(fp["tau_rev"]),
        tau_step=float(fp["tau_step"]),
        q0=float(fp["q0"]),
        q1=float(fp["q1"]),
        min_product_limit=float(fp["min_product_limit"]),
        step_up_limit_multiplier=float(fp["step_up_limit_multiplier"]),
        model_version=str(fp["model_version"]),
        policy_version=str(fp["policy_version"]),
        prompt_version=str(fp["prompt_version"]),
    )
    q_marg = float(fp["marginal_q"])

    pq = REPO_ROOT / policy_cfg["dataset"]["path"]
    df_m0_m3 = pl.read_parquet(pq).filter(pl.col("month").is_in([0, 1, 2, 3]))
    df_m4 = pl.read_parquet(pq).filter(pl.col("month") == 4)
    df_m7 = pl.read_parquet(pq).filter(pl.col("month") == 7)

    X_tr, _ = extract_features_and_label(df_m0_m3, include_protected=False)
    _, y_m4 = extract_features_and_label(df_m4, include_protected=False)
    X_m7, y_m7 = extract_features_and_label(df_m7, include_protected=False)
    X_m7_wa, _ = extract_features_and_label(df_m7, include_protected=True)
    ages_m7 = df_m7.select("customer_age").to_numpy().ravel().astype(np.float64)
    limits_m7 = df_m7.select("proposed_credit_limit").to_numpy().ravel().astype(np.float64)

    p_champ_m7 = champ_no_age.predict_proba_batch(X_m7)
    p_chall_m7 = chall_no_age.predict_proba_batch(X_m7)
    p_champ_m7_wa = champ_with_age.predict_proba_batch(X_m7_wa)
    p_chall_m7_wa = chall_with_age.predict_proba_batch(X_m7_wa)
    p_chall_tr = chall_no_age.predict_proba_batch(X_tr)

    actions_m7, csets_m7, hard_rej_m7 = apply_policy_batch(X_m7, p_champ_m7, p_chall_m7, rule_cfg, policy)
    marg_csets_m7 = mondrian_predict_sets_batch(p_chall_m7, q_marg, q_marg)

    # Operating point metrics for Challenger+Rules (manual_review + reject)
    flagged_m7 = (actions_m7 == "reject") | (actions_m7 == "manual_review")
    tp_op = int(np.sum(flagged_m7 & (y_m7 == 1)))
    fp_op = int(np.sum(flagged_m7 & (y_m7 == 0)))
    fn_op = int(np.sum((~flagged_m7) & (y_m7 == 1)))
    tn_op = int(np.sum((~flagged_m7) & (y_m7 == 0)))
    prec_op = tp_op / max(tp_op + fp_op, 1)
    rec_op = tp_op / max(tp_op + fn_op, 1)
    fpr_op = fp_op / max(fp_op + tn_op, 1)

    # Top-K=2% Alerts per Fraud Caught comparison (Champion vs Challenger vs Policy review+reject)
    k_n = math.floor(float(policy_cfg["thresholds"]["default_review_capacity"]) * len(y_m7))
    def _topk_alerts(y: np.ndarray, p: np.ndarray, k: int) -> dict[str, Any]:
        top_idx = np.argsort(-p)[:k]
        tp_k = int(y[top_idx].sum())
        prec_k = tp_k / max(k, 1)
        return {
            "k": k,
            "tp": tp_k,
            "precision_at_k": round(prec_k, 6),
            "recall_at_k": round(tp_k / max(int(y.sum()), 1), 6),
            "alerts_per_fraud_caught": round(1.0 / prec_k, 2) if prec_k > 0 else None,
        }

    # Unlabeled drift monitoring (NO ECE gate claimed on unlabeled M7!)
    psi_m7 = compute_psi(p_chall_tr, p_chall_m7, n_bins=10)
    dom_auroc_m7 = compute_domain_auroc(X_tr, X_m7, chall_no_age.cat_vocab, chall_no_age.feature_names)
    cbpe_m7 = compute_cbpe(p_chall_m7, flagged_m7, y_true=y_m7, ref_prior=float(y_m4.mean()))

    # Fairness FPR_Ratio (5% FPR + operational policy)
    fair_cfg = policy_cfg["fairness_thresholds"]
    def _at_5pct_fpr(y: np.ndarray, p: np.ndarray) -> np.ndarray:
        return p >= float(np.quantile(p[y == 0], 0.95))

    fairness_m7 = {
        "champion_no_age_at_5pct_fpr": compute_fairness_fpr_ratio(
            y_m7, _at_5pct_fpr(y_m7, p_champ_m7), ages_m7,
            age_threshold=int(fair_cfg["age_split_threshold"]), max_fpr_ratio=float(fair_cfg["max_fpr_ratio"]),
        ),
        "champion_with_age_at_5pct_fpr": compute_fairness_fpr_ratio(
            y_m7, _at_5pct_fpr(y_m7, p_champ_m7_wa), ages_m7,
            age_threshold=int(fair_cfg["age_split_threshold"]), max_fpr_ratio=float(fair_cfg["max_fpr_ratio"]),
        ),
        "challenger_no_age_at_5pct_fpr": compute_fairness_fpr_ratio(
            y_m7, _at_5pct_fpr(y_m7, p_chall_m7), ages_m7,
            age_threshold=int(fair_cfg["age_split_threshold"]), max_fpr_ratio=float(fair_cfg["max_fpr_ratio"]),
        ),
        "challenger_with_age_at_5pct_fpr": compute_fairness_fpr_ratio(
            y_m7, _at_5pct_fpr(y_m7, p_chall_m7_wa), ages_m7,
            age_threshold=int(fair_cfg["age_split_threshold"]), max_fpr_ratio=float(fair_cfg["max_fpr_ratio"]),
        ),
        "challenger_no_age_policy_rev_or_rej": compute_fairness_fpr_ratio(
            y_m7, flagged_m7, ages_m7,
            age_threshold=int(fair_cfg["age_split_threshold"]), max_fpr_ratio=float(fair_cfg["max_fpr_ratio"]),
        ),
    }

    # Funnel + 3x3 friction sensitivity on M7
    grid_cfg = policy_cfg["friction_sensitivity_grid"]
    funnel_m7 = compute_funnel_and_friction(
        actions_m7, y_m7, limits_m7,
        min_product_limit=policy.min_product_limit,
        step_up_multiplier=policy.step_up_limit_multiplier,
        good_dropoffs=tuple(float(v) for v in grid_cfg["good_dropoff_rates"]),
        fraud_deterrences=tuple(float(v) for v in grid_cfg["fraud_kyc_deterrence_rates"]),
    )

    # 1,000-row Offline-Online Parity check & replay on M7
    parity_m7 = run_parity_check(
        parquet_path=pq,
        frozen_policy_path=fp_path,
        rules_path=REPO_ROOT / "configs" / "hard_rules_v1.yaml",
        kill_switch_path=REPO_ROOT / "configs" / "kill_switch.yaml",
        month=7,
        n_samples=1000,
        seed=42,
        out_db_path=REPO_ROOT / "reports" / "artifacts" / "m7_parity_audit.db",
    )
    (REPO_ROOT / "reports" / "parity_check.json").write_text(
        json.dumps(parity_m7, indent=2) + "\n", encoding="utf-8"
    )

    m7_report: dict[str, Any] = {
        "executed_at": exec_ts,
        "single_run_blind_test": True,
        "label_lag_protocol": "M0-M3 train + M4 early-stop/Platt -> blind M7 (2-month M5/M6 label-lag blackout)",
        "pre_blind_sha256": pre_blind_sha,
        "frozen_policy": fp,
        "n_rows_m7": len(y_m7),
        "n_fraud_m7": int(y_m7.sum()),
        "fraud_rate_m7": round(float(y_m7.mean()), 6),
        "metrics_m7": {
            "champion_no_age": _ranking_metrics_no_ece(y_m7, p_champ_m7),
            "challenger_no_age": _ranking_metrics_no_ece(y_m7, p_chall_m7),
            "champion_with_age": _ranking_metrics_no_ece(y_m7, p_champ_m7_wa),
            "challenger_with_age": _ranking_metrics_no_ece(y_m7, p_chall_m7_wa),
            "champion_top_2pct": _topk_alerts(y_m7, p_champ_m7, k_n),
            "challenger_top_2pct": _topk_alerts(y_m7, p_chall_m7, k_n),
            "challenger_plus_rules_operating_point": {
                "tp": tp_op,
                "fp": fp_op,
                "fn": fn_op,
                "tn": tn_op,
                "hard_rule_rejects": int(hard_rej_m7.sum()),
                "flag_rate": round(float(flagged_m7.mean()), 6),
                "precision": round(prec_op, 6),
                "recall": round(rec_op, 6),
                "fpr": round(fpr_op, 6),
                "alerts_per_fraud_caught": round(1.0 / prec_op, 2) if prec_op > 0 else None,
            },
        },
        "label_lag_decay_vs_m6": {
            "champion_pr_auc_delta": round(
                _ranking_metrics_no_ece(y_m7, p_champ_m7)["pr_auc"] - stage2_rep["metrics_m6"]["champion_no_age"]["pr_auc"], 6
            ),
            "challenger_pr_auc_delta": round(
                _ranking_metrics_no_ece(y_m7, p_chall_m7)["pr_auc"] - stage2_rep["metrics_m6"]["challenger_no_age"]["pr_auc"], 6
            ),
            "challenger_roc_auc_delta": round(
                _ranking_metrics_no_ece(y_m7, p_chall_m7)["roc_auc"] - stage2_rep["metrics_m6"]["challenger_no_age"]["roc_auc"], 6
            ),
        },
        "conformal_m7": {
            "mondrian": {k: round(v, 6) for k, v in evaluate_conformal_coverage(y_m7, csets_m7).items()},
            "marginal": {k: round(v, 6) for k, v in evaluate_conformal_coverage(y_m7, marg_csets_m7).items()},
        },
        "fairness_m7": fairness_m7,
        "funnel_and_friction_m7": funnel_m7,
        "cbpe_m7": cbpe_m7,
        "drift_m7_vs_m0_m3": {
            "score_psi": round(psi_m7, 6),
            "domain_classifier_auroc": round(dom_auroc_m7, 6),
            "psi_warn_threshold": float(policy_cfg["cbpe_gates"]["online_max_psi"]),
            "domain_auroc_threshold": float(policy_cfg["cbpe_gates"]["online_max_domain_auroc"]),
            "unlabeled_ece_gate_claimed": False,
        },
        "parity_m7_1000": parity_m7,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(m7_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Immediately dump SR 26-2 / NIST AI RMF 1.0 model_card.json
    build_model_card(
        eda_report=eda_rep,
        stage1_report=stage1_rep,
        stage2_report=stage2_rep,
        m7_report=m7_report,
        harness_report=harness_rep,
        parity_report=parity_m7,
    )
    return m7_report


if __name__ == "__main__":
    rep = run_blind_m7()
    cm = rep["metrics_m7"]["champion_no_age"]
    ch = rep["metrics_m7"]["challenger_no_age"]
    cp = rep["conformal_m7"]
    print(
        f"M7_BLIND_OK n={rep['n_rows_m7']} fraud={rep['n_fraud_m7']} "
        f"champ_pr={cm['pr_auc']} chall_pr={ch['pr_auc']} chall_roc={ch['roc_auc']} "
        f"mond_c1={cp['mondrian']['class1_coverage']} marg_c1={cp['marginal']['class1_coverage']} "
        f"fair_no_age={rep['fairness_m7']['challenger_no_age_at_5pct_fpr']['fpr_ratio_50plus_over_under50']} "
        f"psi_m7={rep['drift_m7_vs_m0_m3']['score_psi']} dom_auc={rep['drift_m7_vs_m0_m3']['domain_classifier_auroc']} "
        f"parity_ok={rep['parity_m7_1000']['passed']}"
    )
