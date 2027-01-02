"""Post-blind M7 audit comparing Fixed Mondrian CP vs Weighted Mondrian CP vs damped Delayed-ACI."""
from __future__ import annotations

import json
import pathlib
from datetime import UTC, datetime
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from riskguard.config import REPO_ROOT, load_yaml
from riskguard.data.shared_features import extract_features_and_label
from riskguard.modeling.challenger import (
    MonotoneLightGBMChallenger,
    _encode_lgbm_matrix,
)
from riskguard.modeling.conformal_adaptive import (
    fit_weighted_mondrian_quantiles,
    simulate_delayed_aci_class1,
)
from riskguard.modeling.mondrian_cp import (
    evaluate_conformal_coverage,
    mondrian_predict_sets_batch,
)
from riskguard.modeling.shift_estimators import density_ratio_weights_from_domain_prob


def run_adaptive_cp_m7(out_path: pathlib.Path | None = None) -> dict[str, Any]:
    fp = json.loads((REPO_ROOT / "reports" / "frozen_policy_m6.json").read_text(encoding="utf-8"))
    policy_cfg = load_yaml("configs/split_policy.yaml")
    pq = REPO_ROOT / policy_cfg["dataset"]["path"]

    chall = MonotoneLightGBMChallenger.load(REPO_ROOT / fp["challenger_dir"])
    df_all = pl.read_parquet(pq)
    df_m5 = df_all.filter(pl.col("month") == 5)
    df_m7 = df_all.filter(pl.col("month") == 7)

    X_m5, y_m5 = extract_features_and_label(df_m5, include_protected=False)
    X_m7, y_m7 = extract_features_and_label(df_m7, include_protected=False)

    p_m5 = chall.predict_proba_batch(X_m5)
    p_m7 = chall.predict_proba_batch(X_m7)

    # 1) Fixed M5 Mondrian CP baseline evaluated on M7
    q0_fix, q1_fix = float(fp["q0"]), float(fp["q1"])
    sets_fix = mondrian_predict_sets_batch(p_m7, q0_fix, q1_fix)
    cov_fix = {k: round(v, 6) for k, v in evaluate_conformal_coverage(y_m7, sets_fix).items()}

    # 2) Domain classifier density-ratio weighting (M5 vs unlabeled M7 X only!)
    mat_m5 = _encode_lgbm_matrix(X_m5, chall.feature_names, chall.cat_vocab)
    mat_m7 = _encode_lgbm_matrix(X_m7, chall.feature_names, chall.cat_vocab)
    n_sub = min(30000, len(mat_m5), len(mat_m7))
    rng = np.random.default_rng(42)
    i5 = rng.choice(len(mat_m5), size=n_sub, replace=False)
    i7 = rng.choice(len(mat_m7), size=n_sub, replace=False)
    X_dom = np.vstack([mat_m5[i5], mat_m7[i7]])
    y_dom = np.concatenate([np.zeros(n_sub, dtype=np.int64), np.ones(n_sub, dtype=np.int64)])
    X_dtr, X_dte, y_dtr, y_dte = train_test_split(X_dom, y_dom, test_size=0.3, stratify=y_dom, random_state=42)
    dom_clf = lgb.LGBMClassifier(
        n_estimators=80, max_depth=4, num_leaves=15, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=4
    )
    dom_clf.fit(X_dtr, y_dtr)
    dom_auroc = float(roc_auc_score(y_dte, dom_clf.predict_proba(X_dte)[:, 1]))

    p_dom_m5 = dom_clf.predict_proba(mat_m5)[:, 1]
    w_info = density_ratio_weights_from_domain_prob(p_dom_m5, clip_low=0.2, clip_high=5.0, min_ess_ratio=0.20)
    w_cal = w_info["weights"]

    wq = fit_weighted_mondrian_quantiles(y_m5, p_m5, w_cal, alpha_0=0.05, alpha_1=0.10, min_positives=100)
    sets_w = mondrian_predict_sets_batch(p_m7, wq["q0"], wq["q1"])
    cov_w = {k: round(v, 6) for k, v in evaluate_conformal_coverage(y_m7, sets_w).items()}

    # 3) Damped Delayed-ACI (gamma=0.02, 1-batch delay so current batch NEVER sees its own labels)
    aci = simulate_delayed_aci_class1(
        y_m7,
        p_m7,
        q0_fixed=q0_fix,
        q1_scores_cal=1.0 - p_m5[y_m5 == 1],
        alpha_target=0.10,
        gamma=0.02,
        label_lag_batches=1,
        batch_size=5000,
    )

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "audit_type": "post_blind_readonly_diagnostic",
        "domain_classifier_m5_vs_m7_auroc": round(dom_auroc, 4),
        "density_ratio_ess_audit": {
            "raw_ess_ratio": w_info["raw_ess_ratio"],
            "clipped_ess_ratio": w_info["clipped_ess_ratio"],
            "clip_bounds": w_info["clip_bounds"],
            "min_ess_ratio_guard": w_info["min_ess_ratio_guard"],
            "min_raw_ess_ratio_guard": w_info["min_raw_ess_ratio_guard"],
            "raw_ess_guard_triggered": w_info["raw_ess_guard_triggered"],
            "ess_guard_triggered_fallback": w_info["ess_guard_triggered_fallback"],
            "fallback_mode": w_info["fallback_mode"],
            "recommended_action": w_info["recommended_action"],
            "raw_ess_warning": bool(float(w_info["raw_ess_ratio"]) < 0.05),
            "raw_ess_note": (
                "EXTREME_COVARIATE_SHIFT: unclipped ESS < 5%; auto-fallback triggered — clipping [0.2, 5.0] "
                "must NOT mask importance-weighting collapse."
                if float(w_info["raw_ess_ratio"]) < 0.05
                else "OK"
            ),
        },
        "fixed_mondrian_m5_on_m7": {"q0": q0_fix, "q1": q1_fix, **cov_fix},
        "weighted_mondrian_on_m7": {**wq, **cov_w},
        "delayed_aci_on_m7": {
            "alpha_target": aci["alpha_target"],
            "gamma": aci["gamma"],
            "label_lag_batches": aci["label_lag_batches"],
            "final_alpha_t": aci["final_alpha_t"],
            "n_batches": len(aci["batches"]),
            **aci["overall"],
        },
    }
    dest = out_path or (REPO_ROOT / "reports" / "v23_adaptive_cp_m7.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_adaptive_cp_m7()
    print(
        f"ADAPTIVE_CP_OK dom_auroc={rep['domain_classifier_m5_vs_m7_auroc']} "
        f"ess={rep['density_ratio_ess_audit']['clipped_ess_ratio']} "
        f"fix_c1={rep['fixed_mondrian_m5_on_m7']['class1_coverage']} "
        f"w_c1={rep['weighted_mondrian_on_m7']['class1_coverage']} "
        f"aci_c1={rep['delayed_aci_on_m7']['class1_coverage']} "
        f"aci_gray={rep['delayed_aci_on_m7']['gray_zone_rate']}"
    )
