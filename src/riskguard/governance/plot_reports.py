"""Generate publication-quality matplotlib PNG figures strictly from real reports/*.json."""
from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from riskguard.config import REPO_ROOT


def _load(name: str) -> dict:
    return json.loads((REPO_ROOT / "reports" / name).read_text(encoding="utf-8"))


def generate_all_charts(out_dir: pathlib.Path | None = None) -> list[pathlib.Path]:
    dest = out_dir or (REPO_ROOT / "reports")
    dest.mkdir(parents=True, exist_ok=True)
    s1 = _load("stage1_training_report.json")
    s2 = _load("stage2_eval_report.json")
    m7 = _load("m7_blind_test_result.json")
    cf_path = dest / "label_lag_counterfactual.json"
    cf = json.loads(cf_path.read_text(encoding="utf-8")) if cf_path.exists() else None

    plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    created: list[pathlib.Path] = []

    # Fig 1: M7 Model Comparison + M4 Platt Calibration Effect
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    metrics = ["roc_auc", "pr_auc", "ks", "recall_at_1pct_fpr", "recall_at_5pct_fpr"]
    labels = ["ROC-AUC", "PR-AUC", "KS", "R@1%FPR", "R@5%FPR"]
    x = np.arange(len(metrics))
    w = 0.26
    champ = [m7["metrics_m7"]["champion_no_age"][k] for k in metrics]
    chall = [m7["metrics_m7"]["challenger_no_age"][k] for k in metrics]
    ax1.bar(x - w / 2, champ, w, label="Champion (PDO LR, no_age)", color="#4C78A8")
    ax1.bar(x + w / 2, chall, w, label="Challenger (Mono LGBM+Platt, no_age)", color="#F58518")
    if cf is not None:
        fresh = [cf["fresh_upper_bound_m7"][k] for k in metrics]
        ax1.bar(x + 1.5 * w, fresh, w * 0.85, label="Fresh Counterfactual (M0-M5->M7)", color="#54A24B", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=12)
    ax1.set_ylim(0, 1.02)
    ax1.set_title("M7 Blind Test: Ranking Metrics")
    ax1.legend(fontsize=8, loc="upper right")

    ece_labels = ["LGBM Raw\n(M4)", "LGBM Platt\n(M4)", "Champ LR\n(M4)", "LGBM Platt\n(M6)"]
    ece_vals = [
        s1["variants"]["no_age"]["metrics_m4"]["challenger_raw_uncalibrated"]["ece_15bin"],
        s1["variants"]["no_age"]["metrics_m4"]["challenger_platt"]["ece_15bin"],
        s1["variants"]["no_age"]["metrics_m4"]["champion_lr"]["ece_15bin"],
        s2["metrics_m6"]["challenger_no_age"]["ece_15bin"],
    ]
    colors = ["#E45756", "#54A24B", "#4C78A8", "#72B7B2"]
    bars = ax2.bar(ece_labels, ece_vals, color=colors)
    ax2.axhline(0.015, color="#B22222", linestyle="--", linewidth=1.2, label="Offline ECE Gate (0.015)")
    for b, v in zip(bars, ece_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    ax2.set_title("Offline Calibration (ECE 15-bin, Labeled Splits Only)")
    ax2.set_ylabel("ECE")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    p1 = dest / "fig1_m7_model_comparison.png"
    fig.savefig(p1)
    plt.close(fig)
    created.append(p1)

    # Fig 2: Mondrian CP vs Marginal Split CP Minority Coverage Collapse
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    splits = ["M5 (Cal Fit)", "M6 (OOT Sandbox)", "M7 (Blind Test)"]
    xs = np.arange(len(splits))
    mond_c1 = [
        s1["variants"]["no_age"]["conformal_m5"]["mondrian_m5_cal_fit"]["class1_coverage"],
        s2["conformal_m6"]["mondrian"]["class1_coverage"],
        m7["conformal_m7"]["mondrian"]["class1_coverage"],
    ]
    marg_c1 = [
        s1["variants"]["no_age"]["conformal_m5"]["marginal_m5_cal_fit"]["class1_coverage"],
        s2["conformal_m6"]["marginal"]["class1_coverage"],
        m7["conformal_m7"]["marginal"]["class1_coverage"],
    ]
    mond_c0 = [
        s1["variants"]["no_age"]["conformal_m5"]["mondrian_m5_cal_fit"]["class0_coverage"],
        s2["conformal_m6"]["mondrian"]["class0_coverage"],
        m7["conformal_m7"]["mondrian"]["class0_coverage"],
    ]
    b1 = ax.bar(xs - 0.25, mond_c1, 0.24, label="Mondrian Fraud Coverage (Y=1)", color="#F58518")
    b2 = ax.bar(xs, marg_c1, 0.24, label="Marginal Fraud Coverage (Y=1)", color="#E45756")
    ax.bar(xs + 0.25, mond_c0, 0.24, label="Mondrian Good Coverage (Y=0)", color="#4C78A8", alpha=0.85)
    ax.axhline(0.90, color="#333333", linestyle="--", linewidth=1.1, label="Target 1 - alpha_1 = 0.90")
    for b, v in zip(b1, mond_c1):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.1%}", ha="center", fontsize=8)
    for b, v in zip(b2, marg_c1):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.1%}", ha="center", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels(splits)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Coverage")
    ax.set_title("Mondrian vs Marginal Split Conformal Coverage")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    p2 = dest / "fig2_mondrian_vs_marginal.png"
    fig.savefig(p2)
    plt.close(fig)
    created.append(p2)

    # Fig 3: M7 4-Tier Conversion Funnel & 3x3 Friction Sensitivity Matrix
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    tiers = ["approve", "step_up_cap", "manual_review", "reject"]
    tier_shares = [m7["funnel_and_friction_m7"]["tiers"][t]["share"] * 100 for t in tiers]
    tier_fr = [m7["funnel_and_friction_m7"]["tiers"][t]["fraud_rate"] * 100 for t in tiers]
    tbars = ax1.bar(tiers, tier_shares, color=["#54A24B", "#F2CF5B", "#F58518", "#E45756"])
    for b, sh, fr in zip(tbars, tier_shares, tier_fr):
        ax1.text(b.get_x() + b.get_width() / 2, sh + 1.2, f"{sh:.2f}%\n(fraud {fr:.2f}%)", ha="center", fontsize=8)
    ax1.set_ylim(0, 88)
    ax1.set_ylabel("Application Share (%)")
    ax1.set_title("M7 4-Tier Decision Funnel (n=96,843)")

    grid = m7["funnel_and_friction_m7"]["friction_matrix_3x3"]
    drops = sorted({c["good_dropoff"] for c in grid})
    dets = sorted({c["fraud_kyc_deterrence"] for c in grid})
    mat_prev = np.zeros((len(drops), len(dets)))
    mat_slip = np.zeros((len(drops), len(dets)))
    for c in grid:
        i = drops.index(c["good_dropoff"])
        j = dets.index(c["fraud_kyc_deterrence"])
        mat_prev[i, j] = c["fraud_prevented_rate"] * 100
        mat_slip[i, j] = c["net_slip_fraud_rate"] * 100
    im = ax2.imshow(mat_prev, cmap="YlGn", vmin=25, vmax=75, aspect="auto")
    ax2.set_xticks(range(len(dets)))
    ax2.set_xticklabels([f"{int(d*100)}%" for d in dets])
    ax2.set_yticks(range(len(drops)))
    ax2.set_yticklabels([f"{int(d*100)}%" for d in drops])
    ax2.set_xlabel("Fraud KYC Deterrence Rate")
    ax2.set_ylabel("Good Applicant Drop-off Rate")
    ax2.set_title("M7 3x3 Friction Matrix: Fraud Prevented % (Slip Fraud %)")
    for i in range(len(drops)):
        for j in range(len(dets)):
            ax2.text(j, i, f"{mat_prev[i,j]:.1f}%\n(slip {mat_slip[i,j]:.2f}%)", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    fig.tight_layout()
    p3 = dest / "fig3_m7_funnel_and_friction.png"
    fig.savefig(p3)
    plt.close(fig)
    created.append(p3)

    # Fig 4: Fairness FPR_Ratio & Drift Monitoring (PSI vs Domain AUROC)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    f_labels = ["Champ\nwith_age", "Champ\nno_age", "Chall\nwith_age", "Chall\nno_age", "Policy\nrev+rej"]
    f_m7 = [
        m7["fairness_m7"]["champion_with_age_at_5pct_fpr"]["fpr_ratio_50plus_over_under50"],
        m7["fairness_m7"]["champion_no_age_at_5pct_fpr"]["fpr_ratio_50plus_over_under50"],
        m7["fairness_m7"]["challenger_with_age_at_5pct_fpr"]["fpr_ratio_50plus_over_under50"],
        m7["fairness_m7"]["challenger_no_age_at_5pct_fpr"]["fpr_ratio_50plus_over_under50"],
        m7["fairness_m7"]["challenger_no_age_policy_rev_or_rej"]["fpr_ratio_50plus_over_under50"],
    ]
    fbars = ax1.bar(f_labels, f_m7, color=["#B279A2", "#4C78A8", "#E45756", "#F58518", "#9D755D"])
    ax1.axhline(1.25, color="#B22222", linestyle="--", linewidth=1.2, label="P2 Gate (FPR_Ratio <= 1.25)")
    for b, v in zip(fbars, f_m7):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", fontsize=8)
    ax1.set_ylim(0, 3.8)
    ax1.set_ylabel("FPR(50+) / FPR(<50)")
    ax1.set_title("M7 Fairness Audit (Protected: customer_age)")
    ax1.legend(fontsize=8)

    d_labels = ["Score PSI\n(M6 vs M0-3)", "Score PSI\n(M7 vs M0-3)", "Domain AUROC\n(M6 vs M0-3)", "Domain AUROC\n(M7 vs M0-3)"]
    d_vals = [
        s2["drift_m6_vs_m0_m3"]["score_psi"],
        m7["drift_m7_vs_m0_m3"]["score_psi"],
        s2["drift_m6_vs_m0_m3"]["domain_classifier_auroc"],
        m7["drift_m7_vs_m0_m3"]["domain_classifier_auroc"],
    ]
    dbars = ax2.bar(d_labels, d_vals, color=["#54A24B", "#72B7B2", "#E45756", "#B22222"])
    ax2.axhline(0.20, color="#4C78A8", linestyle=":", linewidth=1.2, label="PSI Warn (0.20)")
    ax2.axhline(0.65, color="#B22222", linestyle="--", linewidth=1.2, label="Domain AUROC Warn (0.65)")
    for b, v in zip(dbars, d_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", fontsize=8)
    ax2.set_ylim(0, 1.12)
    ax2.set_title("Unlabeled Drift Monitoring (PSI vs Domain AUROC)")
    ax2.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    p4 = dest / "fig4_fairness_and_drift.png"
    fig.savefig(p4)
    plt.close(fig)
    created.append(p4)

    return created


if __name__ == "__main__":
    outs = generate_all_charts()
    for p in outs:
        print(f"CHART_OK {p} ({p.stat().st_size} B)")
