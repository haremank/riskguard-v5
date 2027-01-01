"""Generate publication-quality matplotlib PNG figures strictly from real reports/*.json.

Visual design principles:
- Okabe-Ito colorblind-safe palette with dual encoding (color + linestyle/marker).
- Independent Y axes for incompatible units (PR-AUC zoomed vs ROC-AUC; Score PSI vs Domain AUROC).
- Symmetric bar-group centering formula: x + (idx - (n - 1) / 2) * w.
- Dynamic dark/light cell text switching on heatmaps for WCAG contrast.
- No fabricated confidence intervals or Wilson error bars when source JSON only stores point estimates.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from riskguard.config import REPO_ROOT

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_SKY = "#56B4E9"
OI_PURPLE = "#CC79A7"
OI_CHARCOAL = "#334155"
OI_SLATE = "#64748B"


def _load(name: str) -> dict[str, Any]:
    return json.loads((REPO_ROOT / "reports" / name).read_text(encoding="utf-8"))


def _clean_ax(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.grid(axis=grid_axis, alpha=0.28, color="#CBD5E1", linewidth=0.8)
    ax.set_axisbelow(True)


def _text_color_for_rgb(rgb: tuple[float, float, float]) -> str:
    # Relative luminance (sRGB approx) for crisp black/white WCAG contrast on heatmap cells.
    lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    return "#0F172A" if lum > 0.46 else "#FFFFFF"


def _plot_fig1(
    dest: pathlib.Path,
    s1: dict[str, Any],
    s2: dict[str, Any],
    m7: dict[str, Any],
    cf: dict[str, Any] | None,
) -> pathlib.Path:
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(14.4, 4.7), gridspec_kw={"width_ratios": [1.55, 0.95, 1.15]}
    )
    fig.patch.set_facecolor("white")

    # Fig 1a: High-range ranking metrics (symmetric bar grouping)
    metrics = ["roc_auc", "ks", "recall_at_1pct_fpr", "recall_at_5pct_fpr"]
    labels = ["ROC-AUC", "KS", "R@1%FPR", "R@5%FPR"]
    series: list[tuple[str, list[float], str]] = [
        ("Champion (PDO LR)", [m7["metrics_m7"]["champion_no_age"][k] for k in metrics], OI_BLUE),
        ("Challenger (Mono LGBM)", [m7["metrics_m7"]["challenger_no_age"][k] for k in metrics], OI_VERMILION),
    ]
    if cf is not None and "fresh_upper_bound_m7" in cf:
        series.append(
            ("Fresh Upper (M0–M5→M7)", [cf["fresh_upper_bound_m7"][k] for k in metrics], OI_GREEN)
        )

    x = np.arange(len(metrics))
    n_s = len(series)
    w = 0.24 if n_s == 3 else 0.34
    for idx, (name, vals, col) in enumerate(series):
        offsets = x + (idx - (n_s - 1) / 2.0) * w
        bars = ax1.bar(offsets, vals, width=w * 0.92, label=name, color=col, edgecolor="none")
        for b, v in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.015,
                f"{v:.3f}" if n_s == 2 else f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=OI_CHARCOAL,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(0, 1.06)
    ax1.set_ylabel("Score")
    ax1.set_title("1a. M7 Blind Ranking Metrics\n(point estimates, n=96,843)", fontsize=10.5, fontweight="bold")
    _clean_ax(ax1, grid_axis="y")
    ax1.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=n_s, frameon=False)

    # Fig 1b: Dedicated zoomed PR-AUC panel with positive class prior baseline
    prior = float(m7.get("fraud_rate_m7", 0.014746))
    pr_items: list[tuple[str, float, str]] = [
        ("Champion\nPDO LR", float(m7["metrics_m7"]["champion_no_age"]["pr_auc"]), OI_BLUE),
        ("Challenger\nMono LGBM", float(m7["metrics_m7"]["challenger_no_age"]["pr_auc"]), OI_VERMILION),
    ]
    if cf is not None and "fresh_upper_bound_m7" in cf:
        pr_items.append(("Fresh Upper\nM0–M5→M7", float(cf["fresh_upper_bound_m7"]["pr_auc"]), OI_GREEN))
    px = np.arange(len(pr_items))
    pbars = ax2.bar(px, [v for _, v, _ in pr_items], width=0.58, color=[c for _, _, c in pr_items])
    for b, (_, v, _) in zip(pbars, pr_items):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            v + 0.007,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=OI_CHARCOAL,
        )
    ax2.axhline(prior, color=OI_SLATE, linestyle="--", linewidth=1.2, label=f"Fraud prior ({prior:.2%})")
    ax2.set_xticks(px)
    ax2.set_xticklabels([lbl for lbl, _, _ in pr_items], fontsize=8.3)
    ax2.set_ylim(0, 0.30)
    ax2.set_ylabel("PR-AUC")
    ax2.set_title("1b. Zoomed M7 PR-AUC\n(vs 1.47% random baseline)", fontsize=10.5, fontweight="bold")
    _clean_ax(ax2, grid_axis="y")
    ax2.legend(fontsize=7.6, loc="upper left", frameon=False)

    # Fig 1c: Offline calibration ECE 15-bin (labeled splits only)
    ece_items = [
        ("LGBM Raw\n(M4)", s1["variants"]["no_age"]["metrics_m4"]["challenger_raw_uncalibrated"]["ece_15bin"], OI_VERMILION),
        ("LGBM Platt\n(M4)", s1["variants"]["no_age"]["metrics_m4"]["challenger_platt"]["ece_15bin"], OI_GREEN),
        ("Champ LR\n(M4)", s1["variants"]["no_age"]["metrics_m4"]["champion_lr"]["ece_15bin"], OI_BLUE),
        ("LGBM Platt\n(M6)", s2["metrics_m6"]["challenger_no_age"]["ece_15bin"], OI_SKY),
    ]
    ex = np.arange(len(ece_items))
    ebars = ax3.bar(ex, [v for _, v, _ in ece_items], width=0.58, color=[c for _, _, c in ece_items])
    ax3.axhspan(0, 0.015, color=OI_GREEN, alpha=0.10, label="Gate safe band (≤0.015)")
    ax3.axhline(0.015, color=OI_GREEN, linestyle="--", linewidth=1.2)
    for b, (_, v, _) in zip(ebars, ece_items):
        label_y = max(v, 0.015) + 0.008 if v <= 0.02 else v + 0.006
        ax3.text(
            b.get_x() + b.get_width() / 2.0,
            label_y,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=OI_CHARCOAL,
        )
    ax3.set_xticks(ex)
    ax3.set_xticklabels([lbl for lbl, _, _ in ece_items], fontsize=8.3)
    ax3.set_ylim(0, max(v for _, v, _ in ece_items) * 1.18)
    ax3.set_ylabel("ECE (15-bin)")
    ax3.set_title("1c. Offline Calibration (ECE)\n(labeled M4/M6 splits; no bin CI in JSON)", fontsize=10.0, fontweight="bold")
    _clean_ax(ax3, grid_axis="y")
    ax3.legend(fontsize=7.6, loc="upper right", frameon=False)

    fig.tight_layout(rect=[0, 0.06, 1, 1])
    out = dest / "fig1_m7_model_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_fig2(dest: pathlib.Path, s1: dict[str, Any], s2: dict[str, Any], m7: dict[str, Any]) -> pathlib.Path:
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    fig.patch.set_facecolor("white")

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

    ax.axhspan(0.90, 1.04, color=OI_GREEN, alpha=0.08, label="Target band (≥ 90%)")
    ax.axhline(0.90, color=OI_CHARCOAL, linestyle="--", linewidth=1.1)

    ax.plot(xs, mond_c0, color=OI_GREEN, linestyle=":", marker="^", markersize=8, linewidth=2.2, label="Mondrian Good (Y=0)")
    ax.plot(xs, mond_c1, color=OI_BLUE, linestyle="-", marker="o", markersize=8, linewidth=2.5, label="Mondrian Fraud (Y=1)")
    ax.plot(xs, marg_c1, color=OI_VERMILION, linestyle="--", marker="s", markersize=7.5, linewidth=2.2, label="Marginal Fraud (Y=1, collapsed)")

    for i in range(len(splits)):
        ax.text(xs[i], mond_c0[i] + 0.028, f"{mond_c0[i]:.1%}", ha="center", va="bottom", fontsize=8.3, color="#065F46", fontweight="bold")
        dy_c1 = -0.055 if i < 2 else -0.065
        ax.text(xs[i], mond_c1[i] + dy_c1, f"{mond_c1[i]:.1%}", ha="center", va="top", fontsize=8.6, color=OI_BLUE, fontweight="bold")
        ax.text(xs[i], marg_c1[i] + 0.032, f"{marg_c1[i]:.1%}", ha="center", va="bottom", fontsize=8.5, color=OI_VERMILION, fontweight="bold")

    ax.annotate(
        "Prior shift (1.10% → 1.47%)\n−2.6pp without refit",
        xy=(2, mond_c1[2]),
        xytext=(1.38, 0.62),
        arrowprops={"arrowstyle": "->", "color": OI_BLUE, "lw": 1.0},
        fontsize=7.8,
        color=OI_BLUE,
        ha="center",
    )

    ax.set_xticks(xs)
    ax.set_xticklabels(splits, fontsize=9.5)
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(-0.04, 1.07)
    ax.set_ylabel("Empirical Coverage")
    ax.set_title("Mondrian vs Marginal Split Conformal Coverage\n(Okabe-Ito color + linestyle/marker dual encoding)", fontsize=11, fontweight="bold")
    _clean_ax(ax, grid_axis="y")
    ax.legend(fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)

    fig.tight_layout(rect=[0, 0.08, 1, 1])
    out = dest / "fig2_mondrian_vs_marginal.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_fig3(dest: pathlib.Path, m7: dict[str, Any]) -> pathlib.Path:
    fig = plt.figure(figsize=(14.0, 4.7))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.35], wspace=0.34)
    ax_app = fig.add_subplot(gs[0, 0])
    ax_frd = fig.add_subplot(gs[0, 1])
    ax_mat = fig.add_subplot(gs[0, 2])

    tier_defs = [
        ("approve", "Auto Approve", OI_GREEN),
        ("step_up_cap", "Step-Up KYC", OI_BLUE),
        ("manual_review", "Manual Review", OI_ORANGE),
        ("reject", "Hard Reject", OI_VERMILION),
    ]
    tiers_data = m7["funnel_and_friction_m7"]["tiers"]
    # Plot top-to-bottom: approve at top
    y = np.arange(len(tier_defs))[::-1]
    names = [lbl for _, lbl, _ in tier_defs]
    colors = [col for _, _, col in tier_defs]
    app_shares = [tiers_data[k]["share"] * 100.0 for k, _, _ in tier_defs]
    cap_shares = [tiers_data[k]["fraud_capture_share"] * 100.0 for k, _, _ in tier_defs]
    base_fr = float(m7.get("fraud_rate_m7", 0.014746))
    lifts = [(tiers_data[k]["fraud_rate"] / base_fr) if base_fr > 0 else 0.0 for k, _, _ in tier_defs]

    b_app = ax_app.barh(y, app_shares, color=colors, height=0.60)
    for bar, val in zip(b_app, app_shares):
        ax_app.text(val + 1.5, bar.get_y() + bar.get_height() / 2.0, f"{val:.2f}%", va="center", ha="left", fontsize=8.5, color=OI_CHARCOAL, fontweight="bold")
    ax_app.set_yticks(y)
    ax_app.set_yticklabels(names, fontsize=9.2, fontweight="bold")
    ax_app.set_xlim(0, 95)
    ax_app.set_xlabel("Application Share (%)")
    ax_app.set_title("3a-L. Volume Share\n(n=96,843 M7 apps)", fontsize=10.3, fontweight="bold")
    _clean_ax(ax_app, grid_axis="x")

    b_frd = ax_frd.barh(y, cap_shares, color=colors, height=0.60)
    for bar, val, lift in zip(b_frd, cap_shares, lifts):
        ax_frd.text(val + 1.4, bar.get_y() + bar.get_height() / 2.0, f"{val:.1f}% ({lift:.1f}×)", va="center", ha="left", fontsize=8.2, color=OI_CHARCOAL, fontweight="bold")
    ax_frd.set_yticks(y)
    ax_frd.set_yticklabels([""] * len(names))
    ax_frd.set_xlim(0, 82)
    ax_frd.set_xlabel("Fraud Capture Share (%) & Lift")
    ax_frd.set_title("3a-R. Fraud Capture & Lift\n(step_up_cap ≠ human queue)", fontsize=10.3, fontweight="bold")
    _clean_ax(ax_frd, grid_axis="x")

    # Fig 3b: 3x3 friction sensitivity matrix with dynamic WCAG text color
    grid = m7["funnel_and_friction_m7"]["friction_matrix_3x3"]
    drops = sorted({c["good_dropoff"] for c in grid})
    dets = sorted({c["fraud_kyc_deterrence"] for c in grid})
    mat_prev = np.zeros((len(drops), len(dets)))
    mat_slip = np.zeros((len(drops), len(dets)))
    for c in grid:
        i = drops.index(c["good_dropoff"])
        j = dets.index(c["fraud_kyc_deterrence"])
        mat_prev[i, j] = c["fraud_prevented_rate"] * 100.0
        mat_slip[i, j] = c["net_slip_fraud_rate"] * 100.0

    cmap = plt.get_cmap("YlGn")
    norm = mcolors.Normalize(vmin=25.0, vmax=75.0)
    im = ax_mat.imshow(mat_prev, cmap=cmap, norm=norm, aspect="auto")
    ax_mat.set_xticks(range(len(dets)))
    ax_mat.set_xticklabels([f"{round(d * 100)}%" for d in dets], fontsize=9)
    ax_mat.set_yticks(range(len(drops)))
    ax_mat.set_yticklabels([f"{round(d * 100)}%" for d in drops], fontsize=9)
    ax_mat.set_xlabel("Fraud KYC Deterrence Rate")
    ax_mat.set_ylabel("Good Applicant Drop-off Rate")
    ax_mat.set_title("3b. M7 3×3 Friction Matrix\n(Fraud Prevented % / Slip Fraud %)", fontsize=10.3, fontweight="bold")
    for i in range(len(drops)):
        for j in range(len(dets)):
            rgb = cmap(norm(mat_prev[i, j]))[:3]
            fg = _text_color_for_rgb(rgb)
            ax_mat.text(
                j,
                i,
                f"{mat_prev[i, j]:.1f}%\n(slip {mat_slip[i, j]:.2f}%)",
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold" if (i == 1 and j == 1) else "normal",
                color=fg,
            )
    # Highlight baseline operating assumption cell (20% drop-off, 30% deterrence)
    if 0.2 in drops and 0.3 in dets:
        ri = drops.index(0.2)
        cj = dets.index(0.3)
        rect = plt.Rectangle((cj - 0.48, ri - 0.48), 0.96, 0.96, fill=False, edgecolor="#0F172A", linewidth=2.4)
        ax_mat.add_patch(rect)
    cbar = fig.colorbar(im, ax=ax_mat, fraction=0.048, pad=0.04)
    cbar.set_label("Fraud Prevented (%)", fontsize=8.5)

    fig.subplots_adjust(left=0.10, right=0.95, top=0.86, bottom=0.16)
    out = dest / "fig3_m7_funnel_and_friction.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_fig4(dest: pathlib.Path, s2: dict[str, Any], m7: dict[str, Any]) -> pathlib.Path:
    fig = plt.figure(figsize=(12.2, 5.2))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.18, 1.0], height_ratios=[1.0, 1.0], hspace=0.48, wspace=0.28)
    ax_fair = fig.add_subplot(gs[:, 0])
    ax_psi = fig.add_subplot(gs[0, 1])
    ax_dom = fig.add_subplot(gs[1, 1])

    # Fig 4a: Paired dumbbell chart (with_age vs no_age) + Policy rev+rej reference
    fm = m7["fairness_m7"]
    champ_with = float(fm["champion_with_age_at_5pct_fpr"]["fpr_ratio_50plus_over_under50"])
    champ_no = float(fm["champion_no_age_at_5pct_fpr"]["fpr_ratio_50plus_over_under50"])
    chall_with = float(fm["challenger_with_age_at_5pct_fpr"]["fpr_ratio_50plus_over_under50"])
    chall_no = float(fm["challenger_no_age_at_5pct_fpr"]["fpr_ratio_50plus_over_under50"])
    pol_rr = float(fm["challenger_no_age_policy_rev_or_rej"]["fpr_ratio_50plus_over_under50"])

    rows = [
        ("Policy\n(rev+rej, no_age)", None, pol_rr),
        ("Challenger\n(Mono LGBM)", chall_with, chall_no),
        ("Champion\n(PDO LR)", champ_with, champ_no),
    ]
    ys = np.arange(len(rows))
    ax_fair.axvspan(0.80, 1.25, color=OI_GREEN, alpha=0.14, label="Fairness band [0.80, 1.25]")
    ax_fair.axvline(1.00, color=OI_GREEN, linestyle=":", linewidth=1.2, label="Zero disparity (1.00)")
    ax_fair.axvline(1.25, color=OI_VERMILION, linestyle="--", linewidth=1.3, label="P2 Gate (≤ 1.25)")

    for i, (_, v_with, v_no) in enumerate(rows):
        if v_with is not None:
            ax_fair.plot([v_no, v_with], [ys[i], ys[i]], color="#94A3B8", linewidth=2.6, zorder=2)
            ax_fair.scatter([v_with], [ys[i]], s=110, color=OI_VERMILION, marker="s", zorder=4, label="with_age" if i == 1 else None)
            ax_fair.text(v_with, ys[i] + 0.16, f"{v_with:.2f}", ha="center", va="bottom", fontsize=8.4, color=OI_VERMILION, fontweight="bold")
        ax_fair.scatter([v_no], [ys[i]], s=115, color=OI_BLUE, marker="o", zorder=4, label="no_age" if i == 1 else None)
        ax_fair.text(v_no, ys[i] - 0.17, f"{v_no:.2f}", ha="center", va="top", fontsize=8.4, color=OI_BLUE, fontweight="bold")

    ax_fair.set_yticks(ys)
    ax_fair.set_yticklabels([r[0] for r in rows], fontsize=9.2, fontweight="bold")
    ax_fair.set_xlim(0.60, 3.65)
    ax_fair.set_ylim(-0.6, 2.65)
    ax_fair.set_xlabel("FPR(age ≥ 50) / FPR(age < 50)")
    ax_fair.set_title("4a. M7 Fairness Audit (Protected: customer_age)\nAll >1.25 due to 3.04× baseline fraud rate (M0–M3)", fontsize=10.2, fontweight="bold")
    _clean_ax(ax_fair, grid_axis="x")
    ax_fair.legend(fontsize=7.6, loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, frameon=False)

    # Fig 4b-Top: Score PSI independent track [0, 0.30]
    psi_labels = ["M6 vs M0–M3", "M7 vs M0–M3"]
    psi_vals = [
        float(s2["drift_m6_vs_m0_m3"]["score_psi"]),
        float(m7["drift_m7_vs_m0_m3"]["score_psi"]),
    ]
    px = np.arange(len(psi_labels))
    ax_psi.axhspan(0.0, 0.10, color=OI_GREEN, alpha=0.10)
    ax_psi.axhspan(0.10, 0.20, color=OI_ORANGE, alpha=0.12)
    ax_psi.axhspan(0.20, 0.30, color=OI_VERMILION, alpha=0.10)
    ax_psi.axhline(0.10, color=OI_ORANGE, linestyle=":", linewidth=1.0)
    ax_psi.axhline(0.20, color=OI_VERMILION, linestyle="--", linewidth=1.2, label="PSI warn (0.20)")
    pbars = ax_psi.bar(px, psi_vals, width=0.45, color=[OI_BLUE, OI_SKY], zorder=3)
    for b, v in zip(pbars, psi_vals):
        ax_psi.text(b.get_x() + b.get_width() / 2.0, v + 0.012, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=OI_CHARCOAL)
    ax_psi.set_xticks(px)
    ax_psi.set_xticklabels(psi_labels, fontsize=9)
    ax_psi.set_ylim(0, 0.30)
    ax_psi.set_ylabel("Score PSI")
    ax_psi.set_title("4b-Top. Score PSI (independent axis: 0–0.30)", fontsize=10.0, fontweight="bold")
    _clean_ax(ax_psi, grid_axis="y")
    ax_psi.legend(fontsize=7.6, loc="upper right", frameon=False)

    # Fig 4b-Bottom: Domain Classifier AUROC independent track [0.50, 1.04]
    dom_vals = [
        float(s2["drift_m6_vs_m0_m3"]["domain_classifier_auroc"]),
        float(m7["drift_m7_vs_m0_m3"]["domain_classifier_auroc"]),
    ]
    ax_dom.axhspan(0.50, 0.65, color=OI_GREEN, alpha=0.10)
    ax_dom.axhspan(0.65, 1.05, color=OI_VERMILION, alpha=0.08)
    ax_dom.axhline(0.50, color=OI_SLATE, linestyle=":", linewidth=1.0, label="No-drift (0.50)")
    ax_dom.axhline(0.65, color=OI_VERMILION, linestyle="--", linewidth=1.2, label="AUROC warn (0.65)")
    dbars = ax_dom.bar(px, dom_vals, width=0.45, color=[OI_ORANGE, OI_VERMILION], zorder=3)
    for b, v in zip(dbars, dom_vals):
        ax_dom.text(b.get_x() + b.get_width() / 2.0, min(v + 0.015, 0.995), f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=OI_CHARCOAL)
    ax_dom.set_xticks(px)
    ax_dom.set_xticklabels(psi_labels, fontsize=9)
    ax_dom.set_ylim(0.46, 1.09)
    ax_dom.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_dom.set_ylabel("Domain AUROC")
    ax_dom.set_title("4b-Bottom. Domain AUROC (independent axis: 0.50–1.00)", fontsize=10.0, fontweight="bold")
    _clean_ax(ax_dom, grid_axis="y")
    ax_dom.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False)

    fig.subplots_adjust(left=0.12, right=0.97, top=0.88, bottom=0.19)
    out = dest / "fig4_fairness_and_drift.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_all_charts(out_dir: pathlib.Path | None = None) -> list[pathlib.Path]:
    dest = out_dir or (REPO_ROOT / "reports")
    dest.mkdir(parents=True, exist_ok=True)
    s1 = _load("stage1_training_report.json")
    s2 = _load("stage2_eval_report.json")
    m7 = _load("m7_blind_test_result.json")
    cf_path = REPO_ROOT / "reports" / "label_lag_counterfactual.json"
    if not cf_path.exists():
        cf_path = dest / "label_lag_counterfactual.json"
    cf = json.loads(cf_path.read_text(encoding="utf-8")) if cf_path.exists() else None

    plt.rcParams.update({
        "figure.dpi": 150,
        "font.size": 9.5,
        "font.family": "DejaVu Sans",
    })
    return [
        _plot_fig1(dest, s1, s2, m7, cf),
        _plot_fig2(dest, s1, s2, m7),
        _plot_fig3(dest, m7),
        _plot_fig4(dest, s2, m7),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    args = ap.parse_args()
    outs = generate_all_charts(out_dir=args.out_dir)
    for p in outs:
        print(f"CHART_OK {p} ({p.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
