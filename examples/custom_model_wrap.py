"""25-line drop-in example: wrap ANY sklearn/XGBoost/LightGBM probabilities in RiskGuard."""
from __future__ import annotations

import numpy as np

from riskguard.governance.shadow_pnl import UnitEconomics, compute_shadow_pnl
from riskguard.modeling.dollar_crc import evaluate_dollar_crc, fit_dollar_crc_threshold
from riskguard.modeling.mondrian_cp import (
    evaluate_conformal_coverage,
    fit_mondrian_quantiles,
    mondrian_predict_sets_batch,
)

rng = np.random.default_rng(0)
y_cal, y_test = rng.binomial(1, 0.08, 1200), rng.binomial(1, 0.08, 600)
p_cal = np.clip(y_cal * 0.45 + rng.beta(1.5, 8.0, 1200), 0.0, 1.0)
p_test = np.clip(y_test * 0.45 + rng.beta(1.5, 8.0, 600), 0.0, 1.0)
amt_cal, amt_test = rng.uniform(50, 1500, 1200), rng.uniform(50, 1500, 600)

mq = fit_mondrian_quantiles(y_cal, p_cal, alpha_0=0.05, alpha_1=0.10, min_positives=20)
cov = evaluate_conformal_coverage(y_test, mondrian_predict_sets_batch(p_test, mq.q0, mq.q1))
crc = fit_dollar_crc_threshold(y_cal, p_cal, amt_cal, budget_alpha=0.15, min_positives=20)
crc_ev = evaluate_dollar_crc(y_test, p_test, amt_test, crc)
thr_lo = float(crc.tau_auto_approve)
thr_hi = min(0.99, max(thr_lo * 2.0, float(mq.q0)))
acts = np.where(p_test >= thr_hi, "reject", np.where(p_test >= thr_lo, "manual_review", "approve"))
pnl = compute_shadow_pnl(y_test, acts, amounts=amt_test, econ=UnitEconomics())
print({"mondrian_c1": round(cov["class1_coverage"], 4), "crc": crc_ev["status"], "tau_crc": round(thr_lo, 4), "net_saved": pnl["riskguard_tiered"]["net_savings_vs_approve_all"]})
