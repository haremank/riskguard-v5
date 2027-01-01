# ADR-005: Covariate-Shift Weighted Conformal Prediction over Label-Shift Estimators, and ECOA-Compliant Fairness Remediation

- **Status**: Accepted (`2027-01-01`)
- **Context**: Post-blind `M7` diagnostics (`n=96,843`, `fraud=1,428`) surfaced three statistical governance findings:
  1. Naive CBPE underestimated `M7` fraud prior by `-46.67%` (`0.007864` vs `0.014746`) and overstated precision error by `8.54 pp`.
  2. Fixed `M5` Mondrian CP minority coverage slipped from `90.08%` (`M5`) to `87.40%` (`M7`), while `domain_auroc(M5 vs M7) = 0.9815`.
  3. Removing `customer_age` lowered `FPR_Ratio (50+ / <50)` from `3.1991` to `2.3250` (`-27.3%`), still above the `1.25` P2 band.
- **Decision**:
  1. **Reject pure label-shift estimators (Saerens MLLS EM & Lipton BBSE) for production CBPE correction on BAF `M7`.** Empirical test (`reports/v23_mlls_cbpe_audit.json`) proved both collapse to `1e-6` (`-99.99%`) because `M7` exhibits strong covariate shift (`P_t(x|y) != P_s(x|y)`), driving `mean(p_chall)` down from `0.011354` (`M4`, ratio `0.998`) to `0.007864` (`M7`, ratio `0.533`).
  2. **Adopt clipped density-ratio `WeightedMondrianCP` (`clip=[0.2, 5.0]`, `ESS >= 0.20` guardrail)** alongside damped `Delayed-ACI` (`gamma=0.02`, mature-label lag only) as the drift-monitoring overlay (`reports/v23_adaptive_cp_m7.json`).
  3. **Forbid explicit `customer_age >= 50` group-specific thresholds in production** (US `ECOA / Regulation B`, `12 CFR 1002` disparate treatment prohibition). Hardt Equalized Odds thresholds are retained strictly as a theoretical Pareto diagnostic bound; production relies on single-threshold LDA evaluation + low-friction `step_up_cap`.
- **Measured Evidence**:
  - `WeightedMondrianCP` (`clipped_ess_ratio = 0.2325 >= 0.20`): `M7` minority (`Y=1`) coverage recovered **`87.40% → 89.99%`** (`gray_zone_rate: 22.50% → 28.03%`, `EMPTY=0.0%`). Damped `Delayed-ACI`: `87.89%` (`gray_zone_rate: 23.69%`).
  - Hardt diagnostic bound on `M7`: reaching `FPR_Ratio <= 1.25` (actual `1.1691`) costs `-0.70 pp` overall recall (`698 → 688` frauds caught at `~3.6%` FPR).
  - Single-threshold LDA proxy pruning (`reports/v23_fairness_pareto_m7.json`): dropping top-2 age-proxy features (`date_of_birth_distinct_emails_4w`, `phone_home_valid`) loses `-0.0057` ROC-AUC / `-0.0228` PR-AUC while `FPR_Ratio` only moves `2.5054 → 2.3610` (`pass=False`); dropping top-4 loses `-0.0095` ROC-AUC / `-0.0271` PR-AUC (`FPR_Ratio=2.4627`). Per Chouldechova (2017), unequal base rates (`3.04×` higher fraud rate in `50+`) prevent single-threshold calibration + FPR parity simultaneously; low-friction `step_up_cap` remains the compliant operational mitigation.
  - Semi-synthetic Doubly Robust OPE (`reports/v23_dr_ope_semisynthetic.json`, `data_regime=semi_synthetic_logged_propensity`, 20 MC trials, imperfect analyst `TPR=0.82, FPR=0.06`): `DR-OPE` mean abs bias `0.00724` (**`0.924% < 1%`** relative to oracle `0.78349`) vs `IPS` `0.01312` (`se_reduction=1.58%`).
- **Consequences**: Keep monitoring `Domain AUROC` and `ESS` alongside `WeightedMondrianCP`; never advertise MLLS/BBSE as fixing covariate-shifted CBPE without mature labels; never deploy demographic thresholds or claim real causal uplift from semi-synthetic OPE.
