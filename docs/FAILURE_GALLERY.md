# Failure Gallery — Real Post-Mortems & Rejected Experiments

> Keeping real failures visible is the difference between an engineering project and a demo. Every item below happened during development and drove a permanent regression test or gate.

## 1. Runaway Rule Candidate (`CAND_ACFD9A9C`, `ΔFPR = +26.52%`)
- **Symptom**: Offline decision-tree rule mining surfaced a candidate rule that spiked false positives by `+26.52%` on the sandbox month.
- **Root Cause**: `eval_harness.py`'s `existing_masks_m6` omitted one enabled rule (`RC_RULE_DEVICE_MULTI_EMAIL`), and `rule_proposer.py` had no marginal `ΔFPR` cap before inserting candidates.
- **Fix & Gate**:
  - Updated `eval_harness.py` to build masks across **all** enabled rules dynamically.
  - Added `max_delta_fpr=0.015` and `min_lift=1.5` pruning in `rule_proposer.py`, and stopped writing fake `tool_calls_json` for the offline `sklearn` miner.

## 2. Fairness Red Light After Dropping Protected Feature (`FPR_Ratio = 2.3250`)
- **Symptom**: Removing `customer_age` cut `FPR_Ratio (50+ / <50)` from `3.1991` to `2.3250` (`-27.3%`), yet still exceeded the `1.25` P2 threshold.
- **Root Cause**: The `50+` cohort in Feedzai BAF carries a `3.04×` higher base fraud rate, so feature exclusion alone cannot equalize false positive rates under a single global threshold.
- **Decision**: Logged honestly as a P2 governance warning in `RISK_COMMITTEE_MEMO.md` rather than tuning thresholds on blind month `M7`.

## 3. Data Leakage Catch in Benchmark Design (`SP-01`)
- **Symptom**: An early plan draft used `M6` both for cost-ratio/threshold tuning (`M4–M6`) and as the 100-case blind test set.
- **Fix & Gate**: Rebuilt `riskguard.governance.ab_eval_m7` with strict temporal isolation (`M0–M3` train → `M4–M5` cost grid & `FPR<=5%` tuning → `M6` dev debug only → frozen SHA one-shot `M7` blind test with IPW weights and exact binomial McNemar).

## 4. Security Self-Audit Catches Before Open-Sourcing
- **Issues Found**:
  1. `zen_rules.py` interpolated YAML rule keys without regex whitelisting and escaped `'` without escaping `\`.
  2. `auth.py` defaulted `RISKGUARD_AUTH_REQUIRED="false"` and granted `ROLE_OFFICER` on bypass, with no `exp`/`jti` enforcement.
  3. `rule_guards.py` only redacted top-level PII keys instead of recursing with depth/cycle guards.
- **Fix & Gate**: All three patched with fail-closed defaults, locked algorithms, SQLite `jti` blacklist, `mode=ro` read-only URI connections, and dedicated unit tests in `tests/test_v22_security_hardening.py` (all 46+ tests pass with `RISKGUARD_AUTH_REQUIRED=true`).

## 5. Pure Tabular Features vs LLM Recall (`McNemar p = 1.0`, Mock & Live Verified)
- **Mock baseline (`reports/v22_m7_ab_benchmark.json`)**: On the 100-case stratified `M7` benchmark (`--llm-mode mock`), the deterministic linear gateway and the gray-zone investigation loop tied on raw detection accuracy (`0.8000`, Wilson 95% CI `[0.7112, 0.8666]`, IPW weighted `0.9959`, discordant pairs `b=0, c=0`, exact `p=1.0`).
- **Live-LLM empirical falsification (`reports/v22_m7_ab_benchmark_live.json`)**: Running `wb/deepseek-v4.1-flash` (`45` live calls, `0` errors, `15,242` tokens, `p50=1,054.91ms / p95=1,858.98ms`) on the `50` borderline relaxation proposals (`step_up_cap + manual_review`, `4` frauds / `46` goods) yielded:
  - **Arm A (deterministic gateway)** `0.8000` (`p50=0.306ms`) vs **Arm B (gray-zone + live Skeptic)** `0.7900` (`p95=1,532.599ms`, McNemar `b=1, c=0, p=1.0`, `held_fraud=0`).
  - **Raw LLM Skeptic cost-ratio comparison**: `TP=0, FP=33, FN=4, TN=13` (`Recall=0.0%, FPR=71.74%`), normalized cost `10:1=1.46 / 20:1=2.26 / 50:1=4.66` — **strictly worse than BOTH** `always_hold` (`0.92 / 0.92 / 0.92`) and `always_approve` (`0.80 / 1.60 / 4.00`).
- **Decision**: Cut LLMs from numeric accept/reject/relaxation voting on pure tabular BAF features. Keep the decision hot path strictly `0-LLM` (calibrated GBDT + Mondrian CP + Bayes cost-ratio thresholds) and reserve LLMs strictly for unstructured evidence synthesis and analyst-facing explanations.

## 6. Pure Label-Shift Estimators Collapse Under BAF Covariate Drift (`MLLS / BBSE -> 1e-6`)
- **Symptom**: Running Saerens `MLLS EM` and Lipton `BBSE` to correct naive CBPE's `-46.67%` `M7` fraud-prior underestimation (`0.007864` vs `0.014746`) caused both estimators to collapse to `1e-6` (`-99.99%`).
- **Root Cause**: `M7` violates pure label shift `P_t(x|y)=P_s(x|y)` (`domain_auroc(M5 vs M7) = 0.9815`). After Platt calibration on `M4` (`p_mean/y_mean = 0.998`), mean predicted probability plunged to `0.533 × y_mean` on `M7`, pushing target positive rate `mu_t=0.0196` below source `fpr_s=0.0281` and collapsing both EM and BBSE.
- **Fix & Decision**: Clipped density-ratio weighting (`clip=[0.2, 5.0]`) initially appeared to recover `M7` minority (`Y=1`) coverage from `87.40% → 89.99%` (clipped `ESS=0.2325`). Starting in `v7.2`, the **pre-clip `raw_ess_ratio < 0.05` hard guard** catches `raw_ess_ratio=0.0148` and triggers **`CONSERVATIVE_SAFE_MODE`** (unweighted fallback `87.32%`, Delayed-ACI `87.89%`), refusing to let clipping mask severe covariate shift ([ADR-005](adr/ADR-005-label-shift-vs-covariate-cp-and-ecoa-lda.md)).

## 7. Synthetic-Template Leakage Diagnostic in 2×2 Multimodal Benchmark (`Arm 3 TF-IDF = 1.0`)
- **Symptom**: On the `n=200` (`50` fraud / `150` good) 2×2 benchmark, `Arm 2` (zero-shot bounded `log_odds_delta` Live-LLM) cleanly lifted `ROC-AUC` from `0.7303 → 0.8475` (`PR-AUC 0.4791 → 0.7089`) while `Arm 1` (tabular-only Live-LLM) degraded to `0.7109`. However, `Arm 3` (supervised 5-fold `TF-IDF + LR`) achieved **`ROC=1.0, PR=1.0`**.
- **Root Cause**: Controlled semi-synthetic appeal/KYC templates share distinct surface vocabulary per class, letting supervised n-grams memorize them trivially.
- **Takeaway**: Always run a cheap non-LLM text baseline alongside multimodal LLM evals; never claim superiority over classical NLP until tested on real, de-identified appeal corpora. Also note `TriageEvidenceVerdict` caught and fail-closed `2/200` (`1%`) malformed LLM outputs in `Arm 2`.
