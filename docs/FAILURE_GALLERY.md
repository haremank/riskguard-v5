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
