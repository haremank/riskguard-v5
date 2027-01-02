# Case Study: Why We Cut LLMs From Our Fraud Hot Path (And Kept the Receipts)

> Every benchmark number in this essay comes directly from archived, reproducible JSON reports inside this repository. Where an experiment failed, leaked, or hit a statistical wall, we report the failure verbatim instead of hiding it.

## 1. The Hype vs. Our Controlled Live-LLM Experiment

In 2026–2027, almost every fintech risk pitch deck promises "AI Agents that autonomously triage and approve borderline fraud cases." We tested that claim on **Feedzai Bank Account Fraud (BAF) `M7`** (`n = 96,843`, fraud rate `1.4746%`) using a strictly isolated, stratified 100-case evaluation (`reports/v22_m7_ab_benchmark_live.json`, model: `wb/deepseek-v4.1-flash`, 45 live OpenAI-compatible calls, `0` errors, `15,242` tokens):

| Policy / Arm | Accuracy | Latency (`p50` / `p95`) | Borderline Frauds Held (`n=4`) | Good Accounts Vetoed (`n=46`) |
| --- | :---: | :---: | :---: | :---: |
| **Arm A** (Deterministic GBDT + Mondrian CP + Rules) | **`0.80`** | **`0.31 ms` / `0.56 ms`** | Baseline | Baseline |
| **Arm B** (Gray-Zone Loop + Live LLM Skeptic) | `0.79` | `10.46 ms` / **`1,532.60 ms`** | `0 / 4` (`0.0%` recall) | **`33 / 46`** (`71.74%` FPR) |

At every cost ratio (`10:1 / 20:1 / 50:1`), the raw LLM Skeptic scored **worse normalized cost (`1.46 / 2.26 / 4.66`)** than *both* trivial baselines (`always_hold: 0.92`, `always_approve: 0.80 / 1.60 / 4.00`; exact left-tail hypergeometric `p = 0.0103`).

> **Statistical caveat**: `n = 4` borderline frauds is far too small to claim *every* frontier model fails forever on tabular fraud. However, **`71.74%` false-positive veto rate (`33/46` good accounts)** plus a **`~5,000×` tail latency jump (`0.31 ms → 1,532.60 ms`)** is already decisive engineering proof that raw numeric hot-path voting should not go to an LLM.

**Decision**: Remove LLMs from numeric accept/reject/relaxation voting completely. Keep the **in-process decision kernel** strictly `0-LLM` (`p50 = 0.31 ms`, offline–online parity max probability delta `4.99e-11`), while the full FastAPI + SQLite WAL HTTP gateway measures `p50 = 12.88 ms / p95 = 19.65 ms / p99 = 24.75 ms` (`reports/m7_blind_test_result.json`).

## 2. Catching Our Own "Too Good to Be True" Multimodal Result

Next, we asked: *does an LLM actually help when it gets unstructured text that the tabular model never sees?* In our 2×2 benchmark (`reports/v23_multimodal_2x2_m7.json`, `n = 200`, `400` live calls):

- **Arm 0** (tabular only): `ROC-AUC = 0.7303`, `PR-AUC = 0.4791`, `cost@20:1 = 2.775`
- **Arm 1** (tabular + LLM): `ROC-AUC = 0.7109` (`-0.0194` — reproduced negative control!)
- **Arm 2** (tabular + text + bounded `log_odds_delta ∈ [-1.5, 1.5]` LLM): `ROC-AUC = 0.8475`, `PR-AUC = 0.7089`, `cost@20:1 = 2.360` (`2/200` schema violations caught fail-closed to `delta = 0`)
- **Arm 3** (cheap supervised 5-fold `TF-IDF + LogisticRegression` baseline): **`ROC-AUC = 1.0000`, `PR-AUC = 1.0000`**

Putting a dumb linear NLP baseline next to the LLM immediately saved us from fooling ourselves: our semi-synthetic appeal templates were linearly separable by surface vocabulary. **Lesson**: never claim LLM lift over unstructured risk notes without real, de-identified production text *and* a cheap classical NLP baseline.

## 3. When Textbook Math Breaks Under Real Covariate Shift

On BAF `M7`, the naive score PSI stayed calm at `0.0543` (green zone `< 0.10`), yet the **domain classifier AUROC exploded to `0.9818`** and fraud prevalence jumped `1.53×` (`0.965% → 1.475%`).

We tested two textbook label-shift prevalence estimators to fix the `-46.67%` naive CBPE underestimation (`reports/v23_mlls_cbpe_audit.json`):
- **Saerens MLLS EM**: collapsed to `1e-6` (`-99.99%` error)
- **Lipton BBSE**: collapsed to `1e-6` (`-99.99%` error)

Why? Strong covariate shift (`P_t(x|y) ≠ P_s(x|y)`) pushed mean calibrated probabilities from `0.998 × y_mean` (`M4`) down to `0.533 × y_mean` (`M7`), breaking the label-shift assumption. While clipped density-ratio weighting (`clip = [0.2, 5.0]`) briefly produced an apparent `89.99%` minority coverage, **v7.2's pre-clip `raw_ess_ratio < 0.05` hard guard** detected `raw_ess_ratio = 0.0148` and automatically fell back to **`CONSERVATIVE_SAFE_MODE`** (unweighted `87.32%`, Delayed-ACI `87.89%`) — refusing to let clipping mask extreme covariate shift (`reports/v23_adaptive_cp_m7.json`).

## 4. From Count-Based Coverage to Dollar-Budget Control (Honest Limits Included)

Fraud teams don't lose *counts* — they lose *dollars*, and rejected transactions never produce chargeback labels (right-censoring). In `reports/v7_upgrades_benchmarks.json`:

- **IEEE-CIS `OOT M5`** (`$470,269` fraud exposure, `2,730` right-censored frauds):
  - Static `Dollar-CRC` at `α = 0.10` / `0.20` **exceeded budget** (`13.52%` / `22.45%` leaked, `status = BUDGET_EXCEEDED`).
  - **`Censored Delayed-ACI`** (`α = 0.15`, Poisson chargeback lag) tightened `alpha_t → 0.12875`, auto-approved **`68.05%`**, and kept true dollar leakage at **`11.98% ≤ 15%`** (`status = OK`).
- **ULB Credit Card** (`cal_n_pos = 24`, `blind_oot_n_pos = 12`):
  - Both static `α = 0.10` and `Delayed-ACI` degenerated to **`0.0%` auto-approve** — which v7.1 now honestly flags as **`UNDERPOWERED` / `DEGENERATE_ALL_REJECT`** instead of celebrating "0% leakage".

## 5. Three Rules We Shipped Into RiskGuard

1. **Zero LLMs on the numeric hot path**; deterministic Fail-Closed `Verifier` on any unstructured assistant output.
2. **Every control report prints failure modes alongside wins** (`raw_ess_warning`, `DEGENERATE_ALL_REJECT`, `UNDERPOWERED`, `NOT_APPLICABLE` on non-temporal datasets like GMSC).
3. **One rule semantics everywhere** — `GoRules ZenEngine` and `decision_core.evaluate_hard_rules()` share topological DAG ordering, TTL expiry, canary routing-key fail-closed bucketing, and shadow isolation, verified by differential parity tests.

Try the zero-data loop yourself in under 10 seconds:

```bash
pip install -e ".[demo]"
riskguard demo --out-dir ./demo_out
```
