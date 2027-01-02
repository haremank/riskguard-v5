# Community Launch Kit (Show HN / Reddit / LinkedIn)

## Show HN Draft

- **Title**: `Show HN: RiskGuard – Why we cut LLMs from our fraud hot path (71.7% FPR) and built conformal dollar-budget control`
- **Body**:
  > Every fintech risk demo right now puts an LLM in the fraud approval loop. We ran a controlled A/B on Feedzai BAF `M7` (`n=96,843`, 45 live calls to `wb/deepseek-v4.1-flash`) and kept the receipts:
  > - Raw LLM Skeptic vetoed **33/46 good accounts** (`71.74%` FPR), held **0/4** borderline frauds, and pushed `p95` latency from `0.56 ms` to `1,532.60 ms`.
  > - Then we tested multimodal text + LLM (`2x2`): a dumb supervised `TF-IDF + LR` baseline hit `ROC=1.0000`, immediately catching template leakage before we claimed LLM lift.
  > - Textbook label-shift estimators (`MLLS EM`, `BBSE`) also collapsed `-99.99%` under `M7` covariate shift (`Domain AUROC=0.9818`, `raw_ess_ratio=0.0148`).
  >
  > So we built **RiskGuard** (MIT): a slim, zero-leakage governance & conformal exposure harness (`GoRules ZenEngine` parity, `Dollar-CRC` + right-censored `Delayed-ACI`, immutable `outcome_events` ledger, `Shadow P&L` with 95% Bootstrap CI, and fail-closed `Verifier`).
  >
  > Try it in 60 seconds with zero Kaggle downloads:
  > `pip install -e ".[demo]" && riskguard demo --out-dir ./demo_out`
  >
  > Case study: `docs/CASE_STUDY_WHY_WE_CUT_LLMS.md` · Failure gallery: `docs/FAILURE_GALLERY.md`

## Pre-Written Candid FAQ (Reply Ready)

1. **"Wait, `n=4` frauds is tiny!"** — Totally fair! We say that upfront in the case study. We're not claiming no frontier model can ever help; we're showing that `71.74%` false-positive veto rate + `~5,000×` tail latency is enough to keep raw numeric voting `0-LLM`.
2. **"Why SQLite instead of Postgres?"** — The runtime gateway runs SQLite WAL for single-host reproducibility with physical immutability triggers. `src/riskguard/pg_schema.sql` is explicitly marked as a PG16 blueprint tested for `SKIP LOCKED` in CI — not falsely advertised as wired in.
3. **"Does this replace Stripe Radar / Sardine / Alloy?"** — No. If you need consortium blacklists, device fingerprinting, and KYC orchestration on day one, buy a SaaS vendor. RiskGuard sits in the missing thin governance layer between your own model and production.
