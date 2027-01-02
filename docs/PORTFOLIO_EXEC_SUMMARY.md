# RiskGuard v7.2.0 — 90-Second Executive Summary (Portfolio / Technical Review)

**One-liner**: Open-source **conformal exposure control & zero-leakage risk governance harness** — bridging the gap between trained fraud/credit models and audit-grade production decisions (`SR 26-2` / `NIST AI RMF 1.0`).

- **Live Zero-Data Demo**: `pip install -e ".[demo]" && riskguard demo --out-dir ./demo_out` → emits `demo_scored.csv`, `demo_summary.json`, `demo_shadow_pnl.md`, and single-file inline-SVG **`demo_report.html`**.
- **License**: MIT · **Base deps**: only `numpy`, `scipy`, `pydantic`, `pyyaml`.

## 3 Verifiable Engineering Receipts

1. **We empirically killed LLMs from the fraud hot path** ([CASE_STUDY](CASE_STUDY_WHY_WE_CUT_LLMS.md)): On Feedzai BAF `M7` (`n=96,843`), 45 live calls to `wb/deepseek-v4.1-flash` vetoed `33/46` good accounts (`71.74%` FPR), caught `0/4` borderline frauds, and jumped tail latency `~5,000×` (`0.31 ms → 1,532.60 ms`). In-process kernel stays `0-LLM` (`p50=0.306 ms`, parity diff `4.99e-11`); full FastAPI + SQLite WAL measures `p50=12.88 ms / p99=24.75 ms`.
2. **We caught our own textbook math & NLP illusions** ([FAILURE_GALLERY](FAILURE_GALLERY.md)): Label-shift estimators (`MLLS EM`, `BBSE`) collapsed `-99.99%` under `M7` covariate shift (`Domain AUROC=0.9818`, **`raw_ess_ratio=0.0148`** — now triggers hard `CONSERVATIVE_SAFE_MODE` fallback before clipping!). On semi-synthetic appeal text, supervised `TF-IDF+LR` hit `ROC=1.0000`, immediately exposing template leakage before claiming LLM lift.
3. **Right-censored dollar-budget control & single-semantics rules**: On `IEEE-CIS M5` (`$470k` exposure, `2,730` right-censored frauds), `Censored Delayed-ACI` (`α=0.15`) kept real dollar leakage at **`11.98% <= 15%`** at **`68.05%`** auto-approve (`status=OK`). `GoRules ZenEngine` (MIT) and `decision_core.py` pass differential parity across `shadow`, `canary`, `expires_at` TTL, numeric string coercion, and topological `depends_on`.

## Explicit Production Boundaries (Zero Overclaiming)

- **Runtime DB**: SQLite WAL with immutable triggers (`decisions`, `human_overrides`, `outcomes`, `outcome_events`, `rule_candidates`). `pg_schema.sql` is a **PG16 blueprint only**.
- **Fairness**: `FPR_Ratio` on BAF `M7` remains `2.3250–2.7544 > 1.25` due to `3.04×` baseline fraud rate difference ([ECOA_LDA_MEMO](ECOA_LDA_MEMO.md)). Group-specific age thresholds are **strictly forbidden** in production.
- **Unstructured text**: Real de-identified appeal corpus (`n >= 2,000`) is external data not yet bundled in this repo.
- **Reference modules**: `domains/*`, `kairos_sandbox.py`, and `online_state_and_graph.py` are kept cleanly in-tree with zero side effects on the core fraud/credit path.
