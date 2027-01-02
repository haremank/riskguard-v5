# RiskGuard v7.2.1 — 90-Second Executive Summary (Portfolio / Technical Review)

**One-liner**: Open-source **conformal exposure control & zero-leakage risk governance harness** — bridging the gap between trained fraud/credit models and audit-grade production decisions (`SR 26-2` / `NIST AI RMF 1.0`).

- **Live Zero-Data Demo**: `pip install -e ".[demo]" && riskguard demo --out-dir ./demo_out` → emits `demo_scored.csv`, `demo_summary.json`, `demo_shadow_pnl.md`, and single-file inline-SVG **`demo_report.html`**.
- **License**: MIT · **Base deps**: only `numpy`, `scipy`, `pydantic`, `pyyaml`.

## 3 Verifiable Engineering Receipts

1. **We empirically killed LLMs from the fraud hot path** ([CASE_STUDY](CASE_STUDY_WHY_WE_CUT_LLMS.md)): On Feedzai BAF `M7` (`n=96,843`), 45 live calls to `wb/deepseek-v4.1-flash` vetoed `33/46` good accounts (`71.74%` FPR), caught `0/4` borderline frauds, and jumped tail latency `~5,000×` (`0.31 ms → 1,532.60 ms`). In-process kernel stays `0-LLM` (`p50=0.306 ms`, parity diff `4.99e-11`); full FastAPI + SQLite WAL measures `p50=12.88 ms / p99=24.75 ms`.
2. **We caught our own textbook math & NLP illusions** ([FAILURE_GALLERY](FAILURE_GALLERY.md)): Label-shift estimators (`MLLS EM`, `BBSE`) collapsed `-99.99%` under `M7` covariate shift (`Domain AUROC=0.9818`, **`raw_ess_ratio=0.0148`** — now triggers hard `CONSERVATIVE_SAFE_MODE` fallback before clipping!). On semi-synthetic appeal text, supervised `TF-IDF+LR` hit `ROC=1.0000`, immediately exposing template leakage before claiming LLM lift.
3. **Right-censored dollar-budget control & single-semantics rules**: On `IEEE-CIS M5` (`$470k` exposure, `2,730` right-censored frauds), `Censored Delayed-ACI` (`α=0.15`) kept real dollar leakage at **`11.98% <= 15%`** at **`68.05%`** auto-approve (`status=OK`). `GoRules ZenEngine` (MIT) and `decision_core.py` pass differential parity across `shadow`, `canary`, `expires_at` TTL, numeric string coercion, and topological `depends_on`.

## Real-Data `v7.2.1` Verification Receipts (`reports/v72_real_data_benchmarks.json`)

- **Real de-identified dispute text (`CFPB CC0-1.0`, `n=31,293`)**: Strict disjoint `date_received` OOT (`n=6,314`, monetary relief rate `24.28%`, post-outcome `timely_response` excluded) — `TF-IDF+LR` hits `ROC=0.7890` (`<0.90`, confirming non-trivial real text vs synthetic `1.0000`); `Tabular+Text` fusion achieves `ROC=0.7923 / PR=0.5355 / ECE=0.0211` (**`ΔROC=+0.1026`** vs tabular-only `0.6897`, `95% CI [0.0917, 0.1145]`, `p=0.001`; vs text-only `+0.0032`, `95% CI [-0.0028, 0.0092]`, `p=0.15` — text dominates). `Live-LLM` honestly marked `SKIPPED_LOCAL_ENDPOINT_OFFLINE`.
- **Real `BAF M6` sandbox Shadow P&L (`n=20,000`, in-sandbox, `M7` untouched)**: Net savings vs Approve-All **`$83,502.70 (26.46%)`**, incremental vs incumbent (`champion_only_no_rules`) **`+$12,559.30 (5.13%)`** (stratified `95% CI [$3,024.07, $22,724.79]`, **`p=0.008`**); all 9/9 cells of the 3×3 dropout × deterrence matrix stay positive vs incumbent (vs Approve-All turns `-$4,206.50` only at `25%` dropout / `0%` deterrence).
- **Real `GMSC` BYOM HTTP contract (`10k` trained → held-out `#10000` served)**: `/v1/manifest/evaluate` passes `200 → Replay (identical schema) → 409 → 401` (revoked `jti`) → `503` (legacy route fail-closed); `outcome_events` (`+$800 / -$300 / -$500`) reconciles to exact **`$0.00`** net loss.
- **GitHub Actions CI**: Both `RiskGuard CI` and live `postgres:16-alpine` 8-worker `FOR UPDATE SKIP LOCKED` (`ci-pg16-concurrency`) pass green on public `haremank/riskguard-v5`.

## Explicit Production Boundaries (Zero Overclaiming)

- **Runtime DB**: SQLite WAL with immutable triggers (`decisions`, `human_overrides`, `outcomes`, `outcome_events`, `rule_candidates`). `pg_schema.sql` is a **PG16 blueprint only**.
- **Fairness**: `FPR_Ratio` on BAF `M7` remains `2.3250–2.7544 > 1.25` due to `3.04×` baseline fraud rate difference ([ECOA_LDA_MEMO](ECOA_LDA_MEMO.md)). Group-specific age thresholds are **strictly forbidden** in production.
- **Unstructured text**: Live-LLM evaluation on the real `CFPB` text corpus is currently `SKIPPED_LOCAL_ENDPOINT_OFFLINE` (local endpoint offline); `CFPB` is public monetary-relief complaint text rather than internal fraud-appeal transcripts.
- **Reference modules**: `domains/*`, `kairos_sandbox.py`, and `online_state_and_graph.py` are kept cleanly in-tree with zero side effects on the core fraud/credit path.
