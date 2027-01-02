# RiskGuard

**Open-source conformal exposure control & zero-leakage risk governance harness** — built for fraud, credit, and regulated model risk teams (`SR 26-2` / `NIST AI RMF 1.0`).

![License: MIT](https://img.shields.io/badge/License-MIT-green.svg) ![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg) ![Version](https://img.shields.io/badge/version-7.2.1-0f172a.svg) [![RiskGuard CI](https://github.com/haremank/riskguard-v5/actions/workflows/ci.yml/badge.svg)](https://github.com/haremank/riskguard-v5/actions/workflows/ci.yml) [![PG16 Concurrency](https://github.com/haremank/riskguard-v5/actions/workflows/ci-pg16-concurrency.yml/badge.svg)](https://github.com/haremank/riskguard-v5/actions/workflows/ci-pg16-concurrency.yml)

[中文文档](README.zh-CN.md) · [Visual Explainer (Live)](https://haremank.github.io/riskguard-v5/) · [Static Demo](docs/demo_report.html) · [Portfolio Summary](docs/PORTFOLIO_EXEC_SUMMARY.md) · [Case Study](docs/CASE_STUDY_WHY_WE_CUT_LLMS.md) · [ECOA/LDA Memo](docs/ECOA_LDA_MEMO.md) · [Failure Gallery](docs/FAILURE_GALLERY.md) · [Show HN Kit](docs/SHOW_HN_LAUNCH_KIT.md) · [MIT](LICENSE)

---

## 60-Second Quickstart (Zero External Data Needed)

```bash
git clone https://github.com/haremank/riskguard-v5.git
cd riskguard-v5
uv venv --python 3.12 .venv
.venv/bin/pip install -e ".[demo,dev]"   # Windows: .venv\Scripts\pip install -e ".[demo,dev]"

# End-to-end synthetic stream -> demo_scored.csv + demo_report.html (inline SVG) + Shadow P&L
riskguard demo --out-dir ./demo_out

# CRO-ready incremental financial replay with 95% Bootstrap CI (zero polars needed for CSV)
riskguard shadow-pnl --data ./demo_out/demo_scored.csv --baseline-action-col incumbent_action --amount-col amount --out-dir ./pnl_out
```

---

## Why RiskGuard? (Honest Comparison)

Most open-source engines focus on **rules & streaming UI**. Most commercial vendors sell **black-box consortium signals**. Most statistical libraries stop at **offline quantiles**. RiskGuard sits in the missing thin layer *between your model and production governance*:

| Tool / Platform | Rules & Graph | Live Signals / UI | Zero-Leakage Blind Lock | Dollar-CRC + Delayed ACI | Honesty / Failure Receipts |
| --- | :---: | :---: | :---: | :---: | :---: |
| **GoRules Zen** (MIT) | Strong (Rust JDM) | Studio UI | — | — | — |
| **Marble** (ELv2) / **Osprey** (Go) | Strong | Velocity + Case UI | — | — | — |
| **Stripe Radar / Sardine / Alloy** | Managed | Consortium + KYC | Black-box | — | Vendor SLA |
| **MAPIE / NannyML / Evidently** | — | Monitoring UI | Partial | Count-based / Drift only | Offline metrics |
| **RiskGuard (`v7.2.1`)** | Reuses `zen-engine` (MIT) | Single-File SVG Report | **SHA-256 Hash-Chain** | **Right-Censored Dollar Budget** | **Public Negative Results** |

> **When NOT to use RiskGuard**: If you have a small team and need turnkey device fingerprinting, consortium blacklists, KYC vendor orchestration, or chargeback guarantees on day one, buy **Stripe Radar / Sardine / Alloy**.

---

## Verified Architecture (Single Source of Truth)

```mermaid
flowchart LR
    REQ["Request + Idempotency-Key"] --> GW["FastAPI HTTP Gateway\n(p50=12.9ms / p99=24.8ms, kernel 0.31ms)"]
    GW --> RULES["GoRules ZenEngine (MIT) == decision_core\n(shadow / canary / TTL / topo depends_on)"]
    GW --> MOD["Calibrated Model\n(PDO LR / Mono LGBM+Platt / ManifestPredictor)"]
    MOD --> CP["Mondrian CP / Dollar-CRC / Delayed-ACI\n{0} / {1} / {0,1} / EMPTY"]
    CP --> DB["SQLite WAL (PG16 Schema Blueprint)\ndecisions + outcomes + runtime_state + overrides"]
    CP -->|"manual_review only"| GZ["Bounded Gray-Zone + Fail-Closed Verifier"]
    DB --> PNL["Shadow P&L & SR 26-2 Model Card"]
```

### Core Highlights (`v7.2.1`)

- **Strict 0-LLM decision hot path**: in-process scoring kernel `p50 = 0.306 ms` (`v22_m7_ab_benchmark_live.json`), FastAPI + SQLite WAL end-to-end `p50 = 12.88 ms / p95 = 19.65 ms / p99 = 24.75 ms` (`m7_blind_test_result.json`), offline–online parity max prob diff `4.99e-11`, `NaN/Inf` fail-closed to `manual_review`.
- **Rule parity & audit guarantee**: `ZenRuleEngineAdapter` and `decision_core.evaluate_hard_rules()` share topological DAG ordering, ISO-8601 TTL expiry, canary routing-key fail-closed bucketing, numeric string coercion, and shadow isolation (`shadow_rule_hits_json` persisted in `decisions`).
- **Unified governed serving**: `riskguard serve --artifact-manifest` attaches `GenericManifestPredictor` directly into `create_app()` — inheriting JWT revocation, CSRF/security headers, PII redaction, and immutable `decisions` audit logging (fail-closed if env missing).
- **Delayed label feedback & resettable kill switch**: `POST /v1/risk/outcomes` (ISO-8601 validated, maturity-filtered summary), append-only event-sourced `outcome_events` (`POST /v1/risk/outcome-events`, chargeback / recovery / representment reconciliation), `gateway_runtime_state` (`PRAGMA data_version` cross-worker sync + `POST /v1/platform/kill-switch/reset`), and dynamic `rules_active.json` pointer hot reload.
- **Visual proof**:

![M7 Model Comparison](docs/assets/fig1_m7_model_comparison.png)
![Mondrian vs Marginal Conformal Coverage](docs/assets/fig2_mondrian_vs_marginal.png)
![M7 Funnel and Friction Sensitivity](docs/assets/fig3_m7_funnel_and_friction.png)
![Fairness and Drift Audit](docs/assets/fig4_fairness_and_drift.png)

---

## Verified Real-Data Benchmarks (Exact Receipt Source per Row)

| Dataset / Run | Contract / Source JSON | Scale | Blind Holdout `ROC / PR / KS` | Key Finding / Honest Limit |
| --- | --- | ---: | --- | --- |
| **Feedzai BAF** (`M7`) | `m7_blind_test_result.json` | `1,000,000` | `0.8897 / 0.2020 / 0.6235` | Mondrian `Y=1` cov **`87.40%`** vs Marginal `0.00%`; `FPR_Ratio`: `2.325` (`@5% FPR oracle`) / `2.5465` (`M4–M5 cal`, `v23_fairness_pareto_m7.json`) / `2.7544` (`policy rev+rej`); `Domain AUROC=0.9818` (`M0–M3 vs M7`) / `0.9815` (`M5 vs M7`, `raw_ess_ratio=0.0148`!) |
| **IEEE-CIS Fraud** (`M5`) | `v7_upgrades_benchmarks.json`<br>`competition_upgrades_v62.json` | `590,540` | `0.8952 / 0.5076` (v7 single)<br>`0.8947 / 0.5145` (v6.2 blend) | `Censored Delayed-ACI` (`α=0.15`, `2,730` censored frauds): **`11.98% <= 15%`** leak at **`68.05%`** auto-approve (`OK`); static `Dollar-CRC` `BUDGET_EXCEEDED` |
| **ULB Credit Card** (`v6.2`) | `competition_upgrades_v62.json` | `284,807` | `0.9649 / 0.4965 / 0.8429` | Fixed `platt_a: 3e-6 → 0.9839` (unweighted blend) |
| **ULB Credit Card** (`v7 CRC`) | `v7_upgrades_benchmarks.json` | `284,807` | `0.9616 / 0.3797 / 0.8002` | Tiny blind set (`n_pos=12`, `cal=24`) flags `UNDERPOWERED` / `DEGENERATE_ALL_REJECT` at `α=0.10` |
| **Give Me Some Credit** | `competition_upgrades_v62.json` | `150,000` | `0.8646 / 0.4018 / 0.5816` | No time axis → `OOT` & `Gini Stability` strictly marked `NOT_APPLICABLE` |
| **CFPB Complaints** (real text) | `v72_real_data_benchmarks.json` | `31,293` | `0.7923 / 0.5355` (fusion) | Disjoint causal `date_received` OOT (`n=6,314`, `pos=24.28%`, `timely_response` excluded); `TF-IDF` `0.7890` (`<0.90`, no template leak); fusion vs tabular **`ΔROC=+0.1026`** (`95% CI [0.0917, 0.1145]`, `p=0.001`); fusion vs text-only `+0.0032` (`95% CI [-0.0028, 0.0092]`, `p=0.15`, text dominates); `Live-LLM` `SKIPPED_LOCAL_ENDPOINT_OFFLINE` |
| **BAF `M6` Shadow P&L** (sandbox) | `v72_real_data_benchmarks.json` | `20,000` | — (`M7` untouched) | In-sandbox, assumed unit econ (`$1,200` fraud / `$180` LTV, no tx amounts): vs Approve-All **`$83,502.70 (26.46%)`**; vs incumbent **`+$12,559.30 (5.13%)`**, stratified `95% CI [$3,024.07, $22,724.79]`, **`p=0.008`**; 9/9 corners positive vs incumbent (`-$4,206.50` vs Approve-All only at `25%` dropout / `0%` deterrence) |
| **GMSC BYOM HTTP E2E** | `v72_real_data_benchmarks.json` | `10,000` | — (held-out `#10000`) | `/v1/manifest/evaluate`: `200` → `Replay` (same schema) → `409` → `401` (revoked `jti`) → `503` (legacy route); `outcome_events` (`+$800 / -$300 / -$500`) reconciles to **`$0.00`** |
| **Live-LLM A/B (`M7`)** | `v22_m7_ab_benchmark_live.json` | `50` borderline | `armA=0.80` vs `armB=0.79` | `deepseek-v4.1-flash`: **`TP=0, FP=33, FPR=71.7%`**, `p95=1.53s` → cut from hot path ([case study](docs/CASE_STUDY_WHY_WE_CUT_LLMS.md)) |

---

## Modular Packaging & Optional Reference Modules

Base `riskguard` is truly slim (`numpy`, `scipy`, `pydantic`, `pyyaml`). Install only what you need via extras (`[demo]`, `[modeling]`, `[gateway]`, `[llm]`, `[viz]`, `[platform]`, `[monitoring]`, `[dev]`, `[all]`).

Additional **non-core reference modules** are retained cleanly in-tree (zero side effects on the core fraud/credit hot path):

- `src/riskguard/domains/origination/` — staged low-cost credit origination waterfall + `ECOA/FCRA/CCD2` notice builder (reference pattern; bring your own bureau adapter).
- `src/riskguard/domains/collections/` — stateless `FDCPA / Reg F` DPD & contact-cap guardrail (reference pattern; requires persistent contact ledger for production).
- `src/riskguard/domains/content_safety/` — `NFKC` confusable folding & `HMA 2.0` hash-bank port stub (reference pattern; use `Osprey` + Meta `Open Media Match` for UGC production).
- `src/riskguard/agents/kairos_sandbox.py` — process-level experiment budget & `BlindLockGuard` ledger integrity check (not OS-level container isolation).
- `src/riskguard/modeling/online_state_and_graph.py` — bounded LRU `InMemoryVelocityStore` (out-of-order safe), `BEGIN IMMEDIATE` `SqliteVelocityStore`, and train-bounded `1-hop` entity degree features (use Redis/Flink for high-QPS production).

---

## Documentation & ADRs

- [docs/PORTFOLIO_EXEC_SUMMARY.md](docs/PORTFOLIO_EXEC_SUMMARY.md) — 90-second Hiring Manager / Staff+ overview
- [docs/ECOA_LDA_MEMO.md](docs/ECOA_LDA_MEMO.md) — Fair-lending LDA boundary & legal review checklist
- [docs/SHOW_HN_LAUNCH_KIT.md](docs/SHOW_HN_LAUNCH_KIT.md) — Community launch copy & candid FAQ
- [examples/custom_model_wrap.py](examples/custom_model_wrap.py) — 25-line drop-in wrapper for your own model
- [docs/CASE_STUDY_WHY_WE_CUT_LLMS.md](docs/CASE_STUDY_WHY_WE_CUT_LLMS.md) — Empirical post-mortem & community write-up
- [docs/FAILURE_GALLERY.md](docs/FAILURE_GALLERY.md) — All 7 rejected experiments & caught bugs
- [docs/USAGE_AND_CLI_GUIDE.md](docs/USAGE_AND_CLI_GUIDE.md) — Full `riskguard` CLI reference
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/BUSINESS_LOGIC_AND_RULES_GUIDE.md](docs/BUSINESS_LOGIC_AND_RULES_GUIDE.md) · [docs/METRICS_SPEC.md](docs/METRICS_SPEC.md) · [docs/RISK_COMMITTEE_MEMO.md](docs/RISK_COMMITTEE_MEMO.md)
- ADRs: [001](docs/adr/ADR-001-no-llm-on-realtime-gateway.md) · [002](docs/adr/ADR-002-cost-ratio-grid-and-delayed-labels.md) · [003](docs/adr/ADR-003-sqlite-wal-lease-and-single-writer.md) · [004](docs/adr/ADR-004-ui-svg-vs-echarts-and-no-dbos.md) · [005](docs/adr/ADR-005-label-shift-vs-covariate-cp-and-ecoa-lda.md) · [006](docs/adr/ADR-006-universal-dataset-contracts-and-domain-separation.md)
- Quality gates: [scripts/check_doc_script_sync.py](scripts/check_doc_script_sync.py) · [scripts/publish_audit.py](scripts/publish_audit.py) · [scripts/build_explainer.py](scripts/build_explainer.py) · [docs/visual-explainer/SKILL.md](docs/visual-explainer/SKILL.md)

## Verification

```bash
ruff check src tests scripts examples
python scripts/check_doc_script_sync.py
python scripts/publish_audit.py .
pytest -q
```

## License

[MIT License](LICENSE) — notice: public exports exclude raw datasets, SQLite DBs, and credentials.
