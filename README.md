# RiskGuard

**Open-source conformal exposure control & zero-leakage risk governance harness** — built for fraud, credit, and regulated model risk teams (`SR 26-2` / `NIST AI RMF 1.0`).

[中文文档](README.zh-CN.md) · [Case Study: Why We Cut LLMs From Our Fraud Hot Path](docs/CASE_STUDY_WHY_WE_CUT_LLMS.md) · [Failure Gallery](docs/FAILURE_GALLERY.md) · [CLI Guide](docs/USAGE_AND_CLI_GUIDE.md) · [License: MIT](LICENSE)

---

## 60-Second Quickstart (Zero External Data Needed)

```bash
git clone https://github.com/haremank/riskguard-v5.git
cd riskguard-v5
uv venv --python 3.12 .venv
.venv/bin/pip install -e ".[dev]"   # Windows: .venv\Scripts\pip install -e ".[dev]"

# End-to-end synthetic stream: split -> Mondrian CP -> Dollar-CRC / Delayed-ACI -> Zen parity -> Shadow P&L
riskguard demo --out-dir ./demo_out

# CRO-ready financial replay over any scored CSV/Parquet
riskguard shadow-pnl --data ./scored.parquet --out-dir ./pnl_out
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
| **RiskGuard (`v7.1`)** | Reuses `zen-engine` (MIT) | Minimal SVG Demo | **SHA-256 Hash-Chain** | **Right-Censored Dollar Budget** | **Public Negative Results** |

> **When NOT to use RiskGuard**: If you have a small team and need turnkey device fingerprinting, consortium blacklists, KYC vendor orchestration, or chargeback guarantees on day one, buy **Stripe Radar / Sardine / Alloy**.

---

## Verified Architecture (Single Source of Truth)

```mermaid
flowchart LR
    REQ["Request + Idempotency-Key"] --> GW["FastAPI 0-LLM Hot Path (p50=0.31ms)"]
    GW --> RULES["GoRules ZenEngine (MIT) == decision_core\n(shadow / canary / TTL / topo depends_on)"]
    GW --> MOD["Calibrated Model\n(PDO LR / Mono LGBM+Platt / ManifestPredictor)"]
    MOD --> CP["Mondrian CP / Dollar-CRC / Delayed-ACI\n{0} / {1} / {0,1} / EMPTY"]
    CP --> DB["Immutable SQLite WAL / PG16\ndecisions + outcomes + runtime_state + overrides"]
    CP -->|"manual_review only"| GZ["Bounded Gray-Zone + Fail-Closed Verifier"]
    DB --> PNL["Shadow P&L & SR 26-2 Model Card"]
```

### Core Highlights (`v7.1.0`)

- **Strict 0-LLM decision hot path** (`p50 = 0.306 ms`, offline–online parity max prob diff `4.99e-11`, `NaN/Inf` fail-closed to `manual_review`).
- **Rule parity guarantee**: `ZenRuleEngineAdapter` and `decision_core.evaluate_hard_rules()` share topological DAG ordering, ISO-8601 TTL expiry (invalid TTL fails closed), canary routing-key fail-closed bucketing, and shadow isolation.
- **Universal data contracts & CLI**: `DatasetManifest` + `TemporalSplitter` + `BlindLockGuard` SHA-256 hash chain + `riskguard serve --artifact-manifest` wired directly through `decision_core.decide_single()`.
- **Delayed label feedback & persistent kill switch**: `POST /v1/risk/outcomes` (immutable append-only chargeback/default table) and `gateway_runtime_state` (persisted kill-switch mode across restarts).
- **Honesty guardrails everywhere**: `UNDERPOWERED`, `DEGENERATE_ALL_REJECT`, `raw_ess_warning`, and `NOT_APPLICABLE` (on non-temporal datasets like GMSC) prevent silent vanity wins.

---

## Verified Real-Data Benchmarks (Receipts Included)

| Dataset | Contract | Scale | Blind Holdout `ROC / PR / KS` | Key Finding / Honest Limit |
| --- | --- | ---: | --- | --- |
| **Feedzai BAF** (`M7`) | `M0-3 / M4 / M5 / M6 / M7` | `1,000,000` | `0.8897 / 0.2020 / 0.6235` | Mondrian `Y=1` cov **`87.40%`** vs Marginal `0.00%`; `FPR_Ratio=2.325` (P2 red light); `Domain AUROC=0.9818` (`raw_ess_ratio=0.0148`!) |
| **IEEE-CIS Fraud** (`M5`) | `event_time_with_embargo` | `590,540` | `0.8952 / 0.5076` (v7 single)<br>`0.8947 / 0.5145` (v6.2 blend) | `Censored Delayed-ACI` (`α=0.15`, `2,730` censored frauds): **`11.98% <= 15%`** leak at **`68.05%`** auto-approve; static `Dollar-CRC` exceeded budget |
| **ULB Credit Card** | `event_time_with_embargo` | `284,807` | `0.9649 / 0.4965 / 0.8429` | Fixed `platt_a: 3e-6 → 0.9839`; tiny blind set (`n_pos=12`, `cal=24`) flags `UNDERPOWERED` / `DEGENERATE_ALL_REJECT` at `α=0.10` |
| **Give Me Some Credit** | `cross_sectional_iid_only` | `150,000` | `0.8646 / 0.4018 / 0.5816` | No time axis → `OOT` & `Gini Stability` strictly marked `NOT_APPLICABLE` |
| **Live-LLM A/B (`M7`)** | 45 live calls (`n=100`) | `50` borderline | `armA=0.80` vs `armB=0.79` | Raw LLM Skeptic: **`TP=0, FP=33, Recall=0%, FPR=71.7%`**, `p95=1.53s` → cut from hot path ([case study](docs/CASE_STUDY_WHY_WE_CUT_LLMS.md)) |

---

## Modular Packaging & Optional Reference Modules

Base `riskguard` keeps core dependencies installable with focused extras (`[core]`, `[modeling]`, `[gateway]`, `[llm]`, `[viz]`, `[platform]`, `[monitoring]`, `[dev]`).

Additional **non-core reference modules** are retained cleanly in-tree (zero side effects on the core fraud/credit hot path):

- `src/riskguard/domains/origination/` — staged low-cost credit origination waterfall + `ECOA/FCRA/CCD2` notice builder (reference pattern; bring your own bureau adapter).
- `src/riskguard/domains/collections/` — stateless `FDCPA / Reg F` DPD & contact-cap guardrail (reference pattern; requires persistent contact ledger for production).
- `src/riskguard/domains/content_safety/` — `NFKC` confusable folding & `HMA 2.0` hash-bank port stub (reference pattern; use `Osprey` + Meta `Open Media Match` for UGC production).
- `src/riskguard/agents/kairos_sandbox.py` — process-level experiment budget & `BlindLockGuard` ledger integrity check (not OS-level container isolation).
- `src/riskguard/modeling/online_state_and_graph.py` — bounded LRU `InMemoryVelocityStore` (out-of-order safe), `BEGIN IMMEDIATE` `SqliteVelocityStore`, and train-bounded `1-hop` entity degree features (use Redis/Flink for high-QPS production).

---

## Documentation & ADRs

- [docs/CASE_STUDY_WHY_WE_CUT_LLMS.md](docs/CASE_STUDY_WHY_WE_CUT_LLMS.md) — Empirical post-mortem & community write-up
- [docs/FAILURE_GALLERY.md](docs/FAILURE_GALLERY.md) — All 7 rejected experiments & caught bugs
- [docs/USAGE_AND_CLI_GUIDE.md](docs/USAGE_AND_CLI_GUIDE.md) — Full `riskguard` CLI reference
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/BUSINESS_LOGIC_AND_RULES_GUIDE.md](docs/BUSINESS_LOGIC_AND_RULES_GUIDE.md) · [docs/METRICS_SPEC.md](docs/METRICS_SPEC.md) · [docs/RISK_COMMITTEE_MEMO.md](docs/RISK_COMMITTEE_MEMO.md)
- ADRs: [001](docs/adr/ADR-001-no-llm-on-realtime-gateway.md) · [002](docs/adr/ADR-002-cost-ratio-grid-and-delayed-labels.md) · [003](docs/adr/ADR-003-sqlite-wal-lease-and-single-writer.md) · [004](docs/adr/ADR-004-ui-svg-vs-echarts-and-no-dbos.md) · [005](docs/adr/ADR-005-label-shift-vs-covariate-cp-and-ecoa-lda.md) · [006](docs/adr/ADR-006-universal-dataset-contracts-and-domain-separation.md)
- Quality gates: [scripts/check_doc_script_sync.py](scripts/check_doc_script_sync.py) · [scripts/publish_audit.py](scripts/publish_audit.py)

## Verification

```bash
ruff check src tests scripts
python scripts/check_doc_script_sync.py
python scripts/publish_audit.py .
pytest -q
```

## License

[MIT License](LICENSE) — notice: public exports exclude raw datasets, SQLite DBs, and credentials.
