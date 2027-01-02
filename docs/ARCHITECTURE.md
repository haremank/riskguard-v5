# ARCHITECTURE.md — RiskGuard (`v7.2.0`)

[中文架构文档](ARCHITECTURE.zh-CN.md) · [Portfolio Summary](PORTFOLIO_EXEC_SUMMARY.md) · [ECOA/LDA Memo](ECOA_LDA_MEMO.md)

Tags: `[DET]` Deterministic code · `[ML]` Statistical/tree model · `[LLM]` Bounded & verified · `[HITL]` Mandatory human gate

```mermaid
flowchart TB
    subgraph L1["Layer 1: Data Contracts & Zero-Leakage Temporal Splits [DET]"]
        D1["DatasetManifest YAML (6 registered)"] --> D2["SchemaRegistry + Pandera + TemporalSplitter"]
        D2 --> D3["BlindLockGuard (SHA-256 hash-chain ledger)"]
    end

    subgraph L2["Layer 2: Calibration, Conformal Exposure & Shift Guards [ML]+[DET]"]
        D3 --> M1["Champion PDO LR vs Challenger Mono LGBM + Platt"]
        M1 --> M2["Mondrian CP / WeightedMondrianCP (raw ESS < 5% hard fallback)"]
        M1 --> M3["Dollar-CRC & Right-Censored Delayed-ACI"]
        M1 --> M4["Shadow P&L (95% Bootstrap CI + Incumbent Comparison)"]
    end

    subgraph L3["Layer 3: Governed 0-LLM Decision Gateway [DET]+[ML]"]
        REQ["Request + Idempotency-Key"] --> G1["GoRules ZenEngine (MIT) == decision_core.py\n(shadow / canary / TTL / topo depends_on)"]
        G1 --> G2["6-Level DENY_OVERRIDES + NaN Fail-Closed"]
        G2 --> DB["SQLite WAL (PG16 Schema Blueprint Only)\ndecisions · outcome_events · runtime_state · overrides · outbox"]
        G2 --> MF["BYOM POST /v1/manifest/evaluate\n(shared JWT revocation, CSRF, idempotency, kill-switch, outbox)"]
    end

    subgraph L4["Layer 4: Bounded Async Review & Governance [LLM]+[HITL]"]
        G2 -- "manual_review only" --> A1["Read-Only Case Triage + Verifier Fail-Closed\n(AIDA override_justified is True)"]
        A1 --> H1["Append-Only human_overrides (Four-Eyes)"]
    end
```

## Core Engine vs. Optional Reference Modules

| Layer | Status | Path | Purpose |
| --- | --- | --- | --- |
| **Core** | Production pattern | `src/riskguard/data/`, `gateway/`, `modeling/`, `governance/` | Zero-leakage contracts, `decision_core == ZenEngine`, `Dollar-CRC` / `Delayed-ACI`, `raw_ess < 5%` guard, `outcome_events`, `Shadow P&L`, `riskguard demo` |
| **Optional Reference** | In-tree, zero side effect | `src/riskguard/domains/{origination,collections,content_safety}/` | Domain waterfall / FDCPA / HMA 2.0 reference patterns (bring your own data adapters & persistent ledgers) |
| **Optional Reference** | In-tree, process-level | `src/riskguard/agents/kairos_sandbox.py` | Experiment budget + `BlindLockGuard` ledger integrity check (not OS container isolation) |
| **Optional Reference** | In-tree, bounded | `src/riskguard/modeling/online_state_and_graph.py` | LRU `InMemoryVelocityStore`, `BEGIN IMMEDIATE` `SqliteVelocityStore`, `1-hop` degree features (use Redis/Flink for high-QPS production) |

## Storage Honesty Boundary

The live FastAPI runtime (`src/riskguard/gateway/api.py`) uses **SQLite WAL** with physical triggers enforcing immutability across `decisions`, `human_overrides`, `outcomes`, `outcome_events`, and `rule_candidates`. `src/riskguard/pg_schema.sql` is a **PostgreSQL 16 schema blueprint** tested independently for `SKIP LOCKED` concurrency in CI — it has not yet replaced the SQLite data-access layer inside `api.py`.
