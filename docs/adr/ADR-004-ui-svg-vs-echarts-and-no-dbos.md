# ADR-004: Pure Semantic SVG Dashboard vs ECharts/React, and Rejection of Embedded DBOS

- **Status**: Accepted (`2027-01-01`)
- **Context**: RiskGuard v5.0 operates as a deterministic, single-host Python/FastAPI service with zero frontend build chain. During the v2.2 productization pass, two proposals were evaluated:
  1. Adding React + ECharts (`~180KB` minified) to `/dashboard` for the cost-ratio Pareto slider and 4-tier funnel.
  2. Embedding a durable workflow execution framework (e.g., DBOS / Temporal) for gray-zone case review and human override replay protection.
- **Decision**:
  1. **Use pure inline semantic SVG + Vanilla JS (`createElementNS`, zero `innerHTML`)** for `/dashboard` (`~8-12KB` uncompressed), paired with Okabe-Ito colorblind-safe Matplotlib static PNGs for offline reports.
  2. **Reject embedded DBOS / Temporal for synchronous decisioning and single-host MVP.** Use SQLite native `UNIQUE(idempotency_key)` / `UNIQUE(nonce)` for replay safety, `case_claims(decision_id, claimed_by, lease_expires_at)` for soft analyst locks, and `triage_jobs` (`BEGIN IMMEDIATE` + lease reaper `RUNNING -> UNKNOWN`) for bounded async jobs.
- **Why Alternatives Were Rejected**:
  - **ECharts / React**: `/dashboard` renders 4-5 deterministic charts with `<500` points. Adding npm, Vite, React, and ECharts would introduce build-chain maintenance tax, CSP friction, and JS bundle overhead for no user-visible gain.
  - **DBOS / Temporal**: The hot path completes synchronously at `p50=0.289ms` (`0` LLM calls). Pulling in a distributed durable execution runtime adds schema, daemon, and failure-mode complexity disproportionate to a single-host audit prototype. Re-evaluate only when multi-step external bank callbacks exceed SQLite lease recovery limits (see [ADR-003](ADR-003-sqlite-wal-lease-and-single-writer.md)).
- **Consequences**: Zero new npm or Python runtime dependencies; dashboard CSP stays strictly `script-src 'self'`; static charts and live SVG share real `reports/*.json` outputs and disclose `llm_mode=mock` honestly. Subsequent live-LLM M7 evaluation (`reports/v22_m7_ab_benchmark_live.json`, 45 live calls) empirically falsified positive ROI for pure-tabular LLM Skeptic vetoes (`0/4` borderline frauds caught, `33/46` goods vetoed, hypergeometric `p=0.0103`), further validating keeping the synchronous decisioning hot path strictly 0-LLM.
