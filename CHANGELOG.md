# Changelog

All notable changes are documented here. Format follows Keep a Changelog.

## [7.2.1] — 2027-01-02
### Fixed
- **Gateway concurrency & contract hardening (`src/riskguard/gateway/api.py`)**: `/v1/risk/evaluate` fails closed with `503 DEFAULT_MODELS_NOT_CONFIGURED` on BYOM apps; `/v1/risk/outcome-events` checks payload consistency (`409 IDEMPOTENCY_CONFLICT`) and recovers cleanly from concurrent `IntegrityError`; `/v1/risk/outcome-events/summary` filters `effective_at <= NOW()` via SQL CTE aggregation and exposes `raw_signed_net_loss` + `over_reversed_decisions_count`; `/v1/manifest/evaluate` validates finite probabilities, sets `allow_nan=False`, handles concurrent retries cleanly, and returns identical schema across first call and replay.
- **Real-data benchmark rigor (`scripts/run_v72_real_data_benchmarks.py`)**: excluded post-outcome `timely_response` from CFPB `cat_cols`, enforced strict disjoint date boundaries (`strict_disjoint_dates: true`), added `fusion_vs_text_only_bootstrap` (`B=1,000`, continuity-corrected p-value), added BAF `M6` 3×3 unit-economics sensitivity matrix, and moved GMSC BYOM E2E to held-out row `#10000` with `os.environ` restoration and legacy `503` check.
- **Statistical & DB defense-in-depth**: `shadow_pnl.py` switched to `O(n)`-memory stratified Bootstrap, added `UnitEconomics.__post_init__` validation, fail-closed binary CSV label parsing, and printed `analyst_review_catch_rate`/`analyst_good_release_rate`; `shift_estimators.py` rejects empty/non-finite inputs; added immutable triggers on `agent_traces` & `circuit_breaker_events` (SQLite + PG16) and finite `CHECK` on PG16 `outcome_events.delta_loss_amount`.
- **Docs, CI & DX polish**: fixed `89.99% → 87.32%` (`CONSERVATIVE_SAFE_MODE`) in `CASE_STUDY_WHY_WE_CUT_LLMS.md` and `FAILURE_GALLERY.md` (guarded by `check_doc_script_sync.py`); added `v7.2.1` addendum to `RISK_COMMITTEE_MEMO.md`; wired `crc.tau_auto_approve` into `examples/custom_model_wrap.py`; fixed negative USD formatting (`-$355.05`) in `docs/demo_report.html`; added live GitHub Actions CI badges and synced `README.zh-CN.md` + `CONTRIBUTING.md`; fixed `.github/workflows/ci.yml` (`setup-uv` precreated `.venv`) and `ci-pg16-concurrency.yml` (`PyJWT`).

## [7.2.0] — 2027-01-02
### Added
- Real-data end-to-end verification (`scripts/run_v72_real_data_benchmarks.py` → `reports/v72_real_data_benchmarks.json`): causal OOT ablation on **31,293 real CFPB complaint narratives** (`CC0-1.0`; `TF-IDF ROC=0.7875`, fusion `ROC=0.7907`, `ΔROC=+0.1022 p=0.0`, `Live-LLM SKIPPED_LOCAL_ENDPOINT_OFFLINE`), **BAF `M6` sandbox Shadow P&L** (`+$12,559.30` vs incumbent, `p=0.008`, `M7` untouched), and **GMSC BYOM HTTP E2E** (`200/Replay/409/401` + `outcome_events` `$0.00` reconciliation).
- Append-only event-sourced **`outcome_events`** ledger (`POST /v1/risk/outcome-events`, `GET /v1/risk/outcome-events/summary`) supporting chargeback filing, representment wins, reversals, and partial recoveries (SQLite + PG16 blueprint).
- **`riskguard demo`** now emits **`demo_scored.csv`** and single-file inline-SVG **`demo_report.html`** (GitHub Pages ready).
- **`shadow_pnl.py`** stdlib CSV reader (zero `polars` needed for `[demo]`), fail-closed explicit column checks, stratified **95% Bootstrap CI & one-sided p-value**, and all 9 `UnitEconomics` flags exposed in CLI.
- **`raw_ess_ratio < 0.05` hard fallback guard** in `shift_estimators.py` (clipping `[0.2, 5.0]` can no longer mask extreme covariate shift).
- Track A OSS & Portfolio suite: English `docs/ARCHITECTURE.md` (+ `ARCHITECTURE.zh-CN.md`), `docs/PORTFOLIO_EXEC_SUMMARY.md`, `docs/ECOA_LDA_MEMO.md`, `docs/SHOW_HN_LAUNCH_KIT.md`, `examples/custom_model_wrap.py`, `CONTRIBUTING.md`, `SECURITY.md`, `.github/workflows/release.yml`, `.devcontainer/devcontainer.json`, `docker-compose.demo.yml`.

### Fixed
- `/v1/manifest/evaluate` now enforces full `Idempotency-Key` replay/`409`, `read_kill_switch()`, `DecisionFlagged` outbox, Prometheus metrics, and decouples `create_manifest_app()` from BAF artifacts.
- `docs/RISK_COMMITTEE_MEMO.md` ECOA/Reg B errata aligned with `ADR-005` and `ECOA_LDA_MEMO.md`.
- `README.zh-CN.md` version strings synced to `7.2.0` with embedded benchmark charts.

## [7.1.1] — 2027-01-02
- Closed Round-2 P0/P1/P2 audit findings: unified `create_manifest_app`, strict `override_justified is not True` AIDA fail-closed, `shadow_rule_hits_json`, `PRAGMA data_version` cross-worker kill-switch sync, `/v1/platform/kill-switch/reset`, dynamic `rules_active.json` pointer, ISO-8601 `outcomes`, `DEAD_LETTER` schema parity, truly slim `pyproject.toml`, honest latency (`0.31ms` kernel vs `12.88ms` gateway) and ULB receipt split.

## [7.1.0] — 2027-01-02
- ZenEngine vs `decision_core.py` semantic parity, MIT `LICENSE`, `riskguard demo`, `riskguard shadow-pnl`, bilingual README, `outcomes` table, and `gateway_runtime_state`.
