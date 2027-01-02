# Changelog

All notable changes are documented here. Format follows Keep a Changelog.

## [7.2.0] — 2027-01-02
### Added
- Append-only event-sourced **`outcome_events`** ledger (`POST /v1/risk/outcome-events`, `GET /v1/risk/outcome-events/summary`) supporting chargeback filing, representment wins, reversals, and partial recoveries (SQLite + PG16 blueprint).
- **`riskguard demo`** now emits **`demo_scored.csv`** and single-file inline-SVG **`demo_report.html`** (GitHub Pages ready).
- **`shadow_pnl.py`** stdlib CSV reader (zero `polars` needed for `[demo]`), fail-closed explicit column checks, stratified **95% Bootstrap CI & one-sided p-value**, and all 9 `UnitEconomics` flags exposed in CLI.
- **`raw_ess_ratio < 0.05` hard fallback guard** in `shift_estimators.py` (clipping `[0.2, 5.0]` can no longer mask extreme covariate shift).
- Track A OSS & Portfolio suite: English `docs/ARCHITECTURE.md` (+ `ARCHITECTURE.zh-CN.md`), `docs/PORTFOLIO_EXEC_SUMMARY.md`, `docs/ECOA_LDA_MEMO.md`, `docs/SHOW_HN_LAUNCH_KIT.md`, `examples/custom_model_wrap.py`, `CONTRIBUTING.md`, `SECURITY.md`, `.github/workflows/release.yml`, `.devcontainer/devcontainer.json`, `notebooks/quickstart_colab.ipynb`, `docker-compose.demo.yml`.

### Fixed
- `/v1/manifest/evaluate` now enforces full `Idempotency-Key` replay/`409`, `read_kill_switch()`, `DecisionFlagged` outbox, Prometheus metrics, and decouples `create_manifest_app()` from BAF artifacts.
- `docs/RISK_COMMITTEE_MEMO.md` ECOA/Reg B errata aligned with `ADR-005` and `ECOA_LDA_MEMO.md`.
- `README.zh-CN.md` version strings synced to `7.2.0` with embedded benchmark charts.

## [7.1.1] — 2027-01-02
- Closed Round-2 P0/P1/P2 audit findings: unified `create_manifest_app`, strict `override_justified is not True` AIDA fail-closed, `shadow_rule_hits_json`, `PRAGMA data_version` cross-worker kill-switch sync, `/v1/platform/kill-switch/reset`, dynamic `rules_active.json` pointer, ISO-8601 `outcomes`, `DEAD_LETTER` schema parity, truly slim `pyproject.toml`, honest latency (`0.31ms` kernel vs `12.88ms` gateway) and ULB receipt split.

## [7.1.0] — 2027-01-02
- ZenEngine vs `decision_core.py` semantic parity, MIT `LICENSE`, `riskguard demo`, `riskguard shadow-pnl`, bilingual README, `outcomes` table, and `gateway_runtime_state`.
