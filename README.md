# RiskGuard v5.0 — Account-Opening Fraud Decisioning & Auditable Gray-Zone Review

Deterministic-first bank account opening fraud gateway (Feedzai BAF NeurIPS 2022) paired with an asynchronous, bounded gray-zone review loop and one-way Skeptic veto.

> **Explicit Limitations & Non-Goals**
> - Evaluates on public **Feedzai Bank Account Fraud (BAF)** data (1M rows, months `0–7`) — ships **no** raw dataset, **no** production SQLite DBs, and **no** fabricated dollar-profit ROI.
> - Real-time hot path (`decide_single`) runs **0 LLM calls** (`P95 < 20ms`). LLMs are strictly restricted to asynchronous gray-zone review and one-way relaxation veto.
> - Single-host prototype (`SQLite WAL` + `ThreadPoolExecutor(1)`). Migration threshold to PostgreSQL `SKIP LOCKED` is documented in [ADR-003](docs/adr/ADR-003-sqlite-wal-lease-and-single-writer.md).

## Key Results (Leakage-Free Temporal Split)

- **Temporal isolation**: `M0–M3` train → `M4–M5` cost-ratio grid (`10:1 / 20:1 / 50:1`) & `FPR <= 5%` tuning → `M6` dev debug only → **one-shot `M7` (`n=96,843`) blind eval**.
- **Champion vs Challenger (`M7`)**: PDO scorecard `ROC-AUC 0.8865 / PR-AUC 0.1809 / KS 0.6186` vs monotone LightGBM + Platt **`ROC-AUC 0.8897 / PR-AUC 0.2020 / KS 0.6235`**.
- **Mondrian vs Marginal Conformal**: Minority-class coverage **`87.40%` vs `0.00%`** (`EMPTY = 0.0%`).
- **100-Case Stratified `M7` A/B (`--llm-mode mock`, `reports/v22_m7_ab_benchmark.json`)**:
  - Linear gateway vs Gray-zone loop + one-way Skeptic veto: both `0.8000` (95% Wilson CI `[0.7112, 0.8666]`, IPW weighted `0.9959`), discordant `(b=0, c=0)`, exact McNemar `p=1.0`, **`6` unsafe relaxations vetoed** with zero regression.
  - Honest finding: on pure tabular BAF features, LLMs do **not** beat gradient-boosted trees on Recall — confirming the 0-LLM hot-path design.

## 30-Second Offline Cold Start (Zero API Key / Zero Kaggle Auth)

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"   # Windows: .venv\Scripts\pip install -e ".[dev]"
pytest -q                           # runs under fail-closed RISKGUARD_AUTH_REQUIRED=true
python scripts/publish_audit.py .   # verifies zero secrets / PII / raw DBs
```

To reproduce full BAF experiments, download `Base.csv` with your own Kaggle credentials via `python scripts/download_baf.py`.

## Failure Gallery & Architecture Decisions

- [docs/FAILURE_GALLERY.md](docs/FAILURE_GALLERY.md) — real bugs caught (`CAND_ACFD9A9C ΔFPR=+26.52%`, `FPR_Ratio=2.3250`, `M6` leakage catch, `zen_rules`/`auth` P0 hardening, and McNemar `p=1.0`).
- [ADR-001](docs/adr/ADR-001-no-llm-on-realtime-gateway.md) · [ADR-002](docs/adr/ADR-002-cost-ratio-grid-and-delayed-labels.md) · [ADR-003](docs/adr/ADR-003-sqlite-wal-lease-and-single-writer.md)

## Security Hardening Summary

- `zen_rules.py`: field regex whitelist, backslash-before-quote escaping, control char rejection, recursive `math.isfinite`, topological `depends_on` (max depth `<=16`).
- `auth.py`: Fail-Closed default (`RISKGUARD_AUTH_REQUIRED=true`), pinned `HS256`/`RS256`, `kid` secret rotation, SQLite `jti` revocation blacklist, loopback-only non-prod read-only `ROLE_AUDITOR` bypass.
- `rule_guards.py` & `db.py`: production HMAC fail-fast, recursive redaction (depth `<=8` + cycle guard), `<10ms` `BEGIN IMMEDIATE` transactions, `UNIQUE` approval nonces, `mode=ro` + `query_only=ON` read-only tools, and lease expiration reaper (`RUNNING -> UNKNOWN`).
