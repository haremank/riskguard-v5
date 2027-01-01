# RiskGuard v6.2 Usage & Unified `riskguard` CLI Guide

> Covers the manifest-driven multi-dataset workflow, zero-leakage Kaggle benchmark runner, and Phase 4 modular monolith domain packages.

## 1. Installation & Bare CLI Activation

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"   # Linux/macOS: .venv/bin/python
# Refresh console entrypoint only (without re-resolving runtime deps):
uv pip install --no-deps --python .venv/Scripts/python.exe -e .
```

## 2. Unified `riskguard` CLI Commands

All subcommands support `--json` machine-readable output and standardized exit codes (`0=ok`, `1=error`, `2=contract/gate fail`, `3=blind-locked`, `4=parity-mismatch`):

```bash
# List all 6 registered DatasetManifests & local availability
riskguard datasets list --json

# Ingest raw CSV/ZIP/Parquet into Zstd Parquet (Zip Slip guard + manifest dtype_overrides)
riskguard ingest --dataset ulb_cc --source data/ulb/creditcard.csv --json
riskguard ingest --dataset gmsc --source data/gmsc/cs-training.csv --json

# Validate required cols, binary target, null ratios & custom sentinels
riskguard validate --dataset baf --json
riskguard validate --dataset ieee_cis --json

# Preview strictly causal splits, embargo gaps, maturity censoring & entity overlap (blind stays locked!)
riskguard split --dataset ieee_cis --json

# Run manifest-driven LightGBM + Platt + Mondrian CP pipeline (emits artifact_manifest.json SHA-256)
riskguard train --dataset gmsc --out-dir reports/artifacts/universal_gmsc --json
riskguard train --dataset ulb_cc --unlock-blind --eval-id ulb-eval-001 --json

# Read-only report summary (protects locked reports/m7_blind_test_result.json)
riskguard eval-report --dataset baf --json

# Deterministic audit DB replay using the shared PolicyBundle loader
riskguard replay --db reports/artifacts/parity_audit.db --json

# Run secret/PII/path audit gate prior to open-source export
riskguard audit-export --target . --json

# Serve FastAPI gateway with optional fail-closed ArtifactManifest SHA-256 check
riskguard serve --dataset baf --artifact-manifest path/to/artifact_manifest.json --host 127.0.0.1 --port 8000
```

## 3. Registered Datasets (`configs/datasets/*.yaml`)

| `dataset_id` | Domain | Split Strategy | Notes |
| --- | --- | --- | --- |
| `baf` | `account_fraud` | `explicit_period` (`M0-3/4/5/6/7`) | Locked `reports/m7_blind_test_result.json` protected by `BlindLockGuard` |
| `ieee_cis` | `tx_fraud` | `event_time_with_embargo` (`86400s`) | Audits `card1` entity overlap across train/sandbox |
| `ulb_cc` | `tx_fraud` | `event_time_with_embargo` (`3600s`) | Uses `dtype_overrides` (`Time: Float64`) for `1e+05` scientific notation |
| `home_credit` | `credit_underwriting` | `event_time_with_embargo` | `DAYS_EMPLOYED=365243` sentinel + `365d` label maturity |
| `gmsc` | `credit_underwriting` | `cross_sectional_iid_only` | No timestamp column; `OOT`/`Gini Stability` honestly disabled (`NOT_APPLICABLE`) |
| `content_moderation_template` | `content_moderation` | `event_time_with_embargo` | Template schema for Jigsaw / EU DSA SoR onboarding |

## 4. Onboarding a New Dataset in 1 YAML File

Create `configs/datasets/<my_id>.yaml` adhering to `DatasetManifest` (`src/riskguard/data/manifest.py`):
- Explicitly set `has_temporal_axis: false` + `strategy: "cross_sectional_iid_only"` if no timestamp exists (validation rejects any mismatch with `TEMPORAL_HONESTY_VIOLATION`).
- Declare `dtype_overrides` for columns where CSV values switch formats late in the file (e.g., integers → scientific notation).
- For multi-table joins (e.g., Home Credit bureaus), use `src/riskguard/data/pit_join.py::point_in_time_asof_join` to enforce `aux_time <= base_time` and row-count conservation.

## 5. Running the Zero-Leakage Competition Optimization Suite

```bash
python -m riskguard.modeling.competition_upgrades
```

Outputs `reports/competition_upgrades_v62.json` covering GMSC (`96/98` sentinels + missing-income `DebtRatio` split + 4-model blend), ULB (unweighted `binary_logloss` + scale-safe Platt), and IEEE-CIS (`434 → 506` features with causal `D1-D15` anchors, multi-UID `1h/24h/7d` rolling stats, and Bayesian-smoothed train-only stats).

## 6. Phase 4 Modular Domain Packages

Strictly isolated from `riskguard.gateway.*` (enforced by AST test in `tests/test_phase4_domains.py`):
- `riskguard.domains.origination`: staged bureau waterfall (`knockout → fraud fast-screen → soft pull → consent-gated hard pull → DTI/APR/counteroffer`) + jurisdiction-aware `ECOA §1002.9 / FCRA §615 / EU CCD2 Art. 18(8)` adverse action notices (`<=4` reasons).
- `riskguard.domains.collections`: `DPD` bucketing + deterministic `FDCPA / Reg F` guard (`7-in-7` cap, `8am-9pm` quiet hours, cease & desist, 7-day post-conversation cooldown).
- `riskguard.domains.content_safety`: `HMA 2.0` perceptual hash matcher port (short-circuits before external VLM), Unicode `NFKC`/confusable prefilter, multi-label `TieredEnforcementMatrix` (cross-modal max-severity override), and `EU DSA Art. 17` Statement of Reasons builder.

## 7. Real-World Pitfalls Learned

- **LightGBM C++ non-ASCII paths on Windows**: `booster.save_model()` fails when paths contain non-ASCII characters (e.g., localized `%TEMP%`). Use `Path.write_text(booster.model_to_string(), encoding="utf-8")`.
- **CSV late scientific notation**: Kaggle ULB `creditcard.csv` switches `Time` to `1e+05` after row 20,000; always pin `dtype_overrides`.
- **Extreme `scale_pos_weight` + tiny `val` positives**: On ULB (`spw=446.55`, `n_pos_val=28`), standard Platt collapsed (`platt_a=3e-6`); switching to unweighted `binary_logloss` + scale-safe Platt recovered `platt_a=0.9839` and cut `gray_zone_rate` from `46.57%` to `14.48%`.
