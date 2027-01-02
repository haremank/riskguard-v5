# Contributing to RiskGuard

Thanks for helping improve audit-grade risk governance!

## Quick Dev Setup

```bash
uv venv --python 3.12 .venv
.venv/bin/pip install -e ".[demo,modeling,gateway,dev]"
pytest -q
ruff check src tests scripts examples
python scripts/check_doc_script_sync.py
```

## Non-Negotiable PR Rules

1. **Zero leakage & honest reporting**: Never tune thresholds on blind holdouts (`M7`). Always report negative results, `UNDERPOWERED`, `DEGENERATE_ALL_REJECT`, and `NOT_APPLICABLE` explicitly.
2. **No secrets, PII, or raw datasets**: Run `python scripts/publish_audit.py .` before exporting public artifacts.
3. **Rule engine parity**: Any change to `decision_core.py` rule evaluation must keep differential parity with `zen_rules.py` (`test_zen_and_python_rule_engine_exact_parity`).
4. **Good First Issues**: Adding a new `DatasetManifest` YAML adapter under `configs/datasets/`, adding a new `examples/` wrapper, or implementing the PostgreSQL 16 `AuditStore` repository adapter.
