"""Unit tests for rule priority uniqueness, DAG cycle detection, redaction, and appeal classification."""
from __future__ import annotations

import copy

import pytest

from riskguard.config import load_yaml
from riskguard.gateway.rule_guards import (
    classify_appeal_eligibility,
    compute_rule_version_sha,
    redact_audit_payload,
    validate_rule_config,
)


def test_real_hard_rules_yaml_valid_and_deterministic() -> None:
    cfg = load_yaml("configs/hard_rules_v1.yaml")
    ordered_1 = validate_rule_config(cfg)
    ordered_2 = validate_rule_config(copy.deepcopy(cfg))
    assert [r["id"] for r in ordered_1] == [r["id"] for r in ordered_2]
    assert [r["priority"] for r in ordered_1] == sorted(r["priority"] for r in ordered_1)
    assert compute_rule_version_sha(cfg) == compute_rule_version_sha(copy.deepcopy(cfg))


def test_duplicate_priority_and_cycle_blocked() -> None:
    dup_cfg = {
        "rules": [
            {"id": "R1", "priority": 10, "depends_on": []},
            {"id": "R2", "priority": 10, "depends_on": []},
        ]
    }
    with pytest.raises(ValueError, match="Duplicate rule priority"):
        validate_rule_config(dup_cfg)

    cyc_cfg = {
        "rules": [
            {"id": "R1", "priority": 10, "depends_on": ["R2"]},
            {"id": "R2", "priority": 20, "depends_on": ["R1"]},
        ]
    }
    with pytest.raises(ValueError, match="Cyclic dependency"):
        validate_rule_config(cyc_cfg)


def test_redact_audit_payload_and_appeal_eligibility() -> None:
    cleaned, redacted = redact_audit_payload(
        {"foreign_request": 1, "email": "alice@example.com", "raw_device_id": "dev-99", "credit_risk_score": 120}
    )
    assert redacted == ["email", "raw_device_id"]
    assert cleaned["email"].startswith("hmac256:")
    assert cleaned["raw_device_id"].startswith("hmac256:")
    assert cleaned["credit_risk_score"] == 120

    assert classify_appeal_eligibility("reject", hard_rule_hit=True) == "HARD_REJECT_NO_APPEAL"
    assert classify_appeal_eligibility("reject", hard_rule_hit=False) == "SOFT_REVIEW_APPEALABLE"
    assert classify_appeal_eligibility("manual_review", hard_rule_hit=False) == "SOFT_REVIEW_APPEALABLE"
    assert classify_appeal_eligibility("approve", hard_rule_hit=False) == "PASS"
