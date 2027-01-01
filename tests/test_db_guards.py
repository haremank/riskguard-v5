"""Unit tests verifying SQLite physical governance locks (FK, immutability, append-only, Refusal Safety)."""
from __future__ import annotations

import json
import sqlite3

import pytest

from riskguard.db import connect_audit_db


def _insert_sample_decision(conn: sqlite3.Connection, decision_id: str = "d1", idem: str = "k1") -> None:
    conn.execute(
        """
        INSERT INTO decisions (
            decision_id, idempotency_key, request_month, features_json, feature_sha256,
            model_version, rule_version, policy_version, prompt_version,
            champion_score, challenger_prob, conformal_set, action, limit_multiplier,
            reason_codes_json, kill_switch_mode, latency_ms, trace_id, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            decision_id, idem, 7, json.dumps({"foreign_request": 1}), "sha256_abc",
            "lr-v1", "rules-v1", "policy-v1", "prompt-v1",
            580.0, 0.21, "{0,1}", "manual_review", 0.0,
            json.dumps(["RC_CONFORMAL_GRAY_ZONE"]), "normal", 3.4, "trace-1", "2026-12-31T21:50:00Z",
        ),
    )


def test_decisions_immutable_and_fk_enforced() -> None:
    conn = connect_audit_db(":memory:")
    _insert_sample_decision(conn)

    with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE_VIOLATION"):
        conn.execute("UPDATE decisions SET action = 'approve' WHERE decision_id = 'd1'")
    with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE_VIOLATION"):
        conn.execute("DELETE FROM decisions WHERE decision_id = 'd1'")

    # Foreign key must reject orphan human_override
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO human_overrides (
                override_id, decision_id, old_action, new_action, reviewer_id, reason, policy_rev, created_at
            ) VALUES ('o1', 'missing_d', 'manual_review', 'approve', 'rev1', 'test', 'policy-v1', '2026-12-31T21:51:00Z')
            """
        )


def test_human_overrides_strictly_append_only() -> None:
    conn = connect_audit_db(":memory:")
    _insert_sample_decision(conn)
    conn.execute(
        """
        INSERT INTO human_overrides (
            override_id, decision_id, old_action, new_action, reviewer_id, reason, policy_rev, created_at
        ) VALUES ('o1', 'd1', 'manual_review', 'reject', 'analyst_01', 'verified anomaly', 'policy-v1', '2026-12-31T21:52:00Z')
        """
    )
    with pytest.raises(sqlite3.IntegrityError, match="APPEND_ONLY_VIOLATION"):
        conn.execute("UPDATE human_overrides SET new_action = 'approve' WHERE override_id = 'o1'")
    with pytest.raises(sqlite3.IntegrityError, match="APPEND_ONLY_VIOLATION"):
        conn.execute("DELETE FROM human_overrides WHERE override_id = 'o1'")


def test_rule_candidates_refusal_safety_hard_lock() -> None:
    conn = connect_audit_db(":memory:")
    conn.execute(
        """
        INSERT INTO rule_candidates (
            rule_id, rule_version, expression_yaml, expression_sha256,
            source_month, sandbox_month, m6_delta_recall, m6_delta_fpr, m6_jaccard_max,
            status, decided_by, decided_reason, decided_at
        ) VALUES ('r1', 'cand-1', 'foreign_request == 1', 'expr_sha_01',
                  5, 6, 0.01, 0.005, 0.1, 'rejected', 'officer_1', 'too noisy', '2026-12-31T21:53:00Z')
        """
    )
    with pytest.raises(sqlite3.IntegrityError, match="REFUSAL_SAFETY_VIOLATION"):
        conn.execute("UPDATE rule_candidates SET status = 'approved' WHERE rule_id = 'r1'")
    with pytest.raises(sqlite3.IntegrityError, match="REFUSAL_SAFETY_VIOLATION"):
        conn.execute("DELETE FROM rule_candidates WHERE rule_id = 'r1'")
    with pytest.raises(sqlite3.IntegrityError, match="REFUSAL_SAFETY_VIOLATION"):
        conn.execute(
            """
            INSERT INTO rule_candidates (
                rule_id, rule_version, expression_yaml, expression_sha256,
                source_month, sandbox_month, status
            ) VALUES ('r2', 'cand-2', 'foreign_request == 1', 'expr_sha_01',
                      5, 6, 'pending_human_approval')
            """
        )


def test_agent_traces_enforce_needs_human_review_check() -> None:
    conn = connect_audit_db(":memory:")
    _insert_sample_decision(conn)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO agent_traces (
                span_id, trace_id, decision_id, agent_kind, tool_calls_json,
                verifier_passed, output_json, created_at
            ) VALUES ('sp1', 'trace-1', 'd1', 'case_triage', '[]',
                      1, ?, '2026-12-31T21:54:00Z')
            """,
            (json.dumps({"needs_human_review": False, "summary": "auto approve"}),),
        )
    # Valid trace with needs_human_review=True (SQLite JSON1 stores true as 1) succeeds
    conn.execute(
        """
        INSERT INTO agent_traces (
            span_id, trace_id, decision_id, agent_kind, tool_calls_json,
            verifier_passed, output_json, created_at
        ) VALUES ('sp2', 'trace-1', 'd1', 'case_triage', '[]',
                  1, ?, '2026-12-31T21:54:01Z')
        """,
        (json.dumps({"needs_human_review": True, "summary": "escalated"}),),
    )
    row = conn.execute("SELECT span_id, verifier_passed FROM agent_traces WHERE span_id = 'sp2'").fetchone()
    assert row["span_id"] == "sp2" and row["verifier_passed"] == 1
