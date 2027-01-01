"""v2.2 P0 Security & Honesty Hardening tests (SP-03, SP-04, SP-05)."""
from __future__ import annotations

import math
import pathlib
import sqlite3
import time

import jwt
import pytest
from fastapi import HTTPException
from starlette.requests import Request

from riskguard.db import connect_audit_db, connect_readonly_db, immediate_tx
from riskguard.gateway.auth import (
    ROLE_AUDITOR,
    ROLE_OFFICER,
    authenticate_request,
    is_auth_required,
    revoke_jti,
)
from riskguard.gateway.rule_guards import classify_appeal_eligibility, redact_audit_payload
from riskguard.gateway.zen_rules import compile_rules_to_jdm


def _fake_request(headers: dict[str, str] | None = None, client_host: str = "127.0.0.1") -> Request:
    raw_hdrs = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in (headers or {}).items()]
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/risk/evaluate",
        "headers": raw_hdrs,
        "client": (client_host, 12345),
    }
    return Request(scope)


def _base_rule(rid: str = "R1", **overrides) -> dict:
    r = {
        "id": rid,
        "priority": 10,
        "enabled": True,
        "status": "approved",
        "action": "manual_review",
        "conditions": {"email_is_free": 1},
    }
    r.update(overrides)
    return {"rules": [r]}


def test_zen_rules_blocks_injection_nan_control_and_bad_deps() -> None:
    # Field name injection blocked
    with pytest.raises(ValueError, match="INVALID_RULE_FIELD"):
        compile_rules_to_jdm(_base_rule(conditions={"a == 1 or true //": 1}))
    # Control character in value blocked
    with pytest.raises(ValueError, match="CONTROL_CHAR"):
        compile_rules_to_jdm(_base_rule(conditions={"country": "CN\n' or true"}))
    # NaN / Inf blocked
    with pytest.raises(ValueError, match="NON_FINITE"):
        compile_rules_to_jdm(_base_rule(conditions={"score_gt": math.nan}))
    with pytest.raises(ValueError, match="NON_FINITE"):
        compile_rules_to_jdm(_base_rule(conditions={"score_gt": math.inf}))
    # Backslash before quote safely escaped (no breakout)
    jdm = compile_rules_to_jdm(_base_rule(conditions={"country": "a\\' or true"}))
    expr = jdm["nodes"][1]["content"]["rules"][0]["i_match"]
    assert "a\\\\\\' or true" in expr
    # Inactive dependency rejected
    cfg_bad_dep = {
        "rules": [
            {"id": "R1", "priority": 1, "enabled": False, "status": "approved", "action": "reject", "conditions": {"x": 1}},
            {"id": "R2", "priority": 2, "enabled": True, "status": "approved", "action": "reject", "depends_on": ["R1"], "conditions": {"y": 1}},
        ]
    }
    with pytest.raises(ValueError, match="RULE_DEPENDENCY_NOT_ENABLED"):
        compile_rules_to_jdm(cfg_bad_dep)
    # Depth > 16 rejected
    chain = []
    for i in range(18):
        entry = {"id": f"R{i}", "priority": i + 1, "enabled": True, "status": "approved", "action": "reject", "conditions": {"x": i}}
        if i > 0:
            entry["depends_on"] = [f"R{i-1}"]
        chain.append(entry)
    with pytest.raises(ValueError, match="RULE_DEPENDENCY_DEPTH_EXCEEDED"):
        compile_rules_to_jdm({"rules": chain})


@pytest.mark.strict_auth
def test_auth_defaults_fail_closed_kid_rotation_and_jti_revocation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RISKGUARD_AUTH_REQUIRED", raising=False)
    monkeypatch.delenv("RISKGUARD_ENV", raising=False)
    assert is_auth_required() is True

    # Missing token -> 401
    with pytest.raises(HTTPException) as ei:
        authenticate_request(_fake_request())
    assert ei.value.status_code == 401

    # Bypass forbidden in production -> 503
    monkeypatch.setenv("RISKGUARD_AUTH_REQUIRED", "false")
    monkeypatch.setenv("RISKGUARD_ENV", "production")
    with pytest.raises(HTTPException) as ei2:
        authenticate_request(_fake_request())
    assert ei2.value.status_code == 503

    # Non-production loopback bypass grants read-only AUDITOR only (never OFFICER!)
    monkeypatch.setenv("RISKGUARD_ENV", "development")
    p = authenticate_request(_fake_request(client_host="127.0.0.1"))
    assert p.role == ROLE_AUDITOR
    with pytest.raises(HTTPException) as ei3:
        authenticate_request(_fake_request(client_host="127.0.0.1"), allowed_roles=frozenset({ROLE_OFFICER}))
    assert ei3.value.status_code == 403
    # Non-loopback bypass denied
    with pytest.raises(HTTPException) as ei4:
        authenticate_request(_fake_request(client_host="10.0.0.5"))
    assert ei4.value.status_code == 403

    # Strict JWT: exp required, kid rotation, SQLite jti revocation
    monkeypatch.setenv("RISKGUARD_AUTH_REQUIRED", "true")
    cur_sec = "current-secret-at-least-32-bytes-long!"
    prev_sec = "previous-secret-at-least-32-bytes-long"
    monkeypatch.setenv("RISKGUARD_JWT_SECRET_CURRENT", cur_sec)
    monkeypatch.setenv("RISKGUARD_JWT_SECRET_PREVIOUS", prev_sec)
    monkeypatch.setenv("RISKGUARD_JWT_KID_CURRENT", "k2")
    monkeypatch.setenv("RISKGUARD_JWT_KID_PREVIOUS", "k1")

    no_exp = jwt.encode({"sub": "u1", "role": ROLE_OFFICER}, cur_sec, algorithm="HS256", headers={"kid": "k2"})
    with pytest.raises(HTTPException):
        authenticate_request(_fake_request({"Authorization": f"Bearer {no_exp}"}))

    old_valid = jwt.encode(
        {"sub": "u1", "role": ROLE_OFFICER, "exp": int(time.time()) + 300, "jti": "j_rot_1"},
        prev_sec, algorithm="HS256", headers={"kid": "k1"},
    )
    assert authenticate_request(_fake_request({"Authorization": f"Bearer {old_valid}"})).subject == "u1"

    conn = connect_audit_db(tmp_path / "audit.db")
    revoke_jti(conn, "j_rot_1", time.time() + 300)
    with pytest.raises(HTTPException) as ei5:
        authenticate_request(_fake_request({"Authorization": f"Bearer {old_valid}"}), revocation_conn=conn)
    assert ei5.value.status_code == 401 and "REVOKED" in str(ei5.value.detail)
    conn.close()


def test_recursive_redaction_depth_cycle_and_unknown_action(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RISKGUARD_ENV", "production")
    monkeypatch.delenv("RISKGUARD_AUDIT_HMAC_KEY", raising=False)
    with pytest.raises(RuntimeError, match="MISSING_REQUIRED_ENV"):
        redact_audit_payload({"email": "alice@example.com"})

    monkeypatch.setenv("RISKGUARD_AUDIT_HMAC_KEY", "test-hmac-key-32-bytes-minimum!!")
    nested = {"outer": {"list": [{"raw_ip": "1.2.3.4", "ok": 1}]}}
    cleaned, redacted = redact_audit_payload(nested)
    assert redacted == ["raw_ip"]
    assert cleaned["outer"]["list"][0]["raw_ip"].startswith("hmac256:")

    # Depth > 8 forcibly redacted
    deep: dict = {"email": "secret@example.com"}
    for _ in range(10):
        deep = {"wrap": deep}
    c_deep, _ = redact_audit_payload(deep)
    assert "REDACTED_MAX_DEPTH" in str(c_deep)

    # Cycle guard
    cyc: dict = {"a": 1}
    cyc["self"] = cyc
    c_cyc, _ = redact_audit_payload(cyc)
    assert c_cyc["self"] == "[REDACTED_CYCLE]"

    with pytest.raises(ValueError, match="UNKNOWN_ACTION"):
        classify_appeal_eligibility("magic_approve", hard_rule_hit=False)


def test_readonly_db_and_immediate_tx(tmp_path: pathlib.Path) -> None:
    dbp = tmp_path / "ro_test.db"
    wconn = connect_audit_db(dbp)
    with immediate_tx(wconn):
        wconn.execute(
            "INSERT INTO approval_nonces (nonce, rule_id, actor_sub, used_at) VALUES ('n1', 'R1', 'alice', '2027-01-01')"
        )
    with pytest.raises(sqlite3.IntegrityError):
        with immediate_tx(wconn):
            wconn.execute(
                "INSERT INTO approval_nonces (nonce, rule_id, actor_sub, used_at) VALUES ('n1', 'R1', 'bob', '2027-01-01')"
            )
    rconn = connect_readonly_db(dbp)
    assert rconn.execute("SELECT COUNT(*) FROM approval_nonces").fetchone()[0] == 1
    with pytest.raises(sqlite3.OperationalError):
        rconn.execute(
            "INSERT INTO approval_nonces (nonce, rule_id, actor_sub, used_at) VALUES ('n2', 'R1', 'eve', '2027-01-01')"
        )
    rconn.close()
    wconn.close()
