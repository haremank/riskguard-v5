"""Fail-closed Auth & RBAC (JWT with HS256/RS256 pin, kid rotation, SQLite jti revocation, API Key).

Defaults to RISKGUARD_AUTH_REQUIRED=true (Fail-Closed).
Local read-only bypass is ONLY allowed when RISKGUARD_AUTH_REQUIRED=false AND RISKGUARD_ENV != 'production'
AND client host is loopback (127.0.0.1 / ::1 / testclient), granting read-only ROLE_AUDITOR (never ROLE_OFFICER).
"""
from __future__ import annotations

import hmac
import os
import sqlite3
import time
from dataclasses import dataclass
from typing import Any

import jwt
from fastapi import HTTPException, Request

ROLE_SERVICE = "service_caller"
ROLE_ANALYST = "analyst"
ROLE_OFFICER = "risk_officer"
ROLE_AUDITOR = "auditor"
VALID_ROLES: frozenset[str] = frozenset({ROLE_SERVICE, ROLE_ANALYST, ROLE_OFFICER, ROLE_AUDITOR})
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


@dataclass(frozen=True)
class AuthPrincipal:
    subject: str
    role: str
    auth_method: str  # "jwt" | "api_key" | "local_dev_readonly"
    jti: str | None = None


def is_auth_required() -> bool:
    return os.environ.get("RISKGUARD_AUTH_REQUIRED", "true").strip().lower() not in ("0", "false", "no", "off")


def _is_production() -> bool:
    return os.environ.get("RISKGUARD_ENV", "production").strip().lower() == "production"


def _extract_bearer(request: Request) -> str | None:
    hdr = request.headers.get("Authorization", "")
    if hdr.lower().startswith("bearer "):
        return hdr[7:].strip() or None
    return None


def _resolve_verification_keys(alg: str, header: dict[str, Any]) -> list[str]:
    """Resolve candidate JWT verification keys supporting strict kid matching + CURRENT/PREVIOUS rotation."""
    kid = str(header.get("kid") or "").strip()
    cur_kid = os.environ.get("RISKGUARD_JWT_KID_CURRENT", "").strip()
    prev_kid = os.environ.get("RISKGUARD_JWT_KID_PREVIOUS", "").strip()
    if alg == "RS256":
        cur = os.environ.get("RISKGUARD_JWT_PUBLIC_KEY_CURRENT", "").strip() or os.environ.get("RISKGUARD_JWT_PUBLIC_KEY", "").strip()
        prev = os.environ.get("RISKGUARD_JWT_PUBLIC_KEY_PREVIOUS", "").strip()
    else:
        cur = os.environ.get("RISKGUARD_JWT_SECRET_CURRENT", "").strip() or os.environ.get("RISKGUARD_JWT_SECRET", "").strip()
        prev = os.environ.get("RISKGUARD_JWT_SECRET_PREVIOUS", "").strip()
    if kid and (cur_kid or prev_kid):
        if cur_kid and kid == cur_kid and cur:
            return [cur]
        if prev_kid and kid == prev_kid and prev:
            return [prev]
        # Fail closed on unknown kid when key IDs are configured.
        return []
    return [k for k in (cur, prev) if k]


def revoke_jti(conn: sqlite3.Connection, jti: str, exp_ts: float, reason: str = "manual_revoke") -> None:
    """Persist a revoked JWT jti in SQLite and prune expired entries."""
    now = time.time()
    conn.execute("DELETE FROM revoked_jtis WHERE exp_ts < ?", (now,))
    conn.execute(
        "INSERT OR REPLACE INTO revoked_jtis (jti, exp_ts, reason, revoked_at) VALUES (?, ?, ?, ?)",
        (jti, float(exp_ts), reason, now),
    )


def is_jti_revoked(conn: sqlite3.Connection | None, jti: str | None, *, lock: Any | None = None) -> bool:
    if conn is None or not jti:
        return False
    if lock is not None:
        with lock:
            row = conn.execute("SELECT 1 FROM revoked_jtis WHERE jti = ? AND exp_ts >= ?", (jti, time.time())).fetchone()
    else:
        row = conn.execute("SELECT 1 FROM revoked_jtis WHERE jti = ? AND exp_ts >= ?", (jti, time.time())).fetchone()
    return row is not None


def authenticate_request(
    request: Request,
    *,
    allowed_roles: frozenset[str] | None = None,
    revocation_conn: sqlite3.Connection | None = None,
    revocation_lock: Any | None = None,
) -> AuthPrincipal:
    """Validate JWT (pinned HS256 or RS256) or X-API-Key and enforce RBAC + jti revocation."""
    if not is_auth_required():
        if _is_production():
            raise HTTPException(status_code=503, detail="AUTH_BYPASS_FORBIDDEN_IN_PRODUCTION")
        client_host = request.client.host if request.client else ""
        if client_host not in _LOOPBACK_HOSTS:
            raise HTTPException(status_code=403, detail="AUTH_BYPASS_LOOPBACK_ONLY")
        principal = AuthPrincipal(subject="local_dev_ro", role=ROLE_AUDITOR, auth_method="local_dev_readonly")
        _enforce_role(principal, allowed_roles)
        return principal

    # 1) API key for service-to-service callers
    api_key_hdr = request.headers.get("X-API-Key", "").strip()
    expected_api_key = os.environ.get("RISKGUARD_SERVICE_API_KEY", "").strip()
    if api_key_hdr:
        if expected_api_key and hmac.compare_digest(api_key_hdr, expected_api_key):
            principal = AuthPrincipal(subject="svc:upstream-gateway", role=ROLE_SERVICE, auth_method="api_key")
            _enforce_role(principal, allowed_roles)
            return principal
        raise HTTPException(status_code=401, detail="INVALID_API_KEY")

    # 2) JWT Bearer token for human analysts / risk officers / auditors
    token = _extract_bearer(request)
    if not token:
        raise HTTPException(status_code=401, detail="AUTH_REQUIRED: provide Bearer JWT or X-API-Key")

    alg = os.environ.get("RISKGUARD_JWT_ALGORITHM", "HS256").strip().upper()
    if alg not in ("HS256", "RS256"):
        raise HTTPException(status_code=503, detail="AUTH_MISCONFIGURED: unsupported JWT algorithm")

    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=401, detail=f"INVALID_JWT_HEADER: {type(exc).__name__}") from exc
    if str(header.get("alg") or "").upper() != alg:
        raise HTTPException(status_code=401, detail="INVALID_JWT_ALG")

    keys = _resolve_verification_keys(alg, header)
    if not keys:
        if str(header.get("kid") or "").strip() and (
            os.environ.get("RISKGUARD_JWT_KID_CURRENT", "").strip()
            or os.environ.get("RISKGUARD_JWT_KID_PREVIOUS", "").strip()
        ):
            raise HTTPException(status_code=401, detail="INVALID_JWT_KID")
        raise HTTPException(status_code=503, detail="AUTH_MISCONFIGURED: missing JWT verification key")

    audience = os.environ.get("RISKGUARD_JWT_AUDIENCE") or None
    issuer = os.environ.get("RISKGUARD_JWT_ISSUER") or None
    require_jti = (
        os.environ.get("RISKGUARD_JWT_REQUIRE_JTI", "false").strip().lower() in ("1", "true", "yes", "on")
        or revocation_conn is not None
    )
    req_claims = ["exp", "sub", "role"] + (["jti"] if require_jti else [])
    options: dict[str, Any] = {
        "require": req_claims,
        "verify_exp": True,
        "verify_nbf": True,
        "verify_aud": audience is not None,
        "verify_iss": issuer is not None,
    }
    payload: dict[str, Any] | None = None
    last_err: Exception | None = None
    for secret_or_key in keys:
        try:
            payload = jwt.decode(
                token,
                secret_or_key,
                algorithms=[alg],
                audience=audience,
                issuer=issuer,
                options=options,
            )
            break
        except jwt.PyJWTError as exc:
            last_err = exc
    if payload is None:
        raise HTTPException(status_code=401, detail=f"INVALID_JWT: {type(last_err).__name__}") from last_err

    sub = str(payload.get("sub") or "").strip()
    role = str(payload.get("role") or "").strip()
    jti = str(payload.get("jti") or "").strip() or None
    if not sub or role not in VALID_ROLES:
        raise HTTPException(status_code=401, detail="INVALID_JWT_CLAIMS: valid sub and role required")
    if is_jti_revoked(revocation_conn, jti, lock=revocation_lock):
        raise HTTPException(status_code=401, detail="REVOKED_JWT_JTI")

    principal = AuthPrincipal(subject=sub, role=role, auth_method="jwt", jti=jti)
    _enforce_role(principal, allowed_roles)
    return principal


def _enforce_role(principal: AuthPrincipal, allowed_roles: frozenset[str] | None) -> None:
    if allowed_roles is not None and principal.role not in allowed_roles:
        raise HTTPException(
            status_code=403,
            detail=f"FORBIDDEN_ROLE: role={principal.role!r} not in {sorted(allowed_roles)}",
        )
