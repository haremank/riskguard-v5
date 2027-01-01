"""Shared pytest fixtures for RiskGuard v5.0."""
from __future__ import annotations

import time

import jwt
import pytest

TEST_JWT_SECRET = "pytest-shared-jwt-secret-at-least-32-bytes!"


def make_test_auth_headers(role: str = "risk_officer", sub: str = "pytest_user") -> dict[str, str]:
    tok = jwt.encode(
        {"sub": sub, "role": role, "exp": int(time.time()) + 3600, "jti": f"jti_{sub}_{role}"},
        TEST_JWT_SECRET,
        algorithm="HS256",
    )
    return {"Authorization": f"Bearer {tok}"}


@pytest.fixture(autouse=True)
def _default_test_env(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """Keep fail-closed JWT auth ON in tests with a deterministic test key; strict_auth tests clear everything."""
    if request.node.get_closest_marker("strict_auth"):
        return
    monkeypatch.setenv("RISKGUARD_ENV", "test")
    monkeypatch.setenv("RISKGUARD_AUTH_REQUIRED", "true")
    monkeypatch.setenv("RISKGUARD_JWT_SECRET", TEST_JWT_SECRET)
    monkeypatch.setenv("RISKGUARD_AUDIT_HMAC_KEY", "pytest-hmac-key-at-least-32-bytes!")

