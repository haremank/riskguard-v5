"""Deterministic rule governance checks (priority uniqueness, DAG acyclicity) and audit redaction helpers."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from typing import Any, Literal

_EPHEMERAL_HMAC_KEY = secrets.token_bytes(32)
_MAX_REDACT_DEPTH = 8
_VALID_ACTIONS: frozenset[str] = frozenset({"approve", "step_up_cap", "manual_review", "reject"})


def _get_audit_hmac_key() -> tuple[bytes, bool]:
    env_key = os.environ.get("RISKGUARD_AUDIT_HMAC_KEY", "").strip()
    if env_key:
        return env_key.encode("utf-8"), False
    if os.environ.get("RISKGUARD_ENV", "").strip().lower() == "production":
        raise RuntimeError("MISSING_REQUIRED_ENV: RISKGUARD_AUDIT_HMAC_KEY must be set in production")
    return _EPHEMERAL_HMAC_KEY, True


AppealEligibility = Literal["HARD_REJECT_NO_APPEAL", "SOFT_REVIEW_APPEALABLE", "PASS"]

# Non-model raw identifiers that must never persist unhashed into audit logs or agent traces.
SENSITIVE_AUDIT_FIELDS: frozenset[str] = frozenset({
    "raw_account_id",
    "raw_device_id",
    "raw_ip",
    "phone_number",
    "email",
    "id_card",
    "applicant_name",
})


def compute_rule_version_sha(rule_config: dict[str, Any]) -> str:
    """Stable SHA-256 fingerprint over canonicalized rule config for deterministic replay."""
    payload = json.dumps(rule_config, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_rule_config(rule_config: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate unique integer priorities and DAG acyclicity via DFS; return ordered rules."""
    rules = rule_config.get("rules") or []
    if not rules:
        raise ValueError("Rule config must declare at least one rule")

    seen_ids: set[str] = set()
    seen_priorities: set[int] = set()
    deps: dict[str, list[str]] = {}

    for r in rules:
        rid = str(r.get("id") or "").strip()
        if not rid or rid in seen_ids:
            raise ValueError(f"Duplicate or empty rule id: {rid!r}")
        seen_ids.add(rid)

        prio = r.get("priority")
        if not isinstance(prio, int) or isinstance(prio, bool):
            raise ValueError(f"Rule {rid} priority must be an integer, got {prio!r}")  # noqa: TRY004
        if prio in seen_priorities:
            raise ValueError(f"Duplicate rule priority {prio} on rule {rid}")
        seen_priorities.add(prio)
        if "action" in r or r.get("enabled", False):
            act = str(r.get("action") or "").strip()
            if act not in _VALID_ACTIONS:
                raise ValueError(f"Rule {rid} has invalid action {act!r}; allowed={sorted(_VALID_ACTIONS)}")
        deps[rid] = [str(d) for d in (r.get("depends_on") or [])]

    for rid, dlist in deps.items():
        for dep in dlist:
            if dep not in seen_ids:
                raise ValueError(f"Rule {rid} depends_on unknown rule {dep}")

    # 3-color DFS cycle & max-depth check (aligned with ZenRuleEngineAdapter depth <= 16)
    state: dict[str, int] = {rid: 0 for rid in deps}

    def dfs(node: str, depth: int = 0) -> None:
        if depth > 16:
            raise ValueError(f"Rule dependency depth > 16 at rule {node}")
        state[node] = 1
        for nxt in deps[node]:
            if state[nxt] == 1:
                raise ValueError(f"Cyclic dependency detected involving rules {node} -> {nxt}")
            if state[nxt] == 0:
                dfs(nxt, depth + 1)
        state[node] = 2

    for rid in deps:
        if state[rid] == 0:
            dfs(rid)

    return sorted(rules, key=lambda item: int(item["priority"]))


def topological_order_rules(rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order already-validated rules so every dependency precedes its dependents (tie-break by priority)."""
    by_id = {str(r["id"]): r for r in rules}
    depth_memo: dict[str, int] = {}

    def calc_depth(rid: str, stack: set[str]) -> int:
        if rid in depth_memo:
            return depth_memo[rid]
        if rid in stack:
            raise ValueError(f"RULE_DEPENDENCY_CYCLE: {rid}")
        stack.add(rid)
        deps = [str(d) for d in (by_id[rid].get("depends_on") or [])]
        d = 0 if not deps else 1 + max(calc_depth(dep, stack) for dep in deps)
        stack.remove(rid)
        if d > 16:
            raise ValueError(f"RULE_DEPENDENCY_DEPTH_EXCEEDED: {rid} depth={d} > 16")
        depth_memo[rid] = d
        return d

    for rid in by_id:
        calc_depth(rid, set())
    return sorted(rules, key=lambda r: (depth_memo[str(r["id"])], int(r["priority"])))


def _redact_recursive(obj: Any, key: bytes, redacted: set[str], seen: set[int], depth: int) -> Any:
    if depth > _MAX_REDACT_DEPTH:
        return "[REDACTED_MAX_DEPTH]"
    if isinstance(obj, dict):
        oid = id(obj)
        if oid in seen:
            return "[REDACTED_CYCLE]"
        seen.add(oid)
        out: dict[str, Any] = {}
        try:
            for k, v in obj.items():
                sk = str(k)
                if sk in SENSITIVE_AUDIT_FIELDS and v is not None:
                    digest = hmac.new(key, str(v).encode("utf-8"), hashlib.sha256).hexdigest()[:32]
                    out[k] = f"hmac256:{digest}"
                    redacted.add(sk)
                else:
                    out[k] = _redact_recursive(v, key, redacted, seen, depth + 1)
        finally:
            seen.remove(oid)
        return out
    if isinstance(obj, list):
        oid = id(obj)
        if oid in seen:
            return "[REDACTED_CYCLE]"
        seen.add(oid)
        try:
            return [_redact_recursive(item, key, redacted, seen, depth + 1) for item in obj]
        finally:
            seen.remove(oid)
    return obj


def redact_audit_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Recursively pseudonymize sensitive non-model identifiers with keyed HMAC-SHA256."""
    key, _ = _get_audit_hmac_key()
    redacted: set[str] = set()
    cleaned = _redact_recursive(payload, key, redacted, set(), 0)
    return cleaned, sorted(redacted)


def classify_appeal_eligibility(action: str, *, hard_rule_hit: bool) -> AppealEligibility:
    """Distinguish non-appealable hard rule rejects from soft review/gray-zone decisions."""
    if action not in _VALID_ACTIONS:
        raise ValueError(f"UNKNOWN_ACTION: {action!r} not in {sorted(_VALID_ACTIONS)}")
    if action == "approve":
        return "PASS"
    if action == "reject" and hard_rule_hit:
        return "HARD_REJECT_NO_APPEAL"
    return "SOFT_REVIEW_APPEALABLE"
