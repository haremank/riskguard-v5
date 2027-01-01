"""v2.2 Minimal Gray-Zone Investigation Loop MVP (SP-02, SP-03, SP-05).

Design guarantees:
- Single-process SQLite `triage_jobs` + ThreadPoolExecutor(max_workers=1) (no external broker).
- `BEGIN IMMEDIATE` transactions hold <10ms for state flips ONLY (NEVER across LLM HTTP I/O).
- Lease expiration reaper transitions crashed/stale RUNNING jobs -> UNKNOWN for safe idempotent reconciliation.
- Bounded 2 read-only tools over physically read-only SQLite URI (`mode=ro` + `query_only=ON`).
- One-way stateless Skeptic veto: strips ALL free text (only numeric/enum features + SHAP top-k + rule IDs);
  Skeptic can ONLY veto a relaxation down to `manual_review` — NEVER upgrade to `approve`.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sqlite3
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

from riskguard.db import connect_audit_db, connect_readonly_db, immediate_tx

_ACTION_RANK = {"approve": 0, "step_up_cap": 1, "manual_review": 2, "reject": 3}
_ALLOWED_SKEPTIC_CODES = frozenset({
    "HIGH_CAL_PROB",
    "HARD_RULE_CONFLICT",
    "COHORT_RISK_ELEVATED",
    "CONFORMAL_GRAY_ZONE",
    "INSUFFICIENT_MITIGATING_SIGNAL",
    "CLEAR_LOW_RISK",
    "SKEPTIC_FAIL_CLOSED",
})


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def make_job_idempotency_key(decision_id: str, policy_version: str, input_payload: dict[str, Any]) -> tuple[str, str]:
    canon = json.dumps(input_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    in_hash = hashlib.sha256(canon).hexdigest()[:24]
    idem = f"{decision_id}:{policy_version}:{in_hash}"
    return idem, in_hash


def enqueue_triage_job(
    conn: sqlite3.Connection,
    *,
    decision_id: str,
    policy_version: str,
    input_payload: dict[str, Any],
) -> tuple[str, bool]:
    """Idempotently enqueue a gray-zone triage job. Returns (job_id, created_new)."""
    idem, in_hash = make_job_idempotency_key(decision_id, policy_version, input_payload)
    now = _now_iso()
    with immediate_tx(conn):
        existing = conn.execute(
            "SELECT job_id FROM triage_jobs WHERE idempotency_key = ?", (idem,)
        ).fetchone()
        if existing is not None:
            return str(existing["job_id"]), False
        job_id = f"tj_{uuid.uuid4().hex[:16]}"
        conn.execute(
            """
            INSERT INTO triage_jobs (
                job_id, idempotency_key, decision_id, policy_version, input_hash,
                status, lease_expires_at, attempts, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, 'PENDING', NULL, 0, ?, ?)
            """,
            (job_id, idem, decision_id, policy_version, in_hash, now, now),
        )
        return job_id, True


def claim_triage_job(conn: sqlite3.Connection, job_id: str, *, lease_seconds: float = 30.0) -> bool:
    """Atomically claim a PENDING or UNKNOWN job with a bounded lease."""
    now_ts = time.time()
    lease_end = now_ts + lease_seconds
    with immediate_tx(conn):
        cur = conn.execute(
            """
            UPDATE triage_jobs
            SET status = 'RUNNING', lease_expires_at = ?, attempts = attempts + 1, updated_at = ?
            WHERE job_id = ? AND status IN ('PENDING', 'UNKNOWN')
            """,
            (lease_end, _now_iso(), job_id),
        )
        return cur.rowcount == 1


def reap_expired_leases(conn: sqlite3.Connection, *, now_ts: float | None = None) -> int:
    """Transition crashed/stale RUNNING jobs past lease_expires_at -> UNKNOWN."""
    cutoff = time.time() if now_ts is None else now_ts
    with immediate_tx(conn):
        cur = conn.execute(
            """
            UPDATE triage_jobs
            SET status = 'UNKNOWN', lease_expires_at = NULL,
                last_error = COALESCE(last_error, 'LEASE_EXPIRED_REAPED'), updated_at = ?
            WHERE status = 'RUNNING' AND lease_expires_at IS NOT NULL AND lease_expires_at < ?
            """,
            (_now_iso(), cutoff),
        )
        return int(cur.rowcount)


def finish_triage_job(
    conn: sqlite3.Connection,
    job_id: str,
    *,
    status: str,
    result: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    with immediate_tx(conn):
        conn.execute(
            """
            UPDATE triage_jobs
            SET status = ?, lease_expires_at = NULL, result_json = ?, last_error = ?, updated_at = ?
            WHERE job_id = ?
            """,
            (
                status,
                json.dumps(result, ensure_ascii=False) if result is not None else None,
                error,
                _now_iso(),
                job_id,
            ),
        )


def _ro_tool_cohort_stats(ro_conn: sqlite3.Connection, action: str, conformal_set: str) -> dict[str, Any]:
    """Read-only Tool 1: Cohort count & override distribution."""
    row = ro_conn.execute(
        "SELECT COUNT(*) AS n, AVG(challenger_prob) AS avg_p FROM decisions WHERE action = ? AND conformal_set = ?",
        (action, conformal_set),
    ).fetchone()
    ov_rows = ro_conn.execute(
        """
        SELECT o.new_action, COUNT(*) AS cnt
        FROM human_overrides o JOIN decisions d ON o.decision_id = d.decision_id
        WHERE d.action = ? AND d.conformal_set = ?
        GROUP BY o.new_action
        """,
        (action, conformal_set),
    ).fetchall()
    return {
        "cohort_n": int(row["n"] or 0),
        "cohort_avg_prob": round(float(row["avg_p"] or 0.0), 6),
        "overrides": {str(r["new_action"]): int(r["cnt"]) for r in ov_rows},
    }


def _ro_tool_hard_rule_trace(ro_conn: sqlite3.Connection, decision_id: str) -> dict[str, Any]:
    """Read-only Tool 2: Fetch immutable decision snapshot & rule reason codes (NO free text)."""
    row = ro_conn.execute(
        """
        SELECT decision_id, action, conformal_set, champion_score, challenger_prob,
               reason_codes_json, hard_rule_hits_json, policy_version
        FROM decisions WHERE decision_id = ?
        """,
        (decision_id,),
    ).fetchone()
    if row is None:
        return {"found": False}
    return {
        "found": True,
        "decision_id": str(row["decision_id"]),
        "action": str(row["action"]),
        "conformal_set": str(row["conformal_set"]),
        "champion_score": float(row["champion_score"]),
        "challenger_prob": float(row["challenger_prob"]) if row["challenger_prob"] is not None else None,
        "reason_codes": [str(x) for x in json.loads(row["reason_codes_json"])],
        "hard_rule_hits": [str(x) for x in json.loads(row["hard_rule_hits_json"] or "[]")],
        "policy_version": str(row["policy_version"]),
    }


def build_sanitized_skeptic_input(
    rule_trace: dict[str, Any],
    cohort_stats: dict[str, Any],
    shap_top_factors: list[dict[str, Any]],
    proposed_action: str,
) -> dict[str, Any]:
    """Strip ALL applicant/free-text fields; only allow numeric/enum signals + SHAP top-k + rule IDs."""
    safe_shap = [
        {"feature": str(f.get("feature", ""))[:64], "shap_value": float(f.get("shap_value", f.get("value", 0.0)))}
        for f in (shap_top_factors or [])[:5]
        if isinstance(f, dict)
    ]
    return {
        "original_action": str(rule_trace["action"]),
        "proposed_action": str(proposed_action),
        "conformal_set": str(rule_trace["conformal_set"]),
        "challenger_prob": float(rule_trace["challenger_prob"] or 0.0),
        "champion_score": float(rule_trace["champion_score"]),
        "hard_rule_hits": [str(x)[:64] for x in (rule_trace.get("hard_rule_hits") or [])],
        "reason_codes": [str(x)[:64] for x in (rule_trace.get("reason_codes") or [])],
        "cohort_n": int(cohort_stats.get("cohort_n", 0)),
        "cohort_avg_prob": float(cohort_stats.get("cohort_avg_prob", 0.0)),
        "shap_top_factors": safe_shap,
    }


def build_conflict_summary(
    *,
    action: str,
    conformal_set: str,
    hard_rule_hits: list[str],
    reason_codes: list[str],
    checked_rules: list[str] | None = None,
    shap_top_factors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a structured single-case conflict bar comparing top model factors vs hit/unhit rules."""
    hit_set = {str(r) for r in (hard_rule_hits or [])}
    rule_codes = [c for c in (reason_codes or []) if str(c).startswith("RC_RULE_")]
    active_hits = sorted(hit_set | set(rule_codes))
    unhit_rules = sorted(r for r in (checked_rules or []) if r not in active_hits)
    top3_model = [
        {"feature": str(f.get("feature", "")), "shap_value": round(float(f.get("shap_value", 0.0)), 4)}
        for f in (shap_top_factors or [])[:3]
        if isinstance(f, dict)
    ]
    conflict_detected = bool(
        (conformal_set == "{0,1}")
        or (active_hits and action in ("approve", "step_up_cap"))
        or (not active_hits and action in ("manual_review", "reject"))
    )
    return {
        "conflict_detected": conflict_detected,
        "conformal_set": conformal_set,
        "model_top_features": top3_model,
        "hit_rules": active_hits,
        "unhit_rules": unhit_rules,
    }


def run_one_way_skeptic(
    sanitized_payload: dict[str, Any],
    *,
    skeptic_llm: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Stateless one-way Skeptic veto.

    Invariant: Skeptic can ONLY veto a relaxation by preserving `original_action` (NEVER downgrade reject or upgrade to approve).
    Any exception, malformed schema, or unknown code fails closed to `veto_relaxation=True`.
    """
    orig_rank = _ACTION_RANK.get(sanitized_payload["original_action"], 2)
    prop_rank = _ACTION_RANK.get(sanitized_payload["proposed_action"], 2)
    is_relax = prop_rank < orig_rank
    hard_hits = list(sanitized_payload.get("hard_rule_hits") or [])
    prob = float(sanitized_payload.get("challenger_prob") or 0.0)
    gray = sanitized_payload.get("conformal_set") == "{0,1}"

    # Deterministic hard veto floor (LLM cannot override hard rules or high calibrated probability!)
    if hard_hits:
        return {
            "veto_relaxation": True,
            "reason_code": "HARD_RULE_CONFLICT",
            "final_action": sanitized_payload["original_action"],
            "source": "deterministic_floor",
        }
    if is_relax and prob >= 0.15:
        return {
            "veto_relaxation": True,
            "reason_code": "HIGH_CAL_PROB",
            "final_action": sanitized_payload["original_action"],
            "source": "deterministic_floor",
        }

    # Optional stateless LLM skeptic for borderline gray-zone cases (ONLY receives sanitized_payload!)
    if skeptic_llm is not None:
        try:
            raw = skeptic_llm(sanitized_payload)
            if not isinstance(raw, dict) or not isinstance(raw.get("veto_relaxation"), bool):
                raise TypeError("INVALID_SKEPTIC_SCHEMA")
            code = str(raw.get("reason_code") or "SKEPTIC_FAIL_CLOSED")
            if code not in _ALLOWED_SKEPTIC_CODES:
                raise ValueError("INVALID_SKEPTIC_REASON_CODE")
            veto = bool(raw["veto_relaxation"])
            # One-way lock: NEVER permit Skeptic to upgrade/relax beyond original_action!
            final_act = (
                sanitized_payload["original_action"]
                if (veto and is_relax)
                else (sanitized_payload["proposed_action"] if (not veto and is_relax and prob < 0.10 and not gray) else sanitized_payload["original_action"])
            )
            return {
                "veto_relaxation": veto,
                "reason_code": code,
                "final_action": final_act,
                "source": "skeptic_llm",
            }
        except (TypeError, ValueError, KeyError, RuntimeError, TimeoutError, OSError):
            return {
                "veto_relaxation": True,
                "reason_code": "SKEPTIC_FAIL_CLOSED",
                "final_action": sanitized_payload["original_action"],
                "source": "skeptic_fail_closed",
            }

    # Deterministic gray-zone policy when no live LLM is configured: preserve original_action on relaxation!
    if is_relax and gray:
        return {
            "veto_relaxation": True,
            "reason_code": "CONFORMAL_GRAY_ZONE",
            "final_action": sanitized_payload["original_action"],
            "source": "deterministic_mock",
        }
    return {
        "veto_relaxation": False,
        "reason_code": "CLEAR_LOW_RISK" if not is_relax else "INSUFFICIENT_MITIGATING_SIGNAL",
        "final_action": sanitized_payload["original_action"] if is_relax else sanitized_payload["proposed_action"],
        "source": "deterministic_mock",
    }


def execute_gray_zone_investigation(
    db_path: pathlib.Path,
    *,
    decision_id: str,
    policy_version: str,
    proposed_action: str,
    shap_top_factors: list[dict[str, Any]],
    skeptic_llm: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    max_steps: int = 2,
    wall_budget_s: float = 5.0,
) -> dict[str, Any]:
    """Run one idempotent, bounded, lease-protected gray-zone investigation (never holds DB lock during LLM)."""
    t0 = time.perf_counter()
    wconn = connect_audit_db(db_path, init_schema=True)
    try:
        job_id, _ = enqueue_triage_job(
            wconn,
            decision_id=decision_id,
            policy_version=policy_version,
            input_payload={"proposed_action": proposed_action, "n_shap": len(shap_top_factors)},
        )
        if not claim_triage_job(wconn, job_id, lease_seconds=30.0):
            row = wconn.execute("SELECT status, result_json FROM triage_jobs WHERE job_id = ?", (job_id,)).fetchone()
            cached = json.loads(row["result_json"]) if row and row["result_json"] else {}
            return {"job_id": job_id, "idempotent_replay": True, "status": str(row["status"]), **cached}
    finally:
        wconn.close()

    # Read-only investigation tools (physically isolated from writer!)
    rconn = connect_readonly_db(db_path)
    steps_used = 0
    seen_calls: set[str] = set()
    try:
        rule_trace = _ro_tool_hard_rule_trace(rconn, decision_id)
        if not rule_trace.get("found"):
            res = {"decision_id": decision_id, "status": "NOT_FOUND", "final_action": "manual_review", "steps_used": 0}
            wconn = connect_audit_db(db_path, init_schema=False)
            try:
                finish_triage_job(wconn, job_id, status="FAILED", result=res, error="DECISION_NOT_FOUND")
            finally:
                wconn.close()
            return {"job_id": job_id, **res}

        steps_used += 1
        seen_calls.add(f"hard_rule_trace:{decision_id}")
        cohort_stats = {"cohort_n": 0, "cohort_avg_prob": 0.0, "overrides": {}}
        if steps_used < max_steps and (time.perf_counter() - t0) < wall_budget_s:
            key = f"cohort_stats:{rule_trace['action']}:{rule_trace['conformal_set']}"
            if key not in seen_calls:
                seen_calls.add(key)
                cohort_stats = _ro_tool_cohort_stats(rconn, rule_trace["action"], rule_trace["conformal_set"])
                steps_used += 1
    finally:
        rconn.close()

    # Stateless LLM call strictly OUTSIDE any DB transaction/lock!
    sanitized = build_sanitized_skeptic_input(rule_trace, cohort_stats, shap_top_factors, proposed_action)
    skeptic_out = run_one_way_skeptic(sanitized, skeptic_llm=skeptic_llm)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    final_result = {
        "decision_id": decision_id,
        "original_action": rule_trace["action"],
        "proposed_action": proposed_action,
        "final_action": skeptic_out["final_action"],
        "veto_relaxation": skeptic_out["veto_relaxation"],
        "skeptic_reason_code": skeptic_out["reason_code"],
        "skeptic_source": skeptic_out["source"],
        "conformal_set": rule_trace["conformal_set"],
        "cohort_n": cohort_stats["cohort_n"],
        "steps_used": steps_used,
        "elapsed_ms": elapsed_ms,
        "needs_human_review": True,
    }
    wconn = connect_audit_db(db_path, init_schema=False)
    try:
        finish_triage_job(wconn, job_id, status="COMPLETED", result=final_result)
    finally:
        wconn.close()
    return {"job_id": job_id, "idempotent_replay": False, "status": "COMPLETED", **final_result}


class SingleWorkerTriageExecutor:
    """Single-process bounded background executor (ThreadPoolExecutor(max_workers=1), no external broker)."""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rg-triage")

    def submit(self, fn: Callable[..., dict[str, Any]], *args: Any, **kwargs: Any):
        return self._pool.submit(fn, *args, **kwargs)

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)
