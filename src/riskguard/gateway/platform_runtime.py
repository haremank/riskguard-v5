"""Enterprise runtime components: Prometheus metrics, real 15m Circuit Breaker evaluator, and Outbox Webhook."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import numpy as np
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

from riskguard.config import load_yaml
from riskguard.db import immediate_tx


class PlatformMetrics:
    """Isolated Prometheus metrics registry (safe across multiple TestClient/app instances)."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.decisions_total = Counter(
            "riskguard_decisions_total",
            "Total risk evaluation decisions by action and kill-switch mode.",
            ["action", "kill_switch_mode"],
            registry=self.registry,
        )
        self.decision_latency_s = Histogram(
            "riskguard_decision_latency_seconds",
            "End-to-end synchronous decision latency in seconds.",
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0),
            registry=self.registry,
        )
        self.http_errors_total = Counter(
            "riskguard_http_5xx_total",
            "Total unhandled HTTP 5xx responses.",
            registry=self.registry,
        )
        self.agent_verifier_total = Counter(
            "riskguard_agent_verifier_total",
            "Case triage verifier outcomes by execution mode and result.",
            ["execution_mode", "result"],
            registry=self.registry,
        )
        self.circuit_breaker_trips_total = Counter(
            "riskguard_circuit_breaker_trips_total",
            "Total automatic circuit breaker mode transitions.",
            ["tier", "new_mode"],
            registry=self.registry,
        )

    def render_prometheus(self) -> bytes:
        return generate_latest(self.registry)


def compute_windowed_stats(
    conn: sqlite3.Connection,
    db_lock: threading.RLock,
    *,
    window_minutes: int = 15,
) -> dict[str, Any]:
    """Compute genuine timestamp-windowed runtime metrics (F-12: excludes kill-switch & rule_miner traces)."""
    cutoff = (datetime.now(UTC) - timedelta(minutes=window_minutes)).isoformat()
    with db_lock:
        dec_rows = conn.execute(
            "SELECT latency_ms, conformal_set, action FROM decisions WHERE created_at >= ?",
            (cutoff,),
        ).fetchall()
        tr_rows = conn.execute(
            """
            SELECT verifier_passed, fallback_used, aida_triggered, execution_mode
            FROM agent_traces
            WHERE created_at >= ?
              AND agent_kind = 'case_triage'
              AND execution_mode IN ('live_llm', 'deterministic_mock', 'fallback_deterministic')
            """,
            (cutoff,),
        ).fetchall()
        n_dec_tot = int(conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0])
        n_ovr_tot = int(conn.execute("SELECT COUNT(*) FROM human_overrides").fetchone()[0])
        n_tr_tot = int(conn.execute("SELECT COUNT(*) FROM agent_traces").fetchone()[0])
        n_rc_tot = int(conn.execute("SELECT COUNT(*) FROM rule_candidates").fetchone()[0])

    lats = [float(r["latency_ms"]) for r in dec_rows]
    empty_cnt = sum(1 for r in dec_rows if r["conformal_set"] == "EMPTY")
    rej_cnt = sum(1 for r in dec_rows if r["action"] == "reject")
    checked_traces = [r for r in tr_rows if r["verifier_passed"] is not None]
    v_pass = sum(1 for r in checked_traces if int(r["verifier_passed"]) == 1)
    fb_cnt = sum(1 for r in tr_rows if int(r["fallback_used"]) == 1)
    aida_cnt = sum(1 for r in tr_rows if int(r["aida_triggered"]) == 1)

    return {
        "window_minutes": window_minutes,
        "window_cutoff_utc": cutoff,
        "window_size": {"decisions": len(dec_rows), "traces": len(tr_rows), "checked_traces": len(checked_traces)},
        "db_counts": {"decisions": n_dec_tot, "overrides": n_ovr_tot, "agent_traces": n_tr_tot, "rule_candidates": n_rc_tot},
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 2) if lats else None,
        "latency_p99_ms": round(float(np.percentile(lats, 99)), 2) if lats else None,
        "empty_set_rate": round(empty_cnt / len(dec_rows), 4) if dec_rows else None,
        "auto_reject_rate": round(rej_cnt / len(dec_rows), 4) if dec_rows else None,
        "agent_verifier_pass_rate": round(v_pass / len(checked_traces), 4) if checked_traces else None,
        "agent_fallback_rate": round(fb_cnt / len(tr_rows), 4) if tr_rows else None,
        "agent_aida_count": aida_cnt,
    }


def evaluate_circuit_breakers(
    conn: sqlite3.Connection,
    db_lock: threading.RLock,
    *,
    kill_switch_path: Any,
    current_mode: str,
    llm_triage_enabled: bool,
    window_minutes: int = 15,
    apply_override: bool = False,
) -> dict[str, Any]:
    """Evaluate kill_switch.yaml p0_realtime_15m thresholds and optionally trip runtime override (F-04)."""
    cfg = load_yaml(kill_switch_path)
    p0 = (cfg.get("circuit_breakers") or {}).get("p0_realtime_15m") or {}
    stats = compute_windowed_stats(conn, db_lock, window_minutes=window_minutes)
    trips: list[dict[str, Any]] = []

    max_p99 = float(p0.get("max_p99_latency_ms", 200.0))
    if stats["latency_p99_ms"] is not None and stats["latency_p99_ms"] > max_p99:
        trips.append({
            "metric": "latency_p99_ms",
            "value": stats["latency_p99_ms"],
            "threshold": max_p99,
            "recommended_mode": "champion_only",
            "disable_llm": False,
        })

    max_empty = float(p0.get("max_conformal_empty_rate", 0.005))
    if stats["empty_set_rate"] is not None and stats["empty_set_rate"] > max_empty:
        trips.append({
            "metric": "empty_set_rate",
            "value": stats["empty_set_rate"],
            "threshold": max_empty,
            "recommended_mode": "champion_only",
            "disable_llm": False,
        })

    min_vpass = float(p0.get("min_agent_verifier_pass_rate", 0.95))
    if (
        stats["agent_verifier_pass_rate"] is not None
        and stats["window_size"]["checked_traces"] >= 5
        and stats["agent_verifier_pass_rate"] < min_vpass
    ):
        trips.append({
            "metric": "agent_verifier_pass_rate",
            "value": stats["agent_verifier_pass_rate"],
            "threshold": min_vpass,
            "recommended_mode": current_mode,
            "disable_llm": True,
        })

    max_fb = float(p0.get("max_llm_fallback_rate", 0.20))
    if (
        stats["agent_fallback_rate"] is not None
        and stats["window_size"]["traces"] >= 5
        and stats["agent_fallback_rate"] > max_fb
    ):
        trips.append({
            "metric": "agent_fallback_rate",
            "value": stats["agent_fallback_rate"],
            "threshold": max_fb,
            "recommended_mode": current_mode,
            "disable_llm": True,
        })

    new_mode = current_mode
    new_llm = llm_triage_enabled
    recorded_events: list[str] = []
    if trips:
        # Escalate conservatively without loosening an existing degraded mode.
        rank = {"normal": 0, "champion_only": 1, "rules_only": 2}
        for t in trips:
            if rank.get(t["recommended_mode"], 0) > rank.get(new_mode, 0):
                new_mode = t["recommended_mode"]
            if t["disable_llm"]:
                new_llm = False
        if apply_override:
            now = datetime.now(UTC).isoformat()
            with db_lock, immediate_tx(conn):
                for t in trips:
                    eid = f"cb_{uuid.uuid4().hex[:12]}"
                    conn.execute(
                        """
                        INSERT INTO circuit_breaker_events (
                            event_id, tier, metric_name, metric_value, threshold_value,
                            previous_mode, new_mode, action_taken, reason, created_at
                        ) VALUES (?, 'p0_realtime_15m', ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            eid,
                            t["metric"],
                            float(t["value"]),
                            float(t["threshold"]),
                            current_mode,
                            new_mode,
                            "disable_llm" if t["disable_llm"] else f"switch_mode:{new_mode}",
                            f"{t['metric']}={t['value']} breached threshold={t['threshold']}",
                            now,
                        ),
                    )
                    recorded_events.append(eid)

    return {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "window_minutes": window_minutes,
        "tripped": bool(trips),
        "trips": trips,
        "previous_mode": current_mode,
        "recommended_mode": new_mode,
        "recommended_llm_triage_enabled": new_llm,
        "applied": bool(apply_override and trips),
        "recorded_event_ids": recorded_events,
        "stats": stats,
    }


def enqueue_outbox_event(
    conn: sqlite3.Connection,
    *,
    event_type: str,
    aggregate_id: str,
    payload: dict[str, Any],
) -> str:
    """Append an enterprise integration event into the transactional outbox table."""
    eid = f"evt_{uuid.uuid4().hex[:16]}"
    now = datetime.now(UTC).isoformat()
    conn.execute(
        """
        INSERT INTO outbox_events (
            event_id, event_type, aggregate_id, payload_json, delivery_status, attempts, created_at, updated_at
        ) VALUES (?, ?, ?, ?, 'pending', 0, ?, ?)
        """,
        (eid, event_type, aggregate_id, json.dumps(payload, ensure_ascii=False, separators=(",", ":")), now, now),
    )
    return eid


def dispatch_pending_outbox(
    conn: sqlite3.Connection,
    db_lock: threading.RLock,
    *,
    webhook_url: str | None = None,
    limit: int = 20,
    timeout_s: float = 5.0,
    max_attempts: int = 5,
    base_backoff_s: float = 10.0,
    lease_seconds: float = 60.0,
) -> dict[str, Any]:
    """Deliver pending/retryable outbox events with atomic lease, pooled HTTP client, exponential backoff & DLQ."""
    target = (webhook_url or os.environ.get("RISKGUARD_WEBHOOK_URL", "")).strip()
    if not target:
        return {"configured": False, "delivered": 0, "failed": 0, "dead_letter": 0, "skipped": 0}
    now_dt = datetime.now(UTC)
    now_iso = now_dt.isoformat()
    now_ts = time.time()
    lease_end = now_ts + lease_seconds
    leased: list[dict[str, Any]] = []
    with db_lock, immediate_tx(conn):
        candidates = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM outbox_events
                WHERE (
                    (delivery_status = 'pending' AND (next_retry_at IS NULL OR next_retry_at <= ?))
                    OR (delivery_status = 'in_progress' AND lease_expires_at IS NOT NULL AND lease_expires_at < ?)
                )
                ORDER BY created_at ASC LIMIT ?
                """,
                (now_iso, now_ts, limit),
            ).fetchall()
        ]
        for r in candidates:
            cur = conn.execute(
                """
                UPDATE outbox_events
                SET delivery_status = 'in_progress', lease_expires_at = ?, updated_at = ?
                WHERE event_id = ? AND delivery_status IN ('pending', 'in_progress')
                """,
                (lease_end, now_iso, r["event_id"]),
            )
            if cur.rowcount == 1:
                leased.append(r)

    delivered = 0
    failed = 0
    dead_letter = 0
    with httpx.Client(timeout=timeout_s) as client:
        for r in leased:
            finish_dt = datetime.now(UTC)
            finish_iso = finish_dt.isoformat()
            next_attempts = int(r["attempts"]) + 1
            try:
                resp = client.post(
                    target,
                    json={
                        "event_id": r["event_id"],
                        "event_type": r["event_type"],
                        "aggregate_id": r["aggregate_id"],
                        "payload": json.loads(r["payload_json"]),
                        "created_at": r["created_at"],
                        "attempt": next_attempts,
                    },
                )
                resp.raise_for_status()
                with db_lock, immediate_tx(conn):
                    conn.execute(
                        """
                        UPDATE outbox_events
                        SET delivery_status='delivered', attempts=?, lease_expires_at=NULL, next_retry_at=NULL, updated_at=?
                        WHERE event_id=?
                        """,
                        (next_attempts, finish_iso, r["event_id"]),
                    )
                delivered += 1
            except (httpx.HTTPError, OSError) as exc:
                err_txt = f"{type(exc).__name__}: {exc}"
                if next_attempts >= max_attempts:
                    new_status = "dead_letter"
                    retry_iso = None
                    dead_letter += 1
                else:
                    new_status = "pending"
                    delay_s = min(base_backoff_s * (2 ** (next_attempts - 1)), 3600.0)
                    retry_iso = (finish_dt + timedelta(seconds=delay_s)).isoformat()
                    failed += 1
                with db_lock, immediate_tx(conn):
                    conn.execute(
                        """
                        UPDATE outbox_events
                        SET delivery_status=?, attempts=?, next_retry_at=?, lease_expires_at=NULL, last_error=?, updated_at=?
                        WHERE event_id=?
                        """,
                        (new_status, next_attempts, retry_iso, err_txt, finish_iso, r["event_id"]),
                    )
    return {
        "configured": True,
        "webhook_url": target,
        "delivered": delivered,
        "failed": failed,
        "dead_letter": dead_letter,
    }
