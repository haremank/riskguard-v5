"""FastAPI deterministic low-latency decision gateway with idempotency (409), Shadow Logging, Kill Switch, Auth/RBAC & Outbox."""
from __future__ import annotations

import json
import math
import os
import pathlib
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1", "[::1]", "testserver"})
_CTX_INIT_LOCK = threading.RLock()

from riskguard.config import REPO_ROOT, load_yaml
from riskguard.data.shared_features import (
    canonicalize_features,
    compute_feature_sha256,
    transform_single_row,
)
from riskguard.db import connect_audit_db, immediate_tx
from riskguard.gateway.auth import (
    ROLE_ANALYST,
    ROLE_AUDITOR,
    ROLE_OFFICER,
    ROLE_SERVICE,
    authenticate_request,
    is_auth_required,
)
from riskguard.gateway.decision_core import KillSwitchMode, PolicyParams, decide_single
from riskguard.gateway.platform_runtime import (
    PlatformMetrics,
    dispatch_pending_outbox,
    enqueue_outbox_event,
    evaluate_circuit_breakers,
)
from riskguard.gateway.rule_guards import redact_audit_payload
from riskguard.gateway.zen_rules import ZenRuleEngineAdapter
from riskguard.modeling.challenger import MonotoneLightGBMChallenger
from riskguard.modeling.scorecard import PDOScorecard


class EvaluateRequest(BaseModel):
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    request_month: int | None = Field(default=None, ge=0, le=7)
    features: dict[str, Any]
    metadata: dict[str, Any] = Field(default_factory=dict)


ALLOWED_OVERRIDE_REASON_CODES: frozenset[str] = frozenset({
    "VERIFIED_DOCS",
    "FALSE_POSITIVE_RULE",
    "CONFIRMED_FRAUD",
    "HIGH_VALUE_ESCALATION",
    "POLICY_EXCEPTION",
    "OTHER_LEGACY",
})


class OverrideRequest(BaseModel):
    decision_id: str = Field(min_length=1)
    new_action: str = Field(pattern="^(approve|step_up_cap|manual_review|reject)$")
    reviewer_id: str = Field(min_length=1)
    reason_code: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    # Deprecated client field: ignored on write; server inherits policy_version from decisions row.
    policy_rev: str | None = Field(default=None)


class ClaimRequest(BaseModel):
    claimed_by: str = Field(min_length=1, max_length=64)
    lease_seconds: int = Field(default=900, ge=30, le=7200)


class RuleDecisionRequest(BaseModel):
    status: str = Field(pattern="^(approved|rejected)$")
    decided_by: str = Field(min_length=1)
    decided_reason: str = Field(min_length=1)
    approval_nonce: str | None = Field(default=None, min_length=8, max_length=128)


class OutcomeRequest(BaseModel):
    """Delayed ground-truth outcome feedback (chargeback / default / analyst confirmation)."""

    decision_id: str = Field(min_length=1, max_length=128)
    true_label: int = Field(ge=0, le=1)
    loss_amount: float = Field(default=0.0, ge=0.0)
    label_source: str = Field(default="chargeback_feed", min_length=2, max_length=64)
    observed_at: str | None = None
    matured_at: str | None = None

    @field_validator("observed_at", "matured_at")
    @classmethod
    def _validate_iso_ts(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        if not s:
            return None
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC).isoformat()


class OutcomeEventRequest(BaseModel):
    """Append-only event-sourced outcome update (chargebacks, representment wins, reversals, partial recoveries)."""

    event_idempotency_key: str = Field(min_length=1, max_length=128)
    decision_id: str = Field(min_length=1, max_length=128)
    event_type: str = Field(
        pattern="^(chargeback_filed|representment_won|chargeback_reversed|partial_recovery|analyst_relabel|matured_clean)$"
    )
    label_state: int = Field(ge=0, le=1)
    delta_loss_amount: float
    effective_at: str | None = None
    label_source: str = Field(default="chargeback_feed", min_length=2, max_length=64)

    @field_validator("effective_at")
    @classmethod
    def _validate_eff_ts(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        if not s:
            return None
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC).isoformat()


def resolve_active_rules_path(default_path: pathlib.Path | None = None) -> pathlib.Path:
    """Resolve active rules YAML via atomic `configs/rules_active.json` pointer when present."""
    fallback = default_path or (REPO_ROOT / "configs" / "hard_rules_v1.yaml")
    pointer = REPO_ROOT / "configs" / "rules_active.json"
    if not pointer.exists():
        return fallback
    try:
        data = json.loads(pointer.read_text(encoding="utf-8"))
        cand = pathlib.Path(str(data.get("active_rules_path", "")))
        if not cand.is_absolute():
            cand = REPO_ROOT / cand
        if cand.exists():
            return cand
    except (OSError, ValueError, json.JSONDecodeError):
        return fallback
    return fallback


class GatewayContext:
    """Holds loaded models, rule YAML path, kill-switch YAML path, frozen policy, and audit DB."""

    def __init__(
        self,
        *,
        db_path: str | pathlib.Path,
        champion: PDOScorecard | None,
        challenger: MonotoneLightGBMChallenger | None,
        policy: PolicyParams,
        rules_path: pathlib.Path,
        kill_switch_path: pathlib.Path,
        triage_runner: Callable[[dict[str, Any], sqlite3.Connection], dict[str, Any]] | None = None,
    ) -> None:
        self.db_path = pathlib.Path(db_path) if str(db_path) != ":memory:" else ":memory:"
        self.conn = connect_audit_db(db_path, init_schema=True, check_same_thread=False)
        self.db_lock = threading.RLock()
        self.champion = champion
        self.challenger = challenger
        self.policy = policy
        self.rules_path = rules_path
        self.kill_switch_path = kill_switch_path
        self.triage_runner = triage_runner
        self.metrics = PlatformMetrics()
        self._cfg_cache: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
        self._zen_cache: tuple[tuple[int, int], ZenRuleEngineAdapter] | None = None
        self._cfg_lock = threading.RLock()
        self._runtime_override_mode: KillSwitchMode | None = None
        self._runtime_override_llm: bool | None = None
        self._last_data_version: int = -1
        self._manifest_predictor: Any | None = None
        self._load_persisted_runtime_state()

    def _load_persisted_runtime_state(self) -> None:
        with self.db_lock:
            dv_row = self.conn.execute("PRAGMA data_version;").fetchone()
            dv = int(dv_row[0]) if dv_row else 0
            rows = self.conn.execute(
                "SELECT state_key, state_value FROM gateway_runtime_state"
            ).fetchall()
        mode_val: KillSwitchMode | None = None
        llm_val: bool | None = None
        for r in rows:
            k, v = str(r["state_key"]), str(r["state_value"])
            if k == "kill_switch_mode" and v in ("normal", "champion_only", "rules_only"):
                mode_val = v  # type: ignore[assignment]
            elif k == "llm_triage_enabled":
                llm_val = v.lower() == "true"
        self._runtime_override_mode = mode_val
        self._runtime_override_llm = llm_val
        self._last_data_version = dv

    def _sync_runtime_state_if_changed(self) -> None:
        with self.db_lock:
            dv_row = self.conn.execute("PRAGMA data_version;").fetchone()
            dv = int(dv_row[0]) if dv_row else 0
        if dv != self._last_data_version:
            self._load_persisted_runtime_state()

    def clear_runtime_override(self, *, actor: str, reason: str) -> None:
        now_iso = datetime.now(UTC).isoformat()
        prev_mode, _ = self.read_kill_switch()
        with self.db_lock, immediate_tx(self.conn):
            self.conn.execute("DELETE FROM gateway_runtime_state WHERE state_key IN ('kill_switch_mode', 'llm_triage_enabled')")
            self.conn.execute(
                """
                INSERT INTO circuit_breaker_events (
                    event_id, tier, metric_name, metric_value, threshold_value,
                    previous_mode, new_mode, action_taken, reason, created_at
                ) VALUES (?, 'p0_realtime_15m', 'manual_reset', NULL, NULL, ?, 'yaml_default', 'reset_override', ?, ?)
                """,
                (f"cb_{uuid.uuid4().hex[:16]}", prev_mode, f"{actor}: {reason}", now_iso),
            )
            enqueue_outbox_event(
                self.conn,
                event_type="KillSwitchReset",
                aggregate_id="gateway_runtime_state",
                payload={"actor": actor, "reason": reason, "previous_mode": prev_mode},
            )
        self._runtime_override_mode = None
        self._runtime_override_llm = None
        self._last_data_version = -1

    def _effective_rules_path(self) -> pathlib.Path:
        """Dynamically follow `configs/rules_active.json` pointer when running against repo default."""
        default_rules = REPO_ROOT / "configs" / "hard_rules_v1.yaml"
        pointer = REPO_ROOT / "configs" / "rules_active.json"
        if pointer.exists():
            return resolve_active_rules_path(self.rules_path)
        return self.rules_path if self.rules_path.exists() else default_rules

    def persist_runtime_override(self, mode: KillSwitchMode, llm_enabled: bool) -> None:
        now_iso = datetime.now(UTC).isoformat()
        with self.db_lock, immediate_tx(self.conn):
            for k, v in (
                ("kill_switch_mode", str(mode)),
                ("llm_triage_enabled", "true" if llm_enabled else "false"),
            ):
                self.conn.execute(
                    """
                    INSERT INTO gateway_runtime_state (state_key, state_value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(state_key) DO UPDATE SET
                        state_value = excluded.state_value,
                        updated_at = excluded.updated_at
                    """,
                    (k, v, now_iso),
                )
        self._runtime_override_mode = mode
        self._runtime_override_llm = llm_enabled

    def _read_yaml_cached(self, path: pathlib.Path) -> dict[str, Any]:
        """F-11: mtime/size-keyed in-memory YAML cache to eliminate per-request disk parsing."""
        st = path.stat()
        sig = (st.st_mtime_ns, st.st_size)
        key = str(path)
        with self._cfg_lock:
            hit = self._cfg_cache.get(key)
            if hit is not None and hit[0] == sig:
                return hit[1]
        parsed = load_yaml(path)
        with self._cfg_lock:
            self._cfg_cache[key] = (sig, parsed)
        return parsed

    def read_kill_switch(self) -> tuple[KillSwitchMode, bool]:
        self._sync_runtime_state_if_changed()
        cfg = self._read_yaml_cached(self.kill_switch_path)
        mode = str(cfg.get("mode", "normal"))
        if mode not in ("normal", "champion_only", "rules_only"):
            mode = "rules_only"
        llm_enabled = bool(cfg.get("llm_triage_enabled", False))
        if self._runtime_override_mode is not None:
            mode = self._runtime_override_mode
        if self._runtime_override_llm is not None:
            llm_enabled = self._runtime_override_llm
        return mode, llm_enabled  # type: ignore[return-value]

    def read_rules(self) -> dict[str, Any]:
        return self._read_yaml_cached(self._effective_rules_path())

    def get_zen_adapter(self) -> ZenRuleEngineAdapter:
        """Return mtime/size-cached GoRules ZenEngine adapter (follows rules_active.json pointer)."""
        eff_path = self._effective_rules_path()
        st = eff_path.stat()
        sig = (st.st_mtime_ns, st.st_size)
        with self._cfg_lock:
            if self._zen_cache is not None and self._zen_cache[0] == sig:
                return self._zen_cache[1]
            adapter = ZenRuleEngineAdapter(self._read_yaml_cached(eff_path))
            self._zen_cache = (sig, adapter)
            return adapter


def _build_default_triage_runner(
    champion: PDOScorecard,
    challenger: MonotoneLightGBMChallenger,
    db_lock: threading.RLock | None = None,
) -> Callable[[dict[str, Any], sqlite3.Connection], dict[str, Any]]:
    """Bind the read-only case triage agent (passes db_lock so LLM HTTP I/O runs strictly unlocked)."""
    def _runner(decision_row: dict[str, Any], conn: sqlite3.Connection) -> dict[str, Any]:
        from riskguard.agents.case_triage_agent import run_case_triage

        return run_case_triage(
            str(decision_row["decision_id"]),
            conn,
            champion,
            challenger,
            db_lock=db_lock,
            use_live_env_llm=True,
        )

    return _runner


def load_default_context(
    db_path: str | pathlib.Path | None = None,
    frozen_policy_path: pathlib.Path | None = None,
) -> GatewayContext:
    from riskguard.gateway.replay_cli import load_policy_bundle

    env_fp = os.environ.get("RISKGUARD_POLICY_PATH", "").strip()
    v2_path = REPO_ROOT / "reports" / "frozen_policy_m6_v2.json"
    v1_path = REPO_ROOT / "reports" / "frozen_policy_m6.json"
    fp_path = frozen_policy_path or (pathlib.Path(env_fp) if env_fp else (v2_path if v2_path.exists() else v1_path))
    champion, challenger, policy, _ = load_policy_bundle(fp_path)
    target_db = db_path or (REPO_ROOT / "reports" / "artifacts" / "riskguard_audit.db")
    ctx = GatewayContext(
        db_path=target_db,
        champion=champion,
        challenger=challenger,
        policy=policy,
        rules_path=resolve_active_rules_path(REPO_ROOT / "configs" / "hard_rules_v1.yaml"),
        kill_switch_path=REPO_ROOT / "configs" / "kill_switch.yaml",
    )
    ctx.triage_runner = _build_default_triage_runner(champion, challenger, db_lock=ctx.db_lock)
    return ctx


def _row_to_response(row: sqlite3.Row, *, idempotent_replay: bool, redacted_fields: list[str] | None = None) -> dict[str, Any]:
    keys = set(row.keys())
    hard_hits_raw = row["hard_rule_hits_json"] if "hard_rule_hits_json" in keys else None
    shadow_hits_raw = row["shadow_rule_hits_json"] if "shadow_rule_hits_json" in keys else None
    return {
        "decision_id": row["decision_id"],
        "idempotency_key": row["idempotency_key"],
        "idempotent_replay": idempotent_replay,
        "feature_sha256": row["feature_sha256"],
        "model_version": row["model_version"],
        "rule_version": row["rule_version"],
        "policy_version": row["policy_version"],
        "prompt_version": row["prompt_version"],
        "champion_score": float(row["champion_score"]),
        "champion_prob": float(row["champion_prob"]) if ("champion_prob" in keys and row["champion_prob"] is not None) else None,
        "challenger_prob": float(row["challenger_prob"]) if row["challenger_prob"] is not None else None,
        "conformal_set": row["conformal_set"],
        "action": row["action"],
        "limit_multiplier": float(row["limit_multiplier"]),
        "effective_limit": float(row["effective_limit"]) if ("effective_limit" in keys and row["effective_limit"] is not None) else None,
        "appeal_eligibility": row["appeal_eligibility"] if "appeal_eligibility" in keys else None,
        "priority_level": row["priority_level"] if "priority_level" in keys else None,
        "hard_rule_hits": json.loads(hard_hits_raw) if hard_hits_raw else [],
        "shadow_rule_hits": json.loads(shadow_hits_raw) if shadow_hits_raw else [],
        "reason_codes": json.loads(row["reason_codes_json"]),
        "kill_switch_mode": row["kill_switch_mode"],
        "latency_ms": float(row["latency_ms"]),
        "trace_id": row["trace_id"],
        "needs_llm_triage": row["action"] == "manual_review",
        "redacted_fields": redacted_fields or [],
        "created_at": row["created_at"],
    }


def create_app(ctx: GatewayContext | None = None) -> FastAPI:
    from riskguard.gateway.dashboard_routes import create_dashboard_router

    app = FastAPI(title="RiskGuard v7.2.0 Decision Gateway", version="7.2.0")
    app.state.ctx = ctx
    app.include_router(create_dashboard_router())

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next: Callable[..., Any]) -> Response:
        # Configurable Origin CSRF guard on mutating HTTP verbs (defaults to loopback).
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            origin = request.headers.get("origin")
            if origin:
                extra_origins = {
                    h.strip().lower()
                    for h in os.environ.get("RISKGUARD_ALLOWED_ORIGINS", "").split(",")
                    if h.strip()
                }
                allowed_hosts = _LOOPBACK_HOSTS | extra_origins
                origin_host = (urlparse(origin).hostname or "").lower()
                if origin_host not in allowed_hosts:
                    return JSONResponse(status_code=403, content={"detail": "CSRF_ORIGIN_BLOCKED"})
        try:
            resp = await call_next(request)
        except Exception:
            if app.state.ctx is not None:
                app.state.ctx.metrics.http_errors_total.inc()
            raise
        if resp.status_code >= 500 and app.state.ctx is not None:
            app.state.ctx.metrics.http_errors_total.inc()
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path in ("/", "/dashboard"):
            resp.headers["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self'; style-src 'self'; "
                "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
                "base-uri 'self'; frame-ancestors 'none'"
            )
        if request.url.path.startswith("/v1/"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    def get_ctx() -> GatewayContext:
        if app.state.ctx is not None:
            return app.state.ctx
        with _CTX_INIT_LOCK:
            if app.state.ctx is None:
                app.state.ctx = load_default_context()
        return app.state.ctx

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics(request: Request) -> Response:
        c = get_ctx()
        authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_SERVICE, ROLE_OFFICER, ROLE_AUDITOR}),
            revocation_conn=c.conn,
            revocation_lock=c.db_lock,
        )
        return Response(content=c.metrics.render_prometheus(), media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        c = get_ctx()
        mode, llm_enabled = c.read_kill_switch()
        with c.db_lock:
            fk = int(c.conn.execute("PRAGMA foreign_keys;").fetchone()[0])
        return {
            "status": "ok",
            "kill_switch_mode": mode,
            "llm_triage_enabled": llm_enabled,
            "auth_required": is_auth_required(),
            "model_version": c.policy.model_version,
            "policy_version": c.policy.policy_version,
            "foreign_keys_enabled": fk == 1,
        }

    @app.post("/v1/risk/evaluate")
    def evaluate(
        req: EvaluateRequest,
        request: Request,
        response: Response,
        idempotency_key_hdr: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        c = get_ctx()
        authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_SERVICE, ROLE_ANALYST, ROLE_OFFICER}),
            revocation_conn=c.conn,
            revocation_lock=c.db_lock,
        )
        t0 = time.perf_counter()
        idem_key = (idempotency_key_hdr or req.idempotency_key or "").strip()
        if not idem_key:
            raise HTTPException(status_code=400, detail="Missing Idempotency-Key header or body.idempotency_key")

        # Redact any non-model raw identifiers before hashing/storage (HMAC-SHA256).
        clean_raw, redacted_fields = redact_audit_payload(req.features)
        try:
            transformed = transform_single_row(clean_raw, include_protected=False)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=f"INVALID_FEATURE_INPUT: {exc}") from exc
        canon = canonicalize_features(transformed)
        feat_sha = compute_feature_sha256(transformed)

        with c.db_lock:
            existing = c.conn.execute(
                "SELECT * FROM decisions WHERE idempotency_key = ?", (idem_key,)
            ).fetchone()
        if existing is not None:
            if existing["feature_sha256"] != feat_sha:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": "IDEMPOTENCY_CONFLICT",
                        "message": "Same idempotency_key reused with different feature_sha256 payload.",
                        "idempotency_key": idem_key,
                        "existing_feature_sha256": existing["feature_sha256"],
                        "incoming_feature_sha256": feat_sha,
                    },
                )
            response.headers["X-Idempotent-Replay"] = "true"
            return _row_to_response(existing, idempotent_replay=True, redacted_fields=redacted_fields)

        mode, _ = c.read_kill_switch()
        rule_cfg = c.read_rules()
        if c.champion is None or c.challenger is None:
            raise HTTPException(status_code=503, detail="DEFAULT_MODELS_NOT_CONFIGURED")

        # Synchronous Shadow Logging: always compute Champion score & Challenger probability for audit!
        champ_res = c.champion.predict_single(transformed, top_k_reasons=3)
        chall_res = c.challenger.predict_single(transformed, include_shap=False)
        dec = decide_single(
            features=transformed,
            champion_prob=champ_res["prob"],
            challenger_prob=chall_res["prob"],
            rule_config=rule_cfg,
            policy=c.policy,
            kill_switch_mode=mode,
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        decision_id = f"dec_{uuid.uuid4().hex[:16]}"
        trace_id = f"tr_{uuid.uuid4().hex[:16]}"
        created_at = datetime.now(UTC).isoformat()

        # Persist canonical model features + full decision contract fields for exact idempotent replay (F-10).
        features_json = json.dumps(canon, sort_keys=True, separators=(",", ":"), allow_nan=False)
        champ_prob_r = round(champ_res["prob"], 10)
        champ_score_r = round(champ_res["score"], 8)
        chall_prob_r = round(chall_res["prob"], 10)
        if not (math.isfinite(champ_score_r) and math.isfinite(champ_prob_r) and math.isfinite(chall_prob_r)):
            raise HTTPException(status_code=500, detail="NON_FINITE_MODEL_OUTPUT")
        hard_hits_json = json.dumps(dec.hard_rule_hits, ensure_ascii=True)
        shadow_hits_json = json.dumps(dec.shadow_rule_hits, ensure_ascii=True)
        raw_lim = transformed.get("proposed_credit_limit")
        amount_proxy = float(raw_lim) if isinstance(raw_lim, (int, float)) and not isinstance(raw_lim, bool) and math.isfinite(float(raw_lim)) else None
        try:
            with c.db_lock, immediate_tx(c.conn):
                c.conn.execute(
                    """
                    INSERT INTO decisions (
                        decision_id, idempotency_key, request_month, features_json, feature_sha256,
                        model_version, rule_version, policy_version, prompt_version,
                        champion_score, champion_prob, challenger_prob, conformal_set, action,
                        limit_multiplier, effective_limit, appeal_eligibility, priority_level,
                        hard_rule_hits_json, shadow_rule_hits_json, reason_codes_json, kill_switch_mode,
                        latency_ms, trace_id, amount_proxy, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        decision_id,
                        idem_key,
                        req.request_month,
                        features_json,
                        feat_sha,
                        c.policy.model_version,
                        dec.rule_version,
                        c.policy.policy_version,
                        c.policy.prompt_version,
                        champ_score_r,
                        champ_prob_r,
                        chall_prob_r,
                        dec.conformal_set,
                        dec.action,
                        dec.limit_multiplier,
                        dec.effective_limit,
                        dec.appeal_eligibility,
                        dec.priority_level,
                        hard_hits_json,
                        shadow_hits_json,
                        json.dumps(dec.reason_codes, ensure_ascii=True),
                        mode,
                        latency_ms,
                        trace_id,
                        amount_proxy,
                        created_at,
                    ),
                )
                if dec.action != "approve":
                    enqueue_outbox_event(
                        c.conn,
                        event_type="DecisionFlagged",
                        aggregate_id=decision_id,
                        payload={
                            "decision_id": decision_id,
                            "action": dec.action,
                            "conformal_set": dec.conformal_set,
                            "policy_version": c.policy.policy_version,
                            "appeal_eligibility": dec.appeal_eligibility,
                        },
                    )
        except sqlite3.IntegrityError as exc:
            if "idempotency_key" not in str(exc):
                raise HTTPException(status_code=500, detail=f"AUDIT_DB_INTEGRITY_ERROR: {exc}") from exc
            with c.db_lock:
                row = c.conn.execute(
                    "SELECT * FROM decisions WHERE idempotency_key = ?", (idem_key,)
                ).fetchone()
            if row is not None and row["feature_sha256"] == feat_sha:
                response.headers["X-Idempotent-Replay"] = "true"
                return _row_to_response(row, idempotent_replay=True, redacted_fields=redacted_fields)
            raise HTTPException(status_code=409, detail="IDEMPOTENCY_CONFLICT") from exc

        c.metrics.decisions_total.labels(action=dec.action, kill_switch_mode=mode).inc()
        c.metrics.decision_latency_s.observe(latency_ms / 1000.0)

        with c.db_lock:
            saved = c.conn.execute(
                "SELECT * FROM decisions WHERE decision_id = ?", (decision_id,)
            ).fetchone()
        return _row_to_response(saved, idempotent_replay=False, redacted_fields=redacted_fields)

    @app.post("/v1/risk/cases/{decision_id}/triage")
    def triage_case(decision_id: str, request: Request) -> dict[str, Any]:
        c = get_ctx()
        authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_SERVICE, ROLE_ANALYST, ROLE_OFFICER}),
            revocation_conn=c.conn,
            revocation_lock=c.db_lock,
        )
        with c.db_lock:
            row = c.conn.execute("SELECT * FROM decisions WHERE decision_id = ?", (decision_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Decision not found: {decision_id}")

        # Low-risk approve: 0-cost deterministic fast close (no LLM call!)
        if row["action"] == "approve":
            return {
                "decision_id": decision_id,
                "llm_called": False,
                "fast_closed": True,
                "needs_human_review": False,
                "summary": "Auto-approved low-risk application; skipped LLM triage (0 cost).",
            }

        _, llm_enabled = c.read_kill_switch()
        if not llm_enabled or c.triage_runner is None:
            # F-12: record execution_mode='kill_switch_disabled' & verifier_passed=NULL so KPI is never polluted!
            fallback_payload = {
                "decision_id": decision_id,
                "recommended_action": row["action"],
                "needs_human_review": True,
                "fallback_used": True,
                "summary": "LLM triage disabled or unavailable; routed directly to human queue.",
            }
            span_id = f"sp_{uuid.uuid4().hex[:16]}"
            with c.db_lock, immediate_tx(c.conn):
                c.conn.execute(
                    """
                    INSERT INTO agent_traces (
                        span_id, trace_id, decision_id, agent_kind, gen_ai_system, gen_ai_model,
                        execution_mode, tool_calls_json, aida_triggered, verifier_passed, verifier_errors,
                        output_json, fallback_used, created_at
                    ) VALUES (?, ?, ?, 'case_triage', 'deterministic', 'kill-switch-fallback',
                              'kill_switch_disabled', '[]', 0, NULL, NULL, ?, 1, ?)
                    """,
                    (span_id, row["trace_id"], decision_id, json.dumps(fallback_payload), datetime.now(UTC).isoformat()),
                )
            return fallback_payload

        # CRITICAL: do NOT hold c.db_lock while executing external LLM HTTP I/O inside triage_runner!
        out = c.triage_runner(dict(row), c.conn)
        res_lbl = "pass" if out.get("verifier_passed") else "fail_closed"
        c.metrics.agent_verifier_total.labels(execution_mode=str(out.get("gen_ai_system", "unknown")), result=res_lbl).inc()
        return out

    @app.post("/v1/risk/overrides")
    def create_override(req: OverrideRequest, request: Request) -> dict[str, Any]:
        c = get_ctx()
        principal = authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_ANALYST, ROLE_OFFICER}),
            revocation_conn=c.conn,
            revocation_lock=c.db_lock,
        )
        if req.reason_code not in ALLOWED_OVERRIDE_REASON_CODES:
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "INVALID_REASON_CODE",
                    "allowed": sorted(ALLOWED_OVERRIDE_REASON_CODES),
                },
            )
        effective_reviewer = principal.subject if is_auth_required() else req.reviewer_id
        with c.db_lock, immediate_tx(c.conn):
            dec = c.conn.execute(
                "SELECT * FROM decisions WHERE decision_id = ?",
                (req.decision_id,),
            ).fetchone()
            if dec is None:
                raise HTTPException(status_code=404, detail=f"Decision not found: {req.decision_id}")
            # F-06: block overriding non-appealable hard rule rejects (sqlite3.Row requires .keys())!
            appeal_elig = dec["appeal_eligibility"] if "appeal_eligibility" in dec.keys() else None  # noqa: SIM118
            if appeal_elig == "HARD_REJECT_NO_APPEAL":
                raise HTTPException(
                    status_code=409,
                    detail="HARD_REJECT_OVERRIDE_FORBIDDEN: non-appealable P0 hard rule reject cannot be overridden.",
                )
            # F-06/v6.3: chain old_action ONLY from finalized (approved) overrides!
            prev_ovr = c.conn.execute(
                """
                SELECT new_action FROM human_overrides
                WHERE decision_id = ? AND pending_second_approval = 0
                ORDER BY created_at DESC, rowid DESC LIMIT 1
                """,
                (req.decision_id,),
            ).fetchone()
            old_action = str(prev_ovr["new_action"]) if prev_ovr is not None else str(dec["action"])
            rank = {"approve": 0, "step_up_cap": 1, "manual_review": 2, "reject": 3}
            chall_p = float(dec["challenger_prob"] or 0.0)
            pending_second = 1 if (
                rank.get(req.new_action, 2) < rank.get(old_action, 2)
                and (old_action == "reject" or chall_p >= c.policy.tau_rev)
            ) else 0
            inherited_policy_rev = str(dec["policy_version"])
            override_id = f"ovr_{uuid.uuid4().hex[:16]}"
            created_at = datetime.now(UTC).isoformat()
            c.conn.execute(
                """
                INSERT INTO human_overrides (
                    override_id, decision_id, old_action, new_action, reviewer_id,
                    reason_code, reason, pending_second_approval, policy_rev, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    override_id, req.decision_id, old_action, req.new_action, effective_reviewer,
                    req.reason_code, req.reason, pending_second, inherited_policy_rev, created_at,
                ),
            )
            enqueue_outbox_event(
                c.conn,
                event_type="OverridePendingSecondApproval" if pending_second else "OverrideApplied",
                aggregate_id=override_id,
                payload={
                    "override_id": override_id,
                    "decision_id": req.decision_id,
                    "old_action": old_action,
                    "new_action": req.new_action,
                    "reviewer_id": effective_reviewer,
                    "reason_code": req.reason_code,
                    "pending_second_approval": bool(pending_second),
                    "policy_rev": inherited_policy_rev,
                },
            )
        return {
            "override_id": override_id,
            "decision_id": req.decision_id,
            "old_action": old_action,
            "new_action": req.new_action,
            "reviewer_id": effective_reviewer,
            "reason_code": req.reason_code,
            "pending_second_approval": bool(pending_second),
            "policy_rev": inherited_policy_rev,
            "append_only": True,
            "created_at": created_at,
        }

    @app.post("/v1/risk/overrides/{override_id}/approve-second")
    def approve_second_override(override_id: str, request: Request) -> dict[str, Any]:
        """Four-eyes confirmation for pending_second_approval overrides (append-only immutable ledger)."""
        c = get_ctx()
        principal = authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_OFFICER}),
            revocation_conn=c.conn,
            revocation_lock=c.db_lock,
        )
        second_actor = principal.subject if is_auth_required() else "second_risk_officer"
        with c.db_lock, immediate_tx(c.conn):
            orig = c.conn.execute(
                "SELECT * FROM human_overrides WHERE override_id = ?",
                (override_id,),
            ).fetchone()
            if orig is None:
                raise HTTPException(status_code=404, detail=f"Override not found: {override_id}")
            if int(orig["pending_second_approval"]) != 1:
                raise HTTPException(status_code=409, detail="OVERRIDE_NOT_PENDING_SECOND_APPROVAL")
            if is_auth_required() and str(orig["reviewer_id"]) == second_actor:
                raise HTTPException(status_code=409, detail="FOUR_EYES_SELF_APPROVAL_FORBIDDEN")
            marker = f"SECOND_APPROVAL:{override_id}"
            dup = c.conn.execute(
                "SELECT override_id FROM human_overrides WHERE decision_id = ? AND reason = ? LIMIT 1",
                (orig["decision_id"], marker),
            ).fetchone()
            if dup is not None:
                raise HTTPException(status_code=409, detail="SECOND_APPROVAL_ALREADY_RECORDED")
            new_id = f"ovr_{uuid.uuid4().hex[:16]}"
            created_at = datetime.now(UTC).isoformat()
            c.conn.execute(
                """
                INSERT INTO human_overrides (
                    override_id, decision_id, old_action, new_action, reviewer_id,
                    reason_code, reason, pending_second_approval, policy_rev, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    new_id, orig["decision_id"], orig["old_action"], orig["new_action"],
                    second_actor, orig["reason_code"], marker, orig["policy_rev"], created_at,
                ),
            )
            enqueue_outbox_event(
                c.conn,
                event_type="OverrideApplied",
                aggregate_id=new_id,
                payload={
                    "override_id": new_id,
                    "original_override_id": override_id,
                    "decision_id": str(orig["decision_id"]),
                    "old_action": str(orig["old_action"]),
                    "new_action": str(orig["new_action"]),
                    "first_reviewer_id": str(orig["reviewer_id"]),
                    "second_approver_id": second_actor,
                    "reason_code": str(orig["reason_code"]),
                    "pending_second_approval": False,
                    "policy_rev": str(orig["policy_rev"]),
                },
            )
        return {
            "override_id": new_id,
            "original_override_id": override_id,
            "decision_id": str(orig["decision_id"]),
            "new_action": str(orig["new_action"]),
            "second_approver_id": second_actor,
            "pending_second_approval": False,
            "created_at": created_at,
        }

    @app.post("/v1/risk/cases/{decision_id}/claim")
    def claim_case(decision_id: str, req: ClaimRequest, request: Request) -> dict[str, Any]:
        """Atomically acquire a time-bounded soft lock so two analysts do not double-review a gray-zone case."""
        c = get_ctx()
        principal = authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_ANALYST, ROLE_OFFICER}),
            revocation_conn=c.conn,
            revocation_lock=c.db_lock,
        )
        actor = principal.subject if is_auth_required() else req.claimed_by
        now_ts = time.time()
        lease_end = now_ts + float(req.lease_seconds)
        now_iso = datetime.now(UTC).isoformat()
        with c.db_lock, immediate_tx(c.conn):
            exists = c.conn.execute("SELECT 1 FROM decisions WHERE decision_id = ?", (decision_id,)).fetchone()
            if exists is None:
                raise HTTPException(status_code=404, detail=f"Decision not found: {decision_id}")
            cur = c.conn.execute("SELECT claimed_by, lease_expires_at FROM case_claims WHERE decision_id = ?", (decision_id,)).fetchone()
            if cur is not None and float(cur["lease_expires_at"]) > now_ts and str(cur["claimed_by"]) != actor:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": "CASE_ALREADY_CLAIMED",
                        "claimed_by": str(cur["claimed_by"]),
                        "lease_expires_at": float(cur["lease_expires_at"]),
                    },
                )
            c.conn.execute(
                """
                INSERT INTO case_claims (decision_id, claimed_by, lease_expires_at, claimed_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(decision_id) DO UPDATE SET
                    claimed_by = excluded.claimed_by,
                    lease_expires_at = excluded.lease_expires_at,
                    claimed_at = excluded.claimed_at
                """,
                (decision_id, actor, lease_end, now_iso),
            )
        return {
            "decision_id": decision_id,
            "claimed_by": actor,
            "lease_expires_at": lease_end,
            "claimed_at": now_iso,
        }

    @app.post("/v1/risk/cases/{decision_id}/release")
    def release_case(decision_id: str, request: Request) -> dict[str, Any]:
        c = get_ctx()
        principal = authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_ANALYST, ROLE_OFFICER}),
            revocation_conn=c.conn,
            revocation_lock=c.db_lock,
        )
        actor = principal.subject if is_auth_required() else None
        with c.db_lock, immediate_tx(c.conn):
            cur = c.conn.execute("SELECT claimed_by FROM case_claims WHERE decision_id = ?", (decision_id,)).fetchone()
            if cur is None:
                return {"decision_id": decision_id, "released": False}
            if actor is not None and str(cur["claimed_by"]) != actor and principal.role != ROLE_OFFICER:
                raise HTTPException(status_code=403, detail="CLAIM_RELEASE_FORBIDDEN")
            c.conn.execute("DELETE FROM case_claims WHERE decision_id = ?", (decision_id,))
        return {"decision_id": decision_id, "released": True}

    @app.post("/v1/risk/rule-candidates/import-archive")
    def import_archived_rule_candidates(request: Request) -> dict[str, Any]:
        """Explicitly copy read-only archived candidates into gateway_db as pending_human_approval."""
        c = get_ctx()
        authenticate_request(request, allowed_roles=frozenset({ROLE_OFFICER}), revocation_conn=c.conn, revocation_lock=c.db_lock)
        archive_db = REPO_ROOT / "reports" / "artifacts" / "eval_harness.db"
        if not archive_db.exists():
            raise HTTPException(status_code=404, detail="eval_harness archive DB not found")
        ro_uri = f"file:{archive_db.as_posix()}?mode=ro"
        ro_conn = sqlite3.connect(ro_uri, uri=True)
        ro_conn.row_factory = sqlite3.Row
        try:
            rows = [dict(r) for r in ro_conn.execute("SELECT * FROM rule_candidates").fetchall()]
        finally:
            ro_conn.close()
        imported: list[str] = []
        skipped: list[dict[str, str]] = []
        with c.db_lock, immediate_tx(c.conn):
            for r in rows:
                exists = c.conn.execute("SELECT 1 FROM rule_candidates WHERE rule_id = ?", (r["rule_id"],)).fetchone()
                if exists:
                    skipped.append({"rule_id": r["rule_id"], "reason": "already_exists"})
                    continue
                try:
                    c.conn.execute(
                        """
                        INSERT INTO rule_candidates (
                            rule_id, rule_version, expression_yaml, expression_sha256,
                            source_month, sandbox_month, m6_delta_recall, m6_delta_fpr, m6_jaccard_max,
                            status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_human_approval')
                        """,
                        (
                            r["rule_id"], r["rule_version"], r["expression_yaml"], r["expression_sha256"],
                            r["source_month"], r["sandbox_month"], r["m6_delta_recall"], r["m6_delta_fpr"],
                            r["m6_jaccard_max"],
                        ),
                    )
                    imported.append(str(r["rule_id"]))
                except sqlite3.IntegrityError as exc:
                    skipped.append({"rule_id": str(r["rule_id"]), "reason": str(exc)})
        return {"imported": imported, "skipped": skipped}

    @app.post("/v1/risk/rule-candidates/{rule_id}/decide")
    def decide_rule_candidate(rule_id: str, req: RuleDecisionRequest, request: Request) -> dict[str, Any]:
        """Human-only approve/reject transition protected by SQLite Refusal Safety, nonces & approved-immutability."""
        c = get_ctx()
        principal = authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_OFFICER}),
            revocation_conn=c.conn,
            revocation_lock=c.db_lock,
        )
        effective_actor = principal.subject if is_auth_required() else req.decided_by
        decided_at = datetime.now(UTC).isoformat()
        with c.db_lock, immediate_tx(c.conn):
            if req.approval_nonce:
                try:
                    c.conn.execute(
                        "INSERT INTO approval_nonces (nonce, rule_id, actor_sub, used_at) VALUES (?, ?, ?, ?)",
                        (req.approval_nonce, rule_id, effective_actor, decided_at),
                    )
                except sqlite3.IntegrityError as exc:
                    raise HTTPException(status_code=409, detail="APPROVAL_NONCE_REPLAY") from exc
            row = c.conn.execute("SELECT * FROM rule_candidates WHERE rule_id = ?", (rule_id,)).fetchone()
            if row is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Rule candidate {rule_id} not in gateway_db (import from archive first if read-only).",
                )
            try:
                c.conn.execute(
                    """
                    UPDATE rule_candidates
                    SET status = ?, decided_by = ?, decided_reason = ?, decided_at = ?
                    WHERE rule_id = ?
                    """,
                    (req.status, effective_actor, req.decided_reason, decided_at, rule_id),
                )
                enqueue_outbox_event(
                    c.conn,
                    event_type="RuleCandidateDecided",
                    aggregate_id=rule_id,
                    payload={"rule_id": rule_id, "status": req.status, "decided_by": effective_actor},
                )
            except sqlite3.IntegrityError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            updated = c.conn.execute("SELECT * FROM rule_candidates WHERE rule_id = ?", (rule_id,)).fetchone()
        return dict(updated)

    @app.post("/v1/platform/circuit-breakers/evaluate")
    def run_circuit_breakers(request: Request, apply_override: bool = False, window_minutes: int = 15) -> dict[str, Any]:
        """Evaluate P0 15m circuit breakers from kill_switch.yaml and optionally trip runtime degradation."""
        c = get_ctx()
        principal = authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_OFFICER, ROLE_AUDITOR}),
            revocation_conn=c.conn,
            revocation_lock=c.db_lock,
        )
        if apply_override and principal.role != ROLE_OFFICER:
            raise HTTPException(status_code=403, detail="FORBIDDEN_ROLE: apply_override requires risk_officer")
        cur_mode, cur_llm = c.read_kill_switch()
        res = evaluate_circuit_breakers(
            c.conn,
            c.db_lock,
            kill_switch_path=c.kill_switch_path,
            current_mode=cur_mode,
            llm_triage_enabled=cur_llm,
            window_minutes=max(1, min(window_minutes, 1440)),
            apply_override=apply_override,
        )
        if res["applied"]:
            c.persist_runtime_override(res["recommended_mode"], bool(res["recommended_llm_triage_enabled"]))
            c.metrics.circuit_breaker_trips_total.labels(tier="p0_realtime_15m", new_mode=res["recommended_mode"]).inc()
        return res

    @app.post("/v1/risk/outcomes")
    def record_outcome(req: OutcomeRequest, request: Request) -> dict[str, Any]:
        """Record immutable delayed ground-truth label (chargeback/default) linked to an audit decision."""
        c = get_ctx()
        authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_SERVICE, ROLE_OFFICER}),
            revocation_conn=c.conn,
            revocation_lock=c.db_lock,
        )
        if not math.isfinite(req.loss_amount):
            raise HTTPException(status_code=422, detail="loss_amount must be finite")
        now_iso = datetime.now(UTC).isoformat()
        obs_ts = req.observed_at or now_iso
        mat_ts = req.matured_at or now_iso
        outcome_id = f"out_{uuid.uuid4().hex[:16]}"
        with c.db_lock, immediate_tx(c.conn):
            dec = c.conn.execute(
                "SELECT decision_id, action FROM decisions WHERE decision_id = ?",
                (req.decision_id,),
            ).fetchone()
            if dec is None:
                raise HTTPException(status_code=404, detail=f"Decision not found: {req.decision_id}")
            try:
                c.conn.execute(
                    """
                    INSERT INTO outcomes (
                        outcome_id, decision_id, true_label, loss_amount,
                        label_source, observed_at, matured_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        outcome_id, req.decision_id, int(req.true_label), float(req.loss_amount),
                        req.label_source, obs_ts, mat_ts, now_iso,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise HTTPException(status_code=409, detail=f"OUTCOME_ALREADY_RECORDED: {req.decision_id}") from exc
            enqueue_outbox_event(
                c.conn,
                event_type="OutcomeRecorded",
                aggregate_id=req.decision_id,
                payload={
                    "outcome_id": outcome_id,
                    "decision_id": req.decision_id,
                    "true_label": int(req.true_label),
                    "loss_amount": float(req.loss_amount),
                    "label_source": req.label_source,
                },
            )
        return {
            "outcome_id": outcome_id,
            "decision_id": req.decision_id,
            "decision_action": str(dec["action"]),
            "true_label": int(req.true_label),
            "loss_amount": float(req.loss_amount),
            "label_source": req.label_source,
            "matured_at": mat_ts,
        }

    @app.get("/v1/risk/outcomes/summary")
    def outcomes_summary(request: Request) -> dict[str, Any]:
        """Summarize matured delayed-outcome feedback joined with immutable decisions."""
        c = get_ctx()
        authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_ANALYST, ROLE_OFFICER, ROLE_AUDITOR, ROLE_SERVICE}),
            revocation_conn=c.conn,
            revocation_lock=c.db_lock,
        )
        now_iso = datetime.now(UTC).isoformat()
        with c.db_lock:
            tot_dec = int(c.conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0])
            imm = int(
                c.conn.execute("SELECT COUNT(*) FROM outcomes WHERE matured_at > ?", (now_iso,)).fetchone()[0]
            )
            row = c.conn.execute(
                """
                SELECT
                    COUNT(*) AS n_matured,
                    COALESCE(SUM(o.true_label), 0) AS n_fraud,
                    COALESCE(SUM(CASE WHEN o.true_label = 1 THEN o.loss_amount ELSE 0.0 END), 0.0) AS total_fraud_loss,
                    COALESCE(SUM(CASE WHEN o.true_label = 1 AND d.action = 'approve' THEN o.loss_amount ELSE 0.0 END), 0.0) AS leaked_fraud_loss,
                    COALESCE(SUM(CASE WHEN o.true_label = 0 AND d.action = 'reject' THEN 1 ELSE 0 END), 0) AS false_positive_rejects
                FROM outcomes o
                JOIN decisions d ON d.decision_id = o.decision_id
                WHERE o.matured_at <= ?
                """,
                (now_iso,),
            ).fetchone()
        n_m = int(row["n_matured"]) if row else 0
        n_f = int(row["n_fraud"]) if row else 0
        tot_loss = float(row["total_fraud_loss"]) if row else 0.0
        leak_loss = float(row["leaked_fraud_loss"]) if row else 0.0
        return {
            "n_matured": n_m,
            "n_pending_immature": imm,
            "total_decisions": tot_dec,
            "maturity_coverage_rate": round(n_m / tot_dec, 6) if tot_dec > 0 else 0.0,
            "n_fraud": n_f,
            "realized_fraud_rate": round(n_f / n_m, 6) if n_m > 0 else None,
            "total_fraud_loss": round(tot_loss, 2),
            "leaked_fraud_loss_on_approve": round(leak_loss, 2),
            "false_positive_rejects": int(row["false_positive_rejects"]) if row else 0,
        }

    @app.post("/v1/platform/kill-switch/reset")
    def reset_kill_switch_override(request: Request, reason: str = "Manual reset to YAML baseline") -> dict[str, Any]:
        """Clear persisted runtime kill-switch override (risk_officer only, audited)."""
        c = get_ctx()
        principal = authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_OFFICER}),
            revocation_conn=c.conn,
            revocation_lock=c.db_lock,
        )
        c.clear_runtime_override(actor=principal.subject, reason=reason)
        mode, llm_enabled = c.read_kill_switch()
        return {"ok": True, "kill_switch_mode": mode, "llm_triage_enabled": llm_enabled}

    @app.post("/v1/risk/outcome-events")
    def record_outcome_event(req: OutcomeEventRequest, request: Request, response: Response) -> dict[str, Any]:
        """Append immutable outcome lifecycle event (supports reversals, representment wins & partial recoveries)."""
        c = get_ctx()
        authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_SERVICE, ROLE_OFFICER}),
            revocation_conn=c.conn,
            revocation_lock=c.db_lock,
        )
        if not math.isfinite(req.delta_loss_amount):
            raise HTTPException(status_code=422, detail="delta_loss_amount must be finite")
        now_iso = datetime.now(UTC).isoformat()
        if req.effective_at is not None:
            try:
                eff_ts = datetime.fromisoformat(req.effective_at).astimezone(UTC).isoformat()
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=f"Invalid effective_at ISO-8601 timestamp: {exc}") from exc
        else:
            eff_ts = now_iso
        event_id = f"oe_{uuid.uuid4().hex[:16]}"
        def _matches_existing_event(row: sqlite3.Row) -> bool:
            if str(row["decision_id"]) != req.decision_id:
                return False
            if str(row["event_type"]) != req.event_type:
                return False
            if int(row["label_state"]) != int(req.label_state):
                return False
            if not math.isclose(float(row["delta_loss_amount"]), float(req.delta_loss_amount), rel_tol=0.0, abs_tol=1e-9):
                return False
            if str(row["label_source"]) != req.label_source:
                return False
            return req.effective_at is None or str(row["effective_at"]) == eff_ts

        with c.db_lock:
            existing = c.conn.execute(
                "SELECT * FROM outcome_events WHERE event_idempotency_key = ?",
                (req.event_idempotency_key,),
            ).fetchone()
        if existing is not None:
            if not _matches_existing_event(existing):
                raise HTTPException(status_code=409, detail="IDEMPOTENCY_CONFLICT")
            response.headers["X-Idempotent-Replay"] = "true"
            return {**dict(existing), "idempotent_replay": True}
        try:
            with c.db_lock, immediate_tx(c.conn):
                dec = c.conn.execute("SELECT decision_id FROM decisions WHERE decision_id = ?", (req.decision_id,)).fetchone()
                if dec is None:
                    raise HTTPException(status_code=404, detail=f"Decision not found: {req.decision_id}")
                c.conn.execute(
                    """
                    INSERT INTO outcome_events (
                        event_id, event_idempotency_key, decision_id, event_type,
                        label_state, delta_loss_amount, effective_at, label_source, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event_id, req.event_idempotency_key, req.decision_id, req.event_type,
                        int(req.label_state), float(req.delta_loss_amount), eff_ts, req.label_source, now_iso,
                    ),
                )
                enqueue_outbox_event(
                    c.conn,
                    event_type="OutcomeEventRecorded",
                    aggregate_id=req.decision_id,
                    payload={
                        "event_id": event_id,
                        "event_type": req.event_type,
                        "label_state": int(req.label_state),
                        "delta_loss_amount": float(req.delta_loss_amount),
                    },
                )
        except sqlite3.IntegrityError as exc:
            if "event_idempotency_key" not in str(exc):
                raise HTTPException(status_code=500, detail=f"OUTCOME_EVENT_INTEGRITY_ERROR: {exc}") from exc
            with c.db_lock:
                existing = c.conn.execute(
                    "SELECT * FROM outcome_events WHERE event_idempotency_key = ?",
                    (req.event_idempotency_key,),
                ).fetchone()
            if existing is None or not _matches_existing_event(existing):
                raise HTTPException(status_code=409, detail="IDEMPOTENCY_CONFLICT") from exc
            response.headers["X-Idempotent-Replay"] = "true"
            return {**dict(existing), "idempotent_replay": True}
        return {
            "event_id": event_id,
            "event_idempotency_key": req.event_idempotency_key,
            "decision_id": req.decision_id,
            "event_type": req.event_type,
            "label_state": int(req.label_state),
            "delta_loss_amount": float(req.delta_loss_amount),
            "effective_at": eff_ts,
            "label_source": req.label_source,
            "created_at": now_iso,
            "idempotent_replay": False,
        }

    @app.get("/v1/risk/outcome-events/summary")
    def outcome_events_summary(request: Request) -> dict[str, Any]:
        """Reconcile net realized fraud loss & latest label state across chargebacks, reversals & recoveries."""
        c = get_ctx()
        authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_ANALYST, ROLE_OFFICER, ROLE_AUDITOR, ROLE_SERVICE}),
            revocation_conn=c.conn,
            revocation_lock=c.db_lock,
        )
        now_iso = datetime.now(UTC).isoformat()
        with c.db_lock:
            row = c.conn.execute(
                """
                WITH active AS (
                    SELECT decision_id, label_state, delta_loss_amount, effective_at, rowid
                    FROM outcome_events
                    WHERE effective_at <= ?
                ),
                ranked AS (
                    SELECT decision_id, label_state,
                           ROW_NUMBER() OVER (
                               PARTITION BY decision_id
                               ORDER BY effective_at DESC, rowid DESC
                           ) AS rn
                    FROM active
                ),
                per_dec AS (
                    SELECT decision_id, SUM(delta_loss_amount) AS dec_net
                    FROM active
                    GROUP BY decision_id
                )
                SELECT
                    (SELECT COUNT(*) FROM active) AS n_events,
                    COUNT(*) AS n_decisions_with_events,
                    COALESCE(SUM(CASE WHEN r.label_state = 1 THEN 1 ELSE 0 END), 0) AS n_net_fraud,
                    COALESCE(SUM(CASE WHEN p.dec_net > 0 THEN p.dec_net ELSE 0.0 END), 0.0) AS net_fraud_loss,
                    COALESCE(SUM(p.dec_net), 0.0) AS raw_signed_net_loss,
                    COALESCE(SUM(CASE WHEN p.dec_net < 0 THEN 1 ELSE 0 END), 0) AS over_reversed_decisions_count
                FROM per_dec p
                JOIN ranked r ON r.decision_id = p.decision_id AND r.rn = 1
                """,
                (now_iso,),
            ).fetchone()
        n_dec = int(row["n_decisions_with_events"]) if row else 0
        n_fraud = int(row["n_net_fraud"]) if row else 0
        return {
            "n_events": int(row["n_events"]) if row else 0,
            "n_decisions_with_events": n_dec,
            "n_net_fraud": n_fraud,
            "net_fraud_rate": round(n_fraud / n_dec, 6) if n_dec > 0 else None,
            "net_fraud_loss": round(float(row["net_fraud_loss"]) if row else 0.0, 2),
            "raw_signed_net_loss": round(float(row["raw_signed_net_loss"]) if row else 0.0, 2),
            "over_reversed_decisions_count": int(row["over_reversed_decisions_count"]) if row else 0,
        }

    @app.post("/v1/manifest/evaluate")
    def manifest_evaluate(
        features: dict[str, Any],
        request: Request,
        response: Response,
        idempotency_key_hdr: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        """Evaluate via pluggable ArtifactManifest predictor WITH full idempotency, kill-switch, outbox, metrics, JWT revocation & audit."""
        c = get_ctx()
        authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_SERVICE, ROLE_ANALYST, ROLE_OFFICER}),
            revocation_conn=c.conn,
            revocation_lock=c.db_lock,
        )
        if c._manifest_predictor is None:
            raise HTTPException(status_code=503, detail="MANIFEST_PREDICTOR_NOT_CONFIGURED")
        t0 = time.perf_counter()
        clean_raw, redacted_fields = redact_audit_payload(features)
        idem_key = (idempotency_key_hdr or str(features.get("idempotency_key") or "")).strip() or f"mf_{uuid.uuid4().hex[:16]}"
        feat_sha = compute_feature_sha256(clean_raw)

        with c.db_lock:
            existing = c.conn.execute("SELECT * FROM decisions WHERE idempotency_key = ?", (idem_key,)).fetchone()
        if existing is not None:
            if existing["feature_sha256"] != feat_sha:
                raise HTTPException(status_code=409, detail="IDEMPOTENCY_CONFLICT")
            response.headers["X-Idempotent-Replay"] = "true"
            return _row_to_response(existing, idempotent_replay=True, redacted_fields=redacted_fields)

        mode, _ = c.read_kill_switch()
        res = c._manifest_predictor.predict_one(clean_raw)
        action = str(res.get("action", "manual_review"))
        if mode == "rules_only" and action == "approve":
            action = "manual_review"
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        decision_id = f"dec_{uuid.uuid4().hex[:16]}"
        trace_id = f"tr_{uuid.uuid4().hex[:16]}"
        now_iso = datetime.now(UTC).isoformat()
        prob_raw = res.get("prob")
        reason_codes = list(res.get("reason_codes") or [])
        prob_val: float | None
        if prob_raw is None:
            prob_val = None
        else:
            try:
                pf = float(prob_raw)
            except (TypeError, ValueError):
                pf = float("nan")
            if not math.isfinite(pf):
                prob_val = None
                action = "manual_review"
                reason_codes.append("RC_NON_FINITE_FAIL_CLOSED")
            else:
                prob_val = pf
        try:
            features_json = json.dumps(clean_raw, sort_keys=True, default=str, allow_nan=False)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"NON_FINITE_FEATURE_VALUE: {exc}") from exc
        try:
            with c.db_lock, immediate_tx(c.conn):
                c.conn.execute(
                    """
                    INSERT INTO decisions (
                        decision_id, idempotency_key, request_month, features_json, feature_sha256,
                        model_version, rule_version, policy_version, prompt_version,
                        champion_score, champion_prob, challenger_prob, conformal_set, action,
                        limit_multiplier, effective_limit, appeal_eligibility, priority_level,
                        hard_rule_hits_json, shadow_rule_hits_json, reason_codes_json, kill_switch_mode,
                        latency_ms, trace_id, amount_proxy, created_at
                    ) VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, 0.0, ?, ?, ?, ?, ?, ?, NULL, ?, '[]', '[]', ?, ?, ?, ?, NULL, ?)
                    """,
                    (
                        decision_id, idem_key, features_json, feat_sha,
                        str(res.get("model_version", "manifest")), f"rules-{res.get('dataset_id', 'generic')}",
                        str(res.get("policy_version", "manifest-v1")), None,
                        prob_val,
                        prob_val,
                        str(res.get("conformal_set", "{0,1}")), action,
                        0.0 if action in ("manual_review", "reject") else (0.5 if action == "step_up_cap" else 1.0),
                        res.get("effective_limit"), str(res.get("priority_level", "MANIFEST")),
                        json.dumps(reason_codes, ensure_ascii=True),
                        mode, latency_ms, trace_id, now_iso,
                    ),
                )
                if action != "approve":
                    enqueue_outbox_event(
                        c.conn,
                        event_type="DecisionFlagged",
                        aggregate_id=decision_id,
                        payload={"decision_id": decision_id, "action": action, "dataset_id": res.get("dataset_id")},
                    )
                inserted = c.conn.execute("SELECT * FROM decisions WHERE decision_id = ?", (decision_id,)).fetchone()
        except sqlite3.IntegrityError as exc:
            if "idempotency_key" not in str(exc):
                raise HTTPException(status_code=500, detail=f"AUDIT_DB_INTEGRITY_ERROR: {exc}") from exc
            with c.db_lock:
                existing = c.conn.execute("SELECT * FROM decisions WHERE idempotency_key = ?", (idem_key,)).fetchone()
            if existing is None or existing["feature_sha256"] != feat_sha:
                raise HTTPException(status_code=409, detail="IDEMPOTENCY_CONFLICT") from exc
            response.headers["X-Idempotent-Replay"] = "true"
            return _row_to_response(existing, idempotent_replay=True, redacted_fields=redacted_fields)

        c.metrics.decisions_total.labels(action=action, kill_switch_mode=mode).inc()
        c.metrics.decision_latency_s.observe(latency_ms / 1000.0)
        return _row_to_response(inserted, idempotent_replay=False, redacted_fields=redacted_fields)

    @app.post("/v1/platform/rules/evaluate-zen")
    def evaluate_rules_via_zen(features: dict[str, Any], request: Request) -> dict[str, Any]:
        """Evaluate active approved hard rules via open-source Rust-backed GoRules ZenEngine (MIT)."""
        c = get_ctx()
        authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_SERVICE, ROLE_ANALYST, ROLE_OFFICER, ROLE_AUDITOR}),
            revocation_conn=c.conn,
            revocation_lock=c.db_lock,
        )
        adapter = c.get_zen_adapter()
        hits = adapter.evaluate(features)
        return {"engine": "gorules/zen (MIT)", "hits": hits, "n_hits": len(hits)}

    @app.post("/v1/platform/outbox/dispatch")
    def trigger_outbox_dispatch(request: Request, limit: int = 20) -> dict[str, Any]:
        c = get_ctx()
        authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_SERVICE, ROLE_OFFICER}),
            revocation_conn=c.conn,
            revocation_lock=c.db_lock,
        )
        return dispatch_pending_outbox(c.conn, c.db_lock, limit=max(1, min(limit, 100)))

    return app


app = create_app()


def create_manifest_app(
    artifact_manifest_path: str | pathlib.Path | None = None,
    dataset_id: str | None = None,
    *,
    db_path: str | pathlib.Path | None = None,
) -> FastAPI:
    """Fail-closed BYOM factory attaching a verified ArtifactManifest predictor WITHOUT requiring BAF models."""
    from riskguard.data.manifest import SchemaRegistry
    from riskguard.gateway.universal_serving import GenericManifestPredictor

    mpath_raw = str(artifact_manifest_path or os.environ.get("RISKGUARD_ARTIFACT_MANIFEST", "")).strip()
    ds_id = str(dataset_id or os.environ.get("RISKGUARD_DATASET_ID", "")).strip()
    if not mpath_raw or not ds_id:
        raise RuntimeError("MISSING_MANIFEST_ENV: RISKGUARD_ARTIFACT_MANIFEST and RISKGUARD_DATASET_ID are required")

    mpath = pathlib.Path(mpath_raw)
    manifest = SchemaRegistry().get(ds_id)
    predictor = GenericManifestPredictor.load_from_dir(mpath.parent, expected_dataset_manifest=manifest)
    target_db = db_path or (REPO_ROOT / "reports" / "artifacts" / f"riskguard_{ds_id}.db")
    ctx = GatewayContext(
        db_path=target_db,
        champion=None,
        challenger=None,
        policy=predictor.policy_params,
        rules_path=resolve_active_rules_path(REPO_ROOT / "configs" / "hard_rules_v1.yaml"),
        kill_switch_path=REPO_ROOT / "configs" / "kill_switch.yaml",
    )
    ctx._manifest_predictor = predictor
    return create_app(ctx)
