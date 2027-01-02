"""Read-only dashboard aggregation & static HTML/CSS/JS/PNG routes (strictly allowlisted, locked, mtime-cached)."""
from __future__ import annotations

import json
import pathlib
import sqlite3
import threading
import time
from typing import Any

import polars as pl
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response

from riskguard.agents.gray_zone_loop import build_conflict_summary
from riskguard.agents.tools_readonly import tool_get_model_attributions
from riskguard.config import REPO_ROOT, load_yaml
from riskguard.data.shared_features import PROTECTED_ATTRS, extract_features_and_label
from riskguard.gateway.auth import (
    ROLE_ANALYST,
    ROLE_AUDITOR,
    ROLE_OFFICER,
    authenticate_request,
)
from riskguard.gateway.decision_core import PolicyParams
from riskguard.gateway.platform_runtime import compute_windowed_stats
from riskguard.modeling.eval_frontier import apply_policy_batch

STATIC_DIR = pathlib.Path(__file__).with_name("static")
ALLOWED_CHARTS: frozenset[str] = frozenset({
    "fig1_m7_model_comparison.png",
    "fig2_mondrian_vs_marginal.png",
    "fig3_m7_funnel_and_friction.png",
    "fig4_fairness_and_drift.png",
})

_INIT_LOCK = threading.RLock()
_JSON_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def _dig(obj: Any, *keys: str, default: Any = None) -> Any:
    cur = obj
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _read_json_cached(path: pathlib.Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    key = str(path)
    mtime = path.stat().st_mtime
    with _INIT_LOCK:
        cached = _JSON_CACHE.get(key)
        if cached and cached[0] == mtime:
            return cached[1]
    data = json.loads(path.read_text(encoding="utf-8"))
    with _INIT_LOCK:
        _JSON_CACHE[key] = (mtime, data)
    return data


def _safe_json_loads(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return fallback


def _get_ctx(request: Request) -> Any:
    if request.app.state.ctx is not None:
        return request.app.state.ctx
    with _INIT_LOCK:
        if request.app.state.ctx is None:
            from riskguard.gateway.api import load_default_context

            request.app.state.ctx = load_default_context()
    return request.app.state.ctx


def _build_offline_baselines(
    m7: dict[str, Any] | None,
    harness: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Offline static baseline snapshots — explicitly labeled NOT realtime."""
    items: list[dict[str, Any]] = []
    if m7:
        p99 = _dig(m7, "parity_m7_1000", "latency_p99_ms")
        empty = _dig(m7, "conformal_m7", "mondrian", "empty_set_rate")
        psi = _dig(m7, "drift_m7_vs_m0_m3", "score_psi")
        dom = _dig(m7, "drift_m7_vs_m0_m3", "domain_classifier_auroc")
        fpr_r = _dig(m7, "fairness_m7", "challenger_no_age_at_5pct_fpr", "fpr_ratio_50plus_over_under50")
        if p99 is not None:
            items.append({"tier": "离线快照·P0门限", "name": "M7 回放 Latency P99", "value": f"{float(p99):.2f} ms", "limit": "< 200 ms", "status": "ok" if float(p99) < 200 else "red"})
        if empty is not None:
            items.append({"tier": "离线快照·P0门限", "name": "M7 Mondrian EMPTY 率", "value": f"{float(empty):.2%}", "limit": "<= 0.5%", "status": "ok" if float(empty) <= 0.005 else "red"})
        if psi is not None:
            items.append({"tier": "离线快照·P1门限", "name": "M7 Score PSI (vs M0-3)", "value": f"{float(psi):.4f}", "limit": "<= 0.20", "status": "ok" if float(psi) <= 0.20 else "amber"})
        if dom is not None:
            items.append({"tier": "离线快照·P1门限", "name": "M7 Domain AUROC", "value": f"{float(dom):.4f}", "limit": "<= 0.65", "status": "ok" if float(dom) <= 0.65 else "amber"})
        if fpr_r is not None:
            items.append({"tier": "离线快照·P2门限", "name": "M7 FPR_Ratio (no_age)", "value": f"{float(fpr_r):.4f}", "limit": "<= 1.25", "status": "ok" if float(fpr_r) <= 1.25 else "red"})
    if harness:
        e3 = _dig(harness, "merged_20_case_eval", "e3_verifier_pass_rate_on_20")
        if e3 is not None:
            pv = harness.get("prompt_version") or "v1"
            items.append({"tier": f"离线评测·{pv}", "name": "Agent E3 通过率", "value": f"{float(e3):.1%}", "limit": ">= 95%", "status": "ok" if float(e3) >= 0.95 else "red"})
    return items


def _compute_live_runtime_stats(ctx: Any) -> dict[str, Any]:
    """Compute genuine 15-minute windowed live metrics (F-12: excludes kill_switch_disabled & rule_miner)."""
    return compute_windowed_stats(ctx.conn, ctx.db_lock, window_minutes=15)


def _load_m6_demo_samples(ctx: Any) -> list[dict[str, Any]]:
    """Curate 3 real M6 sandbox rows lazily with predicate pushdown, cached on ctx behind _INIT_LOCK."""
    cached = getattr(ctx, "_m6_samples_cache", None)
    if cached is not None:
        return cached
    with _INIT_LOCK:
        cached = getattr(ctx, "_m6_samples_cache", None)
        if cached is not None:
            return cached
        pq = REPO_ROOT / "data" / "Base.parquet"
        if not pq.exists():
            return []
        # Predicate pushdown: load ONLY month == 6
        df_m6 = pl.scan_parquet(pq).filter(pl.col("month") == 6).collect()
        X_m6, y_m6 = extract_features_and_label(df_m6, include_protected=False)
        rule_cfg = load_yaml(ctx.rules_path)
        pol: PolicyParams = ctx.policy
        p_champ = ctx.champion.predict_proba_batch(X_m6)
        p_chall = ctx.challenger.predict_proba_batch(X_m6)
        acts, _, _ = apply_policy_batch(X_m6, p_champ, p_chall, rule_cfg, pol)

        raw_rows = df_m6.to_dicts()
        drop_cols = {"fraud_bool", "month", "device_fraud_count", *PROTECTED_ATTRS}
        picked: list[dict[str, Any]] = []
        targets = [
            ("approve", "低危放行样本 (M6)", "正常申请，预期 approve 且 0 LLM 调用"),
            ("step_up_cap", "灰区增信样本 (M6)", "Mondrian {0,1} 灰区，预期 step_up_cap + 额度折减"),
            ("reject", "高危拒件样本 (M6)", "高风险欺诈特征，预期 reject / manual_review 并可测 LLM 研判"),
        ]
        for target_act, label, desc in targets:
            idxs = [i for i, a in enumerate(acts) if a == target_act and (target_act != "reject" or y_m6[i] == 1)]
            if not idxs:
                idxs = [i for i, a in enumerate(acts) if a == target_act]
            if idxs:
                i = idxs[0]
                clean = {k: v for k, v in raw_rows[i].items() if k not in drop_cols}
                picked.append({
                    "id": f"m6_{target_act}",
                    "label": label,
                    "description": desc,
                    "expected_action": target_act,
                    "protected_attrs_removed": list(PROTECTED_ATTRS),
                    "features": clean,
                })
        ctx._m6_samples_cache = picked
        return picked


def _read_static(filename: str, media_type: str) -> Response:
    path = STATIC_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Static asset missing: {filename}")
    return Response(path.read_text(encoding="utf-8"), media_type=media_type)


def create_dashboard_router() -> APIRouter:
    router = APIRouter()

    @router.get("/", include_in_schema=False)
    def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/dashboard")

    @router.get("/dashboard", include_in_schema=False)
    def dashboard_page() -> HTMLResponse:
        html_path = STATIC_DIR / "dashboard.html"
        if not html_path.exists():
            raise HTTPException(status_code=404, detail="Dashboard HTML missing")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @router.get("/dashboard/styles.css", include_in_schema=False)
    def dashboard_css() -> Response:
        return _read_static("styles.css", "text/css; charset=utf-8")

    @router.get("/dashboard/app.js", include_in_schema=False)
    def dashboard_js() -> Response:
        return _read_static("app.js", "application/javascript; charset=utf-8")

    @router.get("/reports/fig/{filename}", include_in_schema=False)
    def get_chart(filename: str) -> FileResponse:
        if filename not in ALLOWED_CHARTS:
            raise HTTPException(status_code=404, detail="Chart not allowed")
        path = REPO_ROOT / "reports" / filename
        if not path.exists():
            raise HTTPException(status_code=404, detail="Chart not generated yet")
        return FileResponse(path, media_type="image/png")

    @router.get("/v1/dashboard/counts")
    def dashboard_counts(request: Request) -> dict[str, Any]:
        ctx = _get_ctx(request)
        authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_ANALYST, ROLE_OFFICER, ROLE_AUDITOR}),
            revocation_conn=ctx.conn,
            revocation_lock=ctx.db_lock,
        )
        return _compute_live_runtime_stats(ctx)

    @router.get("/v1/dashboard/summary")
    def dashboard_summary(request: Request) -> dict[str, Any]:
        ctx = _get_ctx(request)
        authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_ANALYST, ROLE_OFFICER, ROLE_AUDITOR}),
            revocation_conn=ctx.conn,
            revocation_lock=ctx.db_lock,
        )
        mode, llm_enabled = ctx.read_kill_switch()
        rep = REPO_ROOT / "reports"
        m7 = _read_json_cached(rep / "m7_blind_test_result.json")
        h_v1 = _read_json_cached(rep / "eval_harness_live_zcode.json")
        h_v2 = _read_json_cached(rep / "eval_harness_live_zcode_v2.json")
        h_fallback = _read_json_cached(rep / "eval_harness_report.json")
        active_harness = h_v2 or h_v1 or h_fallback
        cf = _read_json_cached(rep / "label_lag_counterfactual.json")
        mc = _read_json_cached(rep / "model_card.json")
        policy_v2 = _read_json_cached(rep / "policy_v2_m6_audit.json")
        ab_live = _read_json_cached(rep / "v22_m7_ab_benchmark_live.json")
        ab_mock = _read_json_cached(rep / "v22_m7_ab_benchmark.json")
        ab_bench = ab_live or ab_mock
        stab_ablation = _read_json_cached(rep / "kaggle_stability_ablation_m6.json")
        baf_var1 = _read_json_cached(rep / "baf_variant1_stress_m6.json")
        ieee_rep = _read_json_cached(rep / "ieee_cis_stage2_report.json")
        ieee_gpu = _read_json_cached(rep / "kaggle_ieee_t4x2" / "ieee_cis_gpu_ensemble_report.json")
        v7_rep = _read_json_cached(rep / "v7_upgrades_benchmarks.json")
        live = _compute_live_runtime_stats(ctx)
        from riskguard.gateway.auth import is_auth_required

        with ctx.db_lock:
            out_row = ctx.conn.execute("SELECT COUNT(*) AS c, COALESCE(SUM(true_label), 0) AS f FROM outcomes").fetchone()
        return {
            "version": "7.1.0",
            "auth_required": is_auth_required(),
            "outcomes_summary": {"n_matured": int(out_row["c"]), "n_fraud": int(out_row["f"])},
            "v7_upgrades_honesty": v7_rep,
            "kill_switch": {"mode": mode, "llm_triage_enabled": llm_enabled},
            "db_counts": live["db_counts"],
            "live_runtime_stats": live,
            "offline_baselines": _build_offline_baselines(m7, active_harness),
            "m7": m7,
            "ab_benchmark": ab_bench,
            "ab_benchmark_comparison": {"live": ab_live, "mock": ab_mock},
            "harness": active_harness,
            "harness_comparison": {"v1": h_v1, "v2": h_v2},
            "counterfactual": cf,
            "model_card": mc,
            "policy_v2": policy_v2,
            "scenarios": {
                "baf_base_m7_sealed": m7 is not None,
                "baf_variant1_stress": baf_var1,
                "stability_ablation_m6": stab_ablation,
                "ieee_cis_transaction_fraud": ieee_rep,
                "ieee_cis_gpu_ensemble": ieee_gpu,
            },
            "charts": sorted(ALLOWED_CHARTS),
        }

    @router.get("/v1/dashboard/samples")
    def dashboard_samples(request: Request) -> dict[str, Any]:
        ctx = _get_ctx(request)
        authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_ANALYST, ROLE_OFFICER, ROLE_AUDITOR}),
            revocation_conn=ctx.conn,
            revocation_lock=ctx.db_lock,
        )
        return {"samples": _load_m6_demo_samples(ctx)}

    @router.get("/v1/dashboard/cases")
    def dashboard_cases(
        request: Request,
        limit: int = 30,
        action: str | None = None,
        only_fallback: bool = False,
        only_unoverridden: bool = False,
        sort_by: str = "default",
        before_ts: str | None = None,
    ) -> dict[str, Any]:
        ctx = _get_ctx(request)
        authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_ANALYST, ROLE_OFFICER, ROLE_AUDITOR}),
            revocation_conn=ctx.conn,
            revocation_lock=ctx.db_lock,
        )
        safe_lim = max(1, min(limit, 100))
        clauses: list[str] = []
        params: list[Any] = []
        if action in ("approve", "step_up_cap", "manual_review", "reject"):
            clauses.append("d.action = ?")
            params.append(action)
        if only_fallback:
            clauses.append("lt.fallback_used = 1")
        if only_unoverridden:
            clauses.append("COALESCE(oc.override_count, 0) = 0")
        if before_ts:
            clauses.append("d.created_at < ?")
            params.append(before_ts)
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        use_el_sort = (sort_by == "expected_loss") or (sort_by == "default" and action == "manual_review")
        order_sql = (
            "ORDER BY (COALESCE(d.challenger_prob, 0.0) * COALESCE(d.effective_limit, d.amount_proxy, 0.0)) DESC, d.created_at DESC"
            if use_el_sort
            else "ORDER BY d.created_at DESC"
        )
        now_ts = time.time()
        params.append(safe_lim)

        sql = f"""
            WITH latest_trace AS (
                SELECT decision_id, verifier_passed, fallback_used, aida_triggered, gen_ai_model,
                       ROW_NUMBER() OVER (PARTITION BY decision_id ORDER BY created_at DESC, rowid DESC) AS rn
                FROM agent_traces
                WHERE decision_id IS NOT NULL
            ),
            ovr_counts AS (
                SELECT decision_id, COUNT(*) AS override_count,
                       MAX(CASE
                           WHEN pending_second_approval = 1
                            AND NOT EXISTS (
                                SELECT 1 FROM human_overrides h2
                                WHERE h2.decision_id = human_overrides.decision_id
                                  AND h2.reason = ('SECOND_APPROVAL:' || human_overrides.override_id)
                            )
                           THEN 1 ELSE 0
                       END) AS has_pending_second
                FROM human_overrides
                GROUP BY decision_id
            )
            SELECT d.decision_id, d.idempotency_key, d.request_month, d.policy_version,
                   d.champion_score, d.challenger_prob, d.conformal_set, d.action,
                   d.limit_multiplier, d.effective_limit, d.amount_proxy,
                   d.reason_codes_json, d.kill_switch_mode, d.latency_ms, d.created_at,
                   (COALESCE(d.challenger_prob, 0.0) * COALESCE(d.effective_limit, d.amount_proxy, 0.0)) AS expected_loss_proxy,
                   COALESCE(oc.override_count, 0) AS override_count,
                   COALESCE(oc.has_pending_second, 0) AS has_pending_second_approval,
                   cc.claimed_by, cc.lease_expires_at AS claim_lease_expires_at,
                   lt.verifier_passed AS last_verifier_passed,
                   lt.fallback_used AS last_fallback_used,
                   lt.aida_triggered AS last_aida_triggered,
                   lt.gen_ai_model AS last_model
            FROM decisions d
            LEFT JOIN ovr_counts oc ON oc.decision_id = d.decision_id
            LEFT JOIN case_claims cc ON cc.decision_id = d.decision_id
            LEFT JOIN latest_trace lt ON lt.decision_id = d.decision_id AND lt.rn = 1
            {where_sql}
            {order_sql}
            LIMIT ?
        """
        with ctx.db_lock:
            rows = ctx.conn.execute(sql, tuple(params)).fetchall()
        cases = []
        for r in rows:
            item = dict(r)
            item["reason_codes"] = _safe_json_loads(item.pop("reason_codes_json", None), [])
            lease_exp = item.get("claim_lease_expires_at")
            item["claim_active"] = bool(lease_exp is not None and float(lease_exp) > now_ts)
            if not item["claim_active"]:
                item["claimed_by"] = None
            item["expected_loss_proxy"] = round(float(item.get("expected_loss_proxy") or 0.0), 2)
            cases.append(item)
        next_cursor = cases[-1]["created_at"] if len(cases) == safe_lim else None
        return {"cases": cases, "sort_mode": "expected_loss" if use_el_sort else "created_at", "next_before_ts": next_cursor}

    @router.get("/v1/dashboard/cases/{decision_id}")
    def dashboard_case_detail(decision_id: str, request: Request) -> dict[str, Any]:
        """Structured 4-panel analyst evidence drawer — never leaks violated raw LLM output."""
        ctx = _get_ctx(request)
        authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_ANALYST, ROLE_OFFICER, ROLE_AUDITOR}),
            revocation_conn=ctx.conn,
            revocation_lock=ctx.db_lock,
        )
        with ctx.db_lock:
            dec_row = ctx.conn.execute("SELECT * FROM decisions WHERE decision_id = ?", (decision_id,)).fetchone()
            if dec_row is None:
                raise HTTPException(status_code=404, detail=f"Decision not found: {decision_id}")
            tr_row = ctx.conn.execute(
                """
                SELECT * FROM agent_traces WHERE decision_id = ?
                ORDER BY created_at DESC, rowid DESC LIMIT 1
                """,
                (decision_id,),
            ).fetchone()
            ovr_rows = [
                dict(r)
                for r in ctx.conn.execute(
                    "SELECT * FROM human_overrides WHERE decision_id = ? ORDER BY created_at DESC",
                    (decision_id,),
                ).fetchall()
            ]
            claim_row = ctx.conn.execute(
                "SELECT claimed_by, lease_expires_at, claimed_at FROM case_claims WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
        features = _safe_json_loads(dec_row["features_json"], {})
        attrs = tool_get_model_attributions(features, ctx.champion, ctx.challenger, top_k=3)
        reason_codes = _safe_json_loads(dec_row["reason_codes_json"], [])
        dec_keys = set(dec_row.keys())
        hard_hits = _safe_json_loads(dec_row["hard_rule_hits_json"], []) if "hard_rule_hits_json" in dec_keys else []
        rule_cfg = ctx.read_rules()
        checked_rules = [str(r.get("id", "")) for r in (rule_cfg.get("rules") or []) if r.get("enabled")]
        conflict_summary = build_conflict_summary(
            action=str(dec_row["action"]),
            conformal_set=str(dec_row["conformal_set"]),
            hard_rule_hits=[str(x) for x in hard_hits],
            reason_codes=[str(x) for x in reason_codes],
            checked_rules=checked_rules,
            shap_top_factors=attrs.get("challenger_top_shap_factors") or [],
        )
        claim_info = None
        if claim_row is not None and float(claim_row["lease_expires_at"]) > time.time():
            claim_info = {
                "claimed_by": str(claim_row["claimed_by"]),
                "lease_expires_at": float(claim_row["lease_expires_at"]),
                "claimed_at": str(claim_row["claimed_at"]),
            }
        latest_trace: dict[str, Any] | None = None
        if tr_row is not None:
            tr_out = _safe_json_loads(tr_row["output_json"], {})
            v_passed = tr_row["verifier_passed"] == 1
            latest_trace = {
                "span_id": tr_row["span_id"],
                "gen_ai_system": tr_row["gen_ai_system"],
                "gen_ai_model": tr_row["gen_ai_model"],
                "prompt_tokens": tr_row["prompt_tokens"],
                "completion_tokens": tr_row["completion_tokens"],
                "aida_triggered": tr_row["aida_triggered"] == 1,
                "verifier_passed": v_passed,
                "fallback_used": tr_row["fallback_used"] == 1,
                "verifier_errors": _safe_json_loads(tr_row["verifier_errors"], []),
                "verifier_checks": tr_out.get("verifier_checks", []),
                "aida_result": tr_out.get("aida_result"),
                "recommended_action": tr_out.get("recommended_action"),
                "summary": tr_out.get("summary") if v_passed else "Verifier Fail-Closed fallback triggered; raw LLM draft suppressed from analyst view.",
                "cited_policy_codes": tr_out.get("cited_policy_codes", []),
                "cited_features": tr_out.get("cited_features", []) if v_passed else [],
                "raw_output_suppressed": not v_passed,
                "created_at": tr_row["created_at"],
            }
        return {
            "decision": {
                "decision_id": dec_row["decision_id"],
                "action": dec_row["action"],
                "policy_version": dec_row["policy_version"],
                "rule_version": dec_row["rule_version"],
                "champion_score": dec_row["champion_score"],
                "challenger_prob": dec_row["challenger_prob"],
                "conformal_set": dec_row["conformal_set"],
                "limit_multiplier": dec_row["limit_multiplier"],
                "reason_codes": reason_codes,
                "hard_rule_hits": hard_hits,
                "latency_ms": dec_row["latency_ms"],
                "created_at": dec_row["created_at"],
            },
            "attributions": attrs,
            "conflict_summary": conflict_summary,
            "claim": claim_info,
            "latest_trace": latest_trace,
            "overrides": ovr_rows,
        }

    @router.get("/v1/dashboard/rule_candidates")
    def dashboard_rule_candidates(request: Request) -> dict[str, Any]:
        ctx = _get_ctx(request)
        authenticate_request(
            request,
            allowed_roles=frozenset({ROLE_ANALYST, ROLE_OFFICER, ROLE_AUDITOR}),
            revocation_conn=ctx.conn,
            revocation_lock=ctx.db_lock,
        )
        source = "gateway_db"
        with ctx.db_lock:
            rows = [dict(r) for r in ctx.conn.execute("SELECT * FROM rule_candidates ORDER BY rule_id DESC").fetchall()]
        archive_rows: list[dict[str, Any]] = []
        archive_db = REPO_ROOT / "reports" / "artifacts" / "eval_harness.db"
        if not rows and archive_db.exists():
            source = "eval_harness_archive_readonly"
            ro_uri = f"file:{archive_db.as_posix()}?mode=ro"
            conn = sqlite3.connect(ro_uri, uri=True)
            conn.row_factory = sqlite3.Row
            try:
                archive_rows = [dict(r) for r in conn.execute("SELECT * FROM rule_candidates ORDER BY rule_id DESC").fetchall()]
            finally:
                conn.close()
        return {
            "source": source,
            "writable": source == "gateway_db",
            "candidates": rows if rows else archive_rows,
        }

    return router
