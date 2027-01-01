"""v2.2 Leakage-Free Dual-Arm A/B Benchmark (SP-01, SP-07).

Strict Temporal Isolation:
- M0-M3: pre-trained Champion/Challenger models (frozen)
- M4-M5: cost-ratio sensitivity grid (10:1 / 20:1 / 50:1) & FPR<=5% Pareto selection
- M6: dev debug only (never used for final blind metrics!)
- M7: single-pass 100-case stratified evaluation vs true fraud label y_m7
  with exact IPW population weighting, 95% Wilson CI, and exact binomial McNemar test (b, c).

Honest boundary: `--llm-mode mock` uses deterministic gray-zone veto policy and labels itself explicitly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import time
from datetime import UTC, datetime
from typing import Any

import httpx
import numpy as np
import polars as pl
from scipy.stats import binomtest, hypergeom

from riskguard.agents.gray_zone_loop import execute_gray_zone_investigation
from riskguard.config import REPO_ROOT, load_yaml
from riskguard.data.shared_features import extract_features_and_label
from riskguard.db import connect_audit_db, immediate_tx
from riskguard.gateway.decision_core import PolicyParams, decide_single
from riskguard.modeling.challenger import MonotoneLightGBMChallenger
from riskguard.modeling.eval_frontier import apply_policy_batch
from riskguard.modeling.scorecard import PDOScorecard


def wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Standard 95% Wilson score interval without continuity correction."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def exact_mcnemar(a_ok: list[bool], b_ok: list[bool]) -> dict[str, Any]:
    """Exact binomial McNemar test returning discordant pairs (b, c) and two-sided p-value."""
    b = sum(1 for a, c in zip(a_ok, b_ok) if a and not c)
    c = sum(1 for a, c in zip(a_ok, b_ok) if (not a) and c)
    n_disc = b + c
    p_val = 1.0 if n_disc == 0 else float(binomtest(b, n_disc, 0.5).pvalue)
    return {"arm_a_only_ok_b": b, "arm_b_only_ok_c": c, "n_discordant": n_disc, "exact_p_value": round(p_val, 6)}


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _cost_grid_m4_m5(y_val: np.ndarray, p_val: np.ndarray) -> dict[str, Any]:
    """Compute cost-ratio sensitivity grid (10:1, 20:1, 50:1) & Neyman-Pearson FPR<=5% threshold on M4-M5 ONLY."""
    thresholds = np.linspace(0.005, 0.50, 200)
    pos = y_val == 1
    neg = y_val == 0
    n_pos = max(int(pos.sum()), 1)
    n_neg = max(int(neg.sum()), 1)
    grid_out: dict[str, Any] = {}
    for ratio in (10, 20, 50):
        best_cost = float("inf")
        best_row: dict[str, Any] = {}
        for t in thresholds:
            pred = p_val >= t
            fn = int((pos & (~pred)).sum())
            fp = int((neg & pred).sum())
            cost = ratio * fn + fp
            if cost < best_cost:
                best_cost = cost
                best_row = {
                    "threshold": round(float(t), 4),
                    "recall": round(1.0 - fn / n_pos, 4),
                    "fpr": round(fp / n_neg, 4),
                    "normalized_cost": round(cost / len(y_val), 5),
                }
        grid_out[f"fn_fp_{ratio}_to_1"] = best_row

    # Neyman-Pearson FPR <= 5%
    np_row: dict[str, Any] = {}
    for t in thresholds:
        pred = p_val >= t
        fpr = int((neg & pred).sum()) / n_neg
        if fpr <= 0.05:
            rec = int((pos & pred).sum()) / n_pos
            np_row = {"threshold": round(float(t), 4), "recall": round(rec, 4), "fpr": round(fpr, 4)}
            break
    grid_out["neyman_pearson_fpr_le_5pct"] = np_row
    return grid_out


def _seed_case_row(conn: Any, decision_id: str, res: dict[str, Any], features: dict[str, Any], policy_version: str) -> None:
    with immediate_tx(conn):
        conn.execute(
            """
            INSERT OR IGNORE INTO decisions (
                decision_id, idempotency_key, request_month, features_json, feature_sha256,
                model_version, rule_version, policy_version, champion_score, challenger_prob,
                conformal_set, action, limit_multiplier, reason_codes_json, kill_switch_mode,
                latency_ms, trace_id, hard_rule_hits_json, created_at
            ) VALUES (?, ?, 7, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision_id,
                f"ab_{decision_id}",
                json.dumps(features, separators=(",", ":"), ensure_ascii=True),
                res["feature_sha256"],
                res["model_version"],
                res["rule_version"],
                policy_version,
                res["champion_score"],
                res["challenger_prob"],
                res["conformal_set"],
                res["action"],
                res["limit_multiplier"],
                json.dumps(res["reason_codes"]),
                res["kill_switch_mode"],
                res["latency_ms"],
                f"tr_{decision_id}",
                json.dumps(res.get("hard_rule_hits") or []),
                datetime.now(UTC).isoformat(),
            ),
        )


def _strip_json_fences(raw_text: str) -> str:
    txt = raw_text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", txt, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else txt


_SKEPTIC_SYSTEM_PROMPT = """You are a stateless, conservative bank account-opening fraud Skeptic Reviewer.
You receive ONLY structured numeric/enum signals, calibrated fraud probability, Champion PDO score,
Mondrian conformal set, hard/soft rule hits, cohort statistics, and top SHAP risk factors.
You must decide whether to VETO a proposed relaxation back to manual_review.
Return STRICT JSON ONLY with keys:
- "veto_relaxation": boolean (true = block relaxation / keep safer action; false = no objection to relaxation)
- "reason_code": one of ["HIGH_CAL_PROB", "HARD_RULE_CONFLICT", "COHORT_RISK_ELEVATED", "CONFORMAL_GRAY_ZONE", "INSUFFICIENT_MITIGATING_SIGNAL", "CLEAR_LOW_RISK"]
No markdown, no extra text."""


def _make_live_skeptic_callable(
    *,
    base_url: str,
    model: str,
    api_key: str | None = None,
    timeout_s: float = 45.0,
) -> tuple[Any, dict[str, Any]]:
    stats: dict[str, Any] = {
        "llm_calls": 0,
        "llm_errors": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latencies_ms": [],
        "raw_votes": [],
    }
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    endpoint = f"{base_url.rstrip('/')}/chat/completions"

    def _call(sanitized_payload: dict[str, Any]) -> dict[str, Any]:
        stats["llm_calls"] += 1
        t0 = time.perf_counter()
        try:
            resp = httpx.post(
                endpoint,
                headers=headers,
                json={
                    "model": model,
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": _SKEPTIC_SYSTEM_PROMPT},
                        {"role": "user", "content": json.dumps(sanitized_payload, ensure_ascii=False)},
                    ],
                },
                timeout=timeout_s,
            )
            resp.raise_for_status()
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            stats["latencies_ms"].append(lat)
            body = resp.json()
            usage = body.get("usage") or {}
            stats["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            stats["completion_tokens"] += int(usage.get("completion_tokens") or 0)
            content = _strip_json_fences(str(body["choices"][0]["message"]["content"] or ""))
            parsed = json.loads(content)
            if not isinstance(parsed, dict) or not isinstance(parsed.get("veto_relaxation"), bool):
                raise TypeError("INVALID_SKEPTIC_JSON")
            stats["raw_votes"].append({
                "veto_relaxation": bool(parsed["veto_relaxation"]),
                "reason_code": str(parsed.get("reason_code") or "UNKNOWN"),
                "latency_ms": lat,
                "prob": float(sanitized_payload.get("challenger_prob") or 0.0),
                "conformal_set": str(sanitized_payload.get("conformal_set") or ""),
                "original_action": str(sanitized_payload.get("original_action") or ""),
            })
            return parsed
        except (httpx.HTTPError, TimeoutError, OSError, ValueError, KeyError, IndexError):
            stats["llm_errors"] += 1
            stats["latencies_ms"].append(round((time.perf_counter() - t0) * 1000.0, 2))
            raise

    return _call, stats


def _compute_cost_table(y_true_list: list[int], veto_list: list[bool]) -> dict[str, Any]:
    """Evaluate binary veto signal (True=block/flag, False=relax/approve) across 10:1/20:1/50:1 costs."""
    tp = sum(1 for y, v in zip(y_true_list, veto_list) if y == 1 and v)
    fp = sum(1 for y, v in zip(y_true_list, veto_list) if y == 0 and v)
    fn = sum(1 for y, v in zip(y_true_list, veto_list) if y == 1 and not v)
    tn = sum(1 for y, v in zip(y_true_list, veto_list) if y == 0 and not v)
    n = max(len(y_true_list), 1)
    pos = max(tp + fn, 1)
    neg = max(fp + tn, 1)
    return {
        "n": len(y_true_list),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(tp / max(tp + fp, 1), 4),
        "recall": round(tp / pos, 4),
        "fpr": round(fp / neg, 4),
        "normalized_cost_10_to_1": round((10 * fn + fp) / n, 4),
        "normalized_cost_20_to_1": round((20 * fn + fp) / n, 4),
        "normalized_cost_50_to_1": round((50 * fn + fp) / n, 4),
    }


def hypergeom_left_tail_p(tp: int, n_total: int, n_pos: int, n_flagged: int) -> float:
    """Exact one-sided hypergeometric p-value P(TP <= tp | n_flagged flags, n_pos frauds in n_total)."""
    if n_total <= 0 or n_pos <= 0 or n_flagged <= 0:
        return 1.0
    return round(float(hypergeom.cdf(tp, n_total, n_pos, n_flagged)), 6)


def ipw_expected_cost_bootstrap(
    y_true: list[int],
    veto_flags: list[bool],
    ipw_weights: list[float],
    *,
    fn_fp_ratio: float,
    n_boot: int = 1000,
    seed: int = 20270101,
) -> dict[str, float]:
    """Compute IPW-weighted normalized expected cost with stratified bootstrap 95% CI."""
    y = np.asarray(y_true, dtype=np.int64)
    v = np.asarray(veto_flags, dtype=bool)
    w = np.asarray(ipw_weights, dtype=np.float64)
    if y.size == 0 or float(w.sum()) <= 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    losses = np.where((y == 1) & (~v), fn_fp_ratio, np.where((y == 0) & v, 1.0, 0.0))
    point = float(np.sum(w * losses) / np.sum(w))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    idx_all = np.arange(y.size)
    for b in range(n_boot):
        samp = rng.choice(idx_all, size=y.size, replace=True)
        ws = w[samp]
        boots[b] = float(np.sum(ws * losses[samp]) / max(float(ws.sum()), 1e-9))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": round(point, 5), "ci95_low": round(float(lo), 5), "ci95_high": round(float(hi), 5)}


def run_ab_benchmark(
    *,
    llm_mode: str = "mock",
    base_url: str | None = None,
    model: str | None = None,
    out_path: pathlib.Path | None = None,
    work_db: pathlib.Path | None = None,
    n_cases: int = 100,
) -> dict[str, Any]:
    fp = json.loads((REPO_ROOT / "reports" / "frozen_policy_m6.json").read_text(encoding="utf-8"))
    policy_cfg = load_yaml("configs/split_policy.yaml")
    rule_cfg = load_yaml("configs/hard_rules_v1.yaml")
    pq = REPO_ROOT / policy_cfg["dataset"]["path"]

    champ = PDOScorecard.load(REPO_ROOT / fp["champion_path"])
    chall = MonotoneLightGBMChallenger.load(REPO_ROOT / fp["challenger_dir"])
    policy = PolicyParams(
        tau_rej=float(fp["tau_rej"]),
        tau_rev=float(fp["tau_rev"]),
        tau_step=float(fp["tau_step"]),
        q0=float(fp["q0"]),
        q1=float(fp["q1"]),
        min_product_limit=float(fp["min_product_limit"]),
        step_up_limit_multiplier=float(fp["step_up_limit_multiplier"]),
        model_version=str(fp["model_version"]),
        policy_version=str(fp["policy_version"]),
        prompt_version=str(fp["prompt_version"]),
    )

    # 1) M4-M5 tuning grid ONLY (strictly zero M6/M7 leakage!)
    df_all = pl.read_parquet(pq)
    df_m45 = df_all.filter(pl.col("month").is_in([4, 5]))
    X_m45, y_m45 = extract_features_and_label(df_m45, include_protected=False)
    p_m45 = chall.predict_proba_batch(X_m45)
    m45_grid = _cost_grid_m4_m5(y_m45, p_m45)

    # 2) Frozen one-shot M7 stratified 100-case benchmark
    df_m7 = df_all.filter(pl.col("month") == 7)
    X_m7, y_m7 = extract_features_and_label(df_m7, include_protected=False)
    p_champ_m7 = champ.predict_proba_batch(X_m7)
    p_chall_m7 = chall.predict_proba_batch(X_m7)
    acts_m7, _csets_m7, _ = apply_policy_batch(X_m7, p_champ_m7, p_chall_m7, rule_cfg, policy)

    # Stratified quotas: 25 reject, 25 manual_review, 25 step_up_cap, 25 approve (exact IPW weights stored!)
    rng = np.random.default_rng(20270101)
    strata = {
        "reject": (np.where(acts_m7 == "reject")[0], 25),
        "manual_review": (np.where(acts_m7 == "manual_review")[0], 25),
        "step_up_cap": (np.where(acts_m7 == "step_up_cap")[0], 25),
        "approve": (np.where(acts_m7 == "approve")[0], 25),
    }
    sampled: list[tuple[int, str, float]] = []
    strata_meta: dict[str, Any] = {}
    for s_name, (idxs, want) in strata.items():
        take = min(want, len(idxs))
        chosen = rng.choice(idxs, size=take, replace=False).tolist()
        ipw = (len(idxs) / take) if take > 0 else 0.0
        strata_meta[s_name] = {"pop_n": len(idxs), "sample_n": int(take), "ipw_weight": round(ipw, 4)}
        for i in chosen:
            sampled.append((int(i), s_name, ipw))
    sampled = sampled[:n_cases]

    idx_hash = hashlib.sha256(json.dumps([i for i, _, _ in sampled]).encode("utf-8")).hexdigest()

    # Prepare clean isolated work DB
    dbp = work_db or (REPO_ROOT / "reports" / "artifacts" / "ab_eval_m7.db")
    if dbp.exists():
        dbp.unlink()
    wconn = connect_audit_db(dbp, init_schema=True)
    raw_dicts = df_m7.to_dicts()

    arm_a_ok: list[bool] = []
    arm_b_ok: list[bool] = []
    arm_a_lat: list[float] = []
    arm_b_lat: list[float] = []
    gray_n = 0
    gray_veto_cnt = 0
    gray_fraud_saved = 0
    ipw_a_correct = 0.0
    ipw_b_correct = 0.0
    ipw_total = 0.0
    # Track raw Live-LLM Skeptic discrimination on proposed relaxations (step_up_cap / manual_review -> approve)
    live_y: list[int] = []
    live_veto: list[bool] = []
    always_veto: list[bool] = []
    live_fn_saved_vs_approve = 0
    live_fp_added_vs_approve = 0

    skeptic_fn = None
    llm_stats: dict[str, Any] | None = None
    eff_model = model or os.environ.get("RISKGUARD_LLM_MODEL", "wb/deepseek-v4.1-flash")
    eff_mode_label = llm_mode
    if llm_mode == "live":
        eff_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "").strip()
        if not eff_url:
            raise ValueError("Live mode requires --base-url or OPENAI_BASE_URL")
        api_key = os.environ.get("OPENAI_API_KEY", "").strip() or None
        skeptic_fn, llm_stats = _make_live_skeptic_callable(base_url=eff_url, model=eff_model, api_key=api_key)
        eff_mode_label = f"live_openai_compatible:{eff_model}"

    for seq, (row_i, _stratum, ipw_w) in enumerate(sampled):
        raw_row = raw_dicts[row_i]
        y_true = int(y_m7[row_i])
        did = f"m7ab_{seq:03d}"

        # Arm A: Deterministic gateway linear decision
        t0 = time.perf_counter()
        feat_row = {k: (float(v) if isinstance(v, (int, float, np.number)) else v) for k, v in X_m7.iloc[row_i].to_dict().items()}
        pc = float(p_champ_m7[row_i])
        pch = float(p_chall_m7[row_i])
        dec_obj = decide_single(
            features=feat_row,
            champion_prob=pc,
            challenger_prob=pch,
            rule_config=rule_cfg,
            policy=policy,
            kill_switch_mode="normal",
        )
        lat_a = round((time.perf_counter() - t0) * 1000.0, 3)
        arm_a_lat.append(lat_a)
        f_sha = hashlib.sha256(json.dumps(feat_row, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        res_a = {
            "feature_sha256": f_sha,
            "model_version": policy.model_version,
            "rule_version": dec_obj.rule_version,
            "champion_score": round(float(champ.prob_to_score(pc) if hasattr(champ, "prob_to_score") else 600.0 - 50.0 * pc), 4),
            "challenger_prob": round(pch, 6),
            "conformal_set": dec_obj.conformal_set,
            "action": dec_obj.action,
            "limit_multiplier": dec_obj.limit_multiplier,
            "reason_codes": dec_obj.reason_codes,
            "kill_switch_mode": dec_obj.kill_switch_mode,
            "latency_ms": lat_a,
            "hard_rule_hits": dec_obj.hard_rule_hits,
        }
        _seed_case_row(wconn, did, res_a, {"credit_risk_score": float(raw_row.get("credit_risk_score") or 0.0)}, policy.policy_version)

        # Correctness oracle: fraud should NOT be approved; non-fraud should NOT be rejected
        act_a = str(res_a["action"])
        ok_a = (act_a != "approve") if y_true == 1 else (act_a != "reject")

        # Arm B: Gray-zone bounded investigation + one-way Skeptic veto (0 LLM for approve!)
        t1 = time.perf_counter()
        if act_a == "approve":
            act_b = "approve"
        else:
            # Test relaxation candidate strictly on borderline tiers (manual_review / step_up_cap)
            is_borderline_relax = act_a in ("manual_review", "step_up_cap")
            prop_act = "approve" if is_borderline_relax else act_a
            if res_a["conformal_set"] == "{0,1}":
                gray_n += 1
            # In live mode, call LLM only on borderline relaxation proposals so reject/approve stay deterministic!
            call_llm_here = skeptic_fn if (skeptic_fn is not None and is_borderline_relax) else None
            before_votes = len(llm_stats["raw_votes"]) if llm_stats is not None else 0
            out_b = execute_gray_zone_investigation(
                dbp,
                decision_id=did,
                policy_version=policy.policy_version,
                proposed_action=prop_act,
                shap_top_factors=[{"feature": rc, "shap_value": 0.25} for rc in (res_a["reason_codes"] or ["RC_SHAP"])[:3]],
                skeptic_llm=call_llm_here,
            )
            act_b = str(out_b["final_action"])
            if llm_stats is not None and is_borderline_relax:
                voted = (
                    bool(llm_stats["raw_votes"][-1]["veto_relaxation"])
                    if len(llm_stats["raw_votes"]) > before_votes
                    else bool(out_b.get("veto_relaxation"))
                )
                live_y.append(y_true)
                live_veto.append(voted)
                always_veto.append(True)
                if voted and y_true == 1:
                    live_fn_saved_vs_approve += 1
                elif voted and y_true == 0:
                    live_fp_added_vs_approve += 1
            if out_b.get("veto_relaxation"):
                gray_veto_cnt += 1
                if y_true == 1:
                    gray_fraud_saved += 1
        arm_b_lat.append(round((time.perf_counter() - t1) * 1000.0, 3))
        ok_b = (act_b != "approve") if y_true == 1 else (act_b != "reject")

        arm_a_ok.append(ok_a)
        arm_b_ok.append(ok_b)
        ipw_total += ipw_w
        if ok_a:
            ipw_a_correct += ipw_w
        if ok_b:
            ipw_b_correct += ipw_w

    wconn.close()

    ka = sum(arm_a_ok)
    kb = sum(arm_b_ok)
    n_tot = len(sampled)
    fp_sha = hashlib.sha256((REPO_ROOT / "reports" / "frozen_policy_m6.json").read_bytes()).hexdigest()[:16]

    llm_diagnostics: dict[str, Any] | None = None
    if llm_stats is not None:
        lats = llm_stats["latencies_ms"]
        llm_diagnostics = {
            "model": eff_model,
            "llm_calls": llm_stats["llm_calls"],
            "llm_errors": llm_stats["llm_errors"],
            "prompt_tokens": llm_stats["prompt_tokens"],
            "completion_tokens": llm_stats["completion_tokens"],
            "total_tokens": llm_stats["prompt_tokens"] + llm_stats["completion_tokens"],
            "latency_p50_ms": round(float(np.percentile(lats, 50)), 2) if lats else None,
            "latency_p95_ms": round(float(np.percentile(lats, 95)), 2) if lats else None,
            "borderline_relaxation_audit": {
                "scope": "step_up_cap + manual_review cases where a relaxation to approve was proposed",
                "raw_llm_skeptic": _compute_cost_table(live_y, live_veto),
                "always_hold_baseline": _compute_cost_table(live_y, always_veto),
                "always_approve_baseline": _compute_cost_table(live_y, [False] * len(live_y)),
                "frauds_held_by_raw_llm": live_fn_saved_vs_approve,
                "goods_held_by_raw_llm": live_fp_added_vs_approve,
            },
        }

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(),
        "llm_mode": eff_mode_label,
        "temporal_isolation": {
            "train_months": [0, 1, 2, 3],
            "tuning_grid_months": [4, 5],
            "dev_debug_month": 6,
            "blind_eval_month": 7,
            "m7_index_sha256": idx_hash,
            "frozen_policy_sha256_16": fp_sha,
        },
        "honest_boundary": (
            "Executed with deterministic mock Skeptic veto policy (--llm-mode mock). "
            "Reports exact y_m7 decision accuracy, IPW weighting, 95% Wilson CI, and exact binomial McNemar test."
            if llm_mode == "mock"
            else (
                f"Executed LIVE against an OpenAI-compatible endpoint (model={eff_model}, temperature=0) "
                "ONLY on borderline relaxation proposals (step_up_cap + manual_review); approve/reject remained 0-LLM. "
                "Reports BOTH the one-way locked Arm B envelope and raw LLM Skeptic cost-ratio discrimination vs always-hold/always-approve baselines."
            )
        ),
        "m4_m5_cost_ratio_grid": m45_grid,
        "m7_population_size": len(df_m7),
        "m7_population_fraud_rate": round(float(y_m7.mean()), 6),
        "strata_sampling": strata_meta,
        "arm_a_linear_gateway": {
            "n": n_tot,
            "correct": ka,
            "accuracy": round(ka / n_tot, 4),
            "wilson_95_ci": list(wilson_ci_95(ka, n_tot)),
            "ipw_weighted_accuracy": round(ipw_a_correct / max(ipw_total, 1e-9), 4),
            "latency_p50_ms": round(float(np.percentile(arm_a_lat, 50)), 3),
            "latency_p95_ms": round(float(np.percentile(arm_a_lat, 95)), 3),
        },
        "arm_b_gray_zone_loop": {
            "n": n_tot,
            "correct": kb,
            "accuracy": round(kb / n_tot, 4),
            "wilson_95_ci": list(wilson_ci_95(kb, n_tot)),
            "ipw_weighted_accuracy": round(ipw_b_correct / max(ipw_total, 1e-9), 4),
            "latency_p50_ms": round(float(np.percentile(arm_b_lat, 50)), 3),
            "latency_p95_ms": round(float(np.percentile(arm_b_lat, 95)), 3),
            "gray_zone_cases_seen": gray_n,
            "relaxation_vetoes_triggered": gray_veto_cnt,
            "fraud_cases_held_by_veto": gray_fraud_saved,
        },
        "mcnemar_exact": exact_mcnemar(arm_a_ok, arm_b_ok),
    }
    if llm_diagnostics is not None:
        report["live_llm_diagnostics"] = llm_diagnostics
    dest = out_path or (REPO_ROOT / "reports" / ("v22_m7_ab_benchmark_live.json" if llm_mode == "live" else "v22_m7_ab_benchmark.json"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-mode", choices=["mock", "live"], default="mock")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default="wb/deepseek-v4.1-flash")
    ap.add_argument("--n-cases", type=int, default=100)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args()
    rep = run_ab_benchmark(
        llm_mode=args.llm_mode,
        base_url=args.base_url,
        model=args.model,
        n_cases=args.n_cases,
        out_path=args.out,
    )
    a, b, mc = rep["arm_a_linear_gateway"], rep["arm_b_gray_zone_loop"], rep["mcnemar_exact"]
    print(
        f"AB_OK mode={rep['llm_mode']} n={a['n']} armA={a['accuracy']} CI={a['wilson_95_ci']} IPW={a['ipw_weighted_accuracy']} "
        f"armB={b['accuracy']} CI={b['wilson_95_ci']} IPW={b['ipw_weighted_accuracy']} "
        f"vetoes={b['relaxation_vetoes_triggered']} held_fraud={b['fraud_cases_held_by_veto']} "
        f"mcnemar_b={mc['arm_a_only_ok_b']} c={mc['arm_b_only_ok_c']} p={mc['exact_p_value']}"
    )
    if "live_llm_diagnostics" in rep:
        ld = rep["live_llm_diagnostics"]
        ba = ld["borderline_relaxation_audit"]
        print(
            f"LIVE_LLM calls={ld['llm_calls']} errs={ld['llm_errors']} tok={ld['total_tokens']} "
            f"p50={ld['latency_p50_ms']}ms p95={ld['latency_p95_ms']}ms | "
            f"raw_skeptic={ba['raw_llm_skeptic']} | always_hold={ba['always_hold_baseline']} | always_approve={ba['always_approve_baseline']}"
        )
