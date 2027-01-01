"""CLI deterministic replay/diff and 1,000-row Offline-Online Parity validator (< 1e-6)."""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

import numpy as np
import polars as pl
from fastapi.testclient import TestClient

from riskguard.config import REPO_ROOT, load_yaml
from riskguard.data.shared_features import transform_batch_df
from riskguard.db import connect_audit_db
from riskguard.gateway.api import GatewayContext, create_app
from riskguard.gateway.decision_core import PolicyParams, decide_single
from riskguard.modeling.challenger import MonotoneLightGBMChallenger
from riskguard.modeling.scorecard import PDOScorecard


def load_policy_bundle(frozen_policy_path: pathlib.Path) -> tuple[PDOScorecard, MonotoneLightGBMChallenger, PolicyParams, dict[str, Any]]:
    """Single canonical policy/model bundle loader shared by FastAPI gateway and replay CLI."""
    fp = json.loads(frozen_policy_path.read_text(encoding="utf-8"))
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
        prompt_version=str(fp.get("prompt_version", "prompt-triage-v2")),
        cp_gray_zone_triggers_step_up=bool(fp.get("cp_gray_zone_triggers_step_up", True)),
        champion_tau_rej=float(fp["champion_tau_rej"]) if fp.get("champion_tau_rej") is not None else None,
        champion_tau_rev=float(fp["champion_tau_rev"]) if fp.get("champion_tau_rev") is not None else None,
        champion_tau_step=float(fp["champion_tau_step"]) if fp.get("champion_tau_step") is not None else None,
        champion_q0=float(fp["champion_q0"]) if fp.get("champion_q0") is not None else None,
        champion_q1=float(fp["champion_q1"]) if fp.get("champion_q1") is not None else None,
        rules_only_fallback_action=str(fp.get("rules_only_fallback_action", "manual_review")),  # type: ignore[arg-type]
    )
    return champ, chall, policy, fp


def _load_frozen(frozen_policy_path: pathlib.Path) -> tuple[PDOScorecard, MonotoneLightGBMChallenger, PolicyParams, dict[str, Any]]:
    return load_policy_bundle(frozen_policy_path)


def replay_audit_db(
    db_path: pathlib.Path,
    frozen_policy_path: pathlib.Path,
    rules_path: pathlib.Path,
) -> dict[str, Any]:
    """Re-score every row in decisions using exact decision_core.decide_single & diff."""
    champ, chall, policy, _ = _load_frozen(frozen_policy_path)
    rule_cfg = load_yaml(rules_path)
    conn = connect_audit_db(db_path, init_schema=False)
    rows = conn.execute("SELECT * FROM decisions ORDER BY created_at ASC").fetchall()
    conn.close()

    mismatches: list[dict[str, Any]] = []
    max_score_diff = 0.0
    max_prob_diff = 0.0

    for row in rows:
        features = json.loads(row["features_json"])
        champ_res = champ.predict_single(features, top_k_reasons=3)
        chall_res = chall.predict_single(features, include_shap=False)
        dec = decide_single(
            features=features,
            champion_prob=champ_res["prob"],
            challenger_prob=chall_res["prob"],
            rule_config=rule_cfg,
            policy=policy,
            kill_switch_mode=row["kill_switch_mode"],
        )
        sd = abs(champ_res["score"] - float(row["champion_score"]))
        pd_diff = abs(chall_res["prob"] - float(row["challenger_prob"]))
        max_score_diff = max(max_score_diff, sd)
        max_prob_diff = max(max_prob_diff, pd_diff)
        if dec.action != row["action"] or dec.conformal_set != row["conformal_set"] or sd > 1e-6 or pd_diff > 1e-6:
            mismatches.append(
                {
                    "decision_id": row["decision_id"],
                    "stored_action": row["action"],
                    "replay_action": dec.action,
                    "stored_cset": row["conformal_set"],
                    "replay_cset": dec.conformal_set,
                    "score_diff": sd,
                    "prob_diff": pd_diff,
                }
            )
    return {
        "n_replayed": len(rows),
        "n_mismatches": len(mismatches),
        "max_champion_score_diff": max_score_diff,
        "max_challenger_prob_diff": max_prob_diff,
        "passed": len(mismatches) == 0 and max_score_diff < 1e-6 and max_prob_diff < 1e-6,
        "mismatches": mismatches[:10],
    }


def run_parity_check(
    *,
    parquet_path: pathlib.Path,
    frozen_policy_path: pathlib.Path,
    rules_path: pathlib.Path,
    kill_switch_path: pathlib.Path,
    month: int = 6,
    n_samples: int = 1000,
    seed: int = 42,
    out_db_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Verify Offline Batch vs Online FastAPI /v1/risk/evaluate Parity < 1e-6 on 1,000 rows."""
    champ, chall, policy, _ = _load_frozen(frozen_policy_path)
    df_m = pl.read_parquet(parquet_path).filter(pl.col("month") == month)
    sample_pl = df_m.sample(n=min(n_samples, df_m.height), seed=seed)
    X_batch = transform_batch_df(sample_pl, include_protected=False)
    p_champ_batch = champ.predict_proba_batch(X_batch)
    s_champ_batch = champ.predict_score_batch(X_batch)
    p_chall_batch = chall.predict_proba_batch(X_batch)

    db_target: str | pathlib.Path = out_db_path if out_db_path is not None else ":memory:"
    ctx = GatewayContext(
        db_path=db_target,
        champion=champ,
        challenger=chall,
        policy=policy,
        rules_path=rules_path,
        kill_switch_path=kill_switch_path,
    )
    app = create_app(ctx)
    client = TestClient(app)

    raw_dicts = sample_pl.to_dicts()
    max_champ_score_diff = 0.0
    max_champ_prob_diff = 0.0
    max_chall_prob_diff = 0.0
    latencies: list[float] = []
    action_counts: dict[str, int] = {}

    for i, raw in enumerate(raw_dicts):
        resp = client.post(
            "/v1/risk/evaluate",
            json={"idempotency_key": f"parity_m{month}_{i}", "request_month": month, "features": raw},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        max_champ_score_diff = max(max_champ_score_diff, abs(body["champion_score"] - float(s_champ_batch[i])))
        max_champ_prob_diff = max(max_champ_prob_diff, abs(body["champion_prob"] - float(p_champ_batch[i])))
        max_chall_prob_diff = max(max_chall_prob_diff, abs(body["challenger_prob"] - float(p_chall_batch[i])))
        latencies.append(float(body["latency_ms"]))
        action_counts[body["action"]] = action_counts.get(body["action"], 0) + 1

    # Also verify exact CLI replay on those persisted records
    replay_ok: bool | None = None
    replay_res: dict[str, Any] = {"skipped": True}
    if out_db_path is not None:
        replay_res = replay_audit_db(out_db_path, frozen_policy_path, rules_path)
        replay_ok = bool(replay_res["passed"])

    # Also verify idempotency 200 replay & 409 conflict on sample 0
    r_same = client.post(
        "/v1/risk/evaluate",
        json={"idempotency_key": f"parity_m{month}_0", "request_month": month, "features": raw_dicts[0]},
    )
    tampered = dict(raw_dicts[0])
    base_crs = tampered.get("credit_risk_score")
    tampered["credit_risk_score"] = (float(base_crs) + 55.0) if base_crs is not None else 999.0
    r_diff = client.post(
        "/v1/risk/evaluate",
        json={"idempotency_key": f"parity_m{month}_0", "request_month": month, "features": tampered},
    )
    idem_replay_ok = r_same.status_code == 200 and r_same.headers.get("X-Idempotent-Replay") == "true"
    idem_conflict_ok = r_diff.status_code == 409

    passed = (
        max_champ_score_diff < 1e-6
        and max_champ_prob_diff < 1e-6
        and max_chall_prob_diff < 1e-6
        and idem_replay_ok
        and idem_conflict_ok
        and (replay_ok is not False)
    )
    return {
        "month": month,
        "n_samples": len(raw_dicts),
        "max_champion_score_diff": float(max_champ_score_diff),
        "max_champion_prob_diff": float(max_champ_prob_diff),
        "max_challenger_prob_diff": float(max_chall_prob_diff),
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 3),
        "latency_p99_ms": round(float(np.percentile(latencies, 99)), 3),
        "action_counts": action_counts,
        "idempotency_200_replay_ok": idem_replay_ok,
        "idempotency_409_conflict_ok": idem_conflict_ok,
        "replay_check": replay_res,
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RiskGuard deterministic replay & offline-online parity CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    v2_pol = REPO_ROOT / "reports" / "frozen_policy_m6_v2.json"
    default_pol = v2_pol if v2_pol.exists() else (REPO_ROOT / "reports" / "frozen_policy_m6.json")

    p_rep = sub.add_parser("replay", help="Replay SQLite decisions and diff against stored actions/scores.")
    p_rep.add_argument("--db", type=pathlib.Path, required=True)
    p_rep.add_argument("--policy", type=pathlib.Path, default=default_pol)
    p_rep.add_argument("--rules", type=pathlib.Path, default=REPO_ROOT / "configs" / "hard_rules_v1.yaml")

    p_par = sub.add_parser("parity", help="Verify offline-online parity (< 1e-6) on 1,000 samples.")
    p_par.add_argument("--parquet", type=pathlib.Path, default=REPO_ROOT / "data" / "Base.parquet")
    p_par.add_argument("--policy", type=pathlib.Path, default=default_pol)
    p_par.add_argument("--rules", type=pathlib.Path, default=REPO_ROOT / "configs" / "hard_rules_v1.yaml")
    p_par.add_argument("--kill-switch", type=pathlib.Path, default=REPO_ROOT / "configs" / "kill_switch.yaml")
    p_par.add_argument("--month", type=int, default=6)
    p_par.add_argument("--n", type=int, default=1000)
    p_par.add_argument("--out-db", type=pathlib.Path, default=REPO_ROOT / "reports" / "artifacts" / "parity_audit.db")
    p_par.add_argument("--out-json", type=pathlib.Path, default=REPO_ROOT / "reports" / "parity_check.json")

    args = parser.parse_args()
    if args.cmd == "replay":
        res = replay_audit_db(args.db, args.policy, args.rules)
        print(json.dumps(res, indent=2))
        raise SystemExit(0 if res["passed"] else 1)

    res = run_parity_check(
        parquet_path=args.parquet,
        frozen_policy_path=args.policy,
        rules_path=args.rules,
        kill_switch_path=args.kill_switch,
        month=args.month,
        n_samples=args.n,
        out_db_path=args.out_db,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
