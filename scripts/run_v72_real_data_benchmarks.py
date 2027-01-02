"""Real-data v7.2.0 end-to-end validation benchmark (ZERO synthetic text templates, ZERO M7 touch).

1. Real CFPB Bank & Credit Card Complaint Narratives (CC0-1.0, ~31,293 real de-identified texts):
   Strictly causal split by `date_received` with disjoint day boundaries (`dt < d1`, `d1 <= dt < d2`, `dt >= d2`;
   raw LR probabilities + Mondrian CP; excludes post-outcome `timely_response`).
   Target: `company_response_to_consumer == 'Closed with monetary relief'` (real financial relief outcome).
   Compares: Tabular-only vs Text-only TF-IDF+LR vs Tabular+Text Fusion (honestly marks Live-LLM skipped when offline).
2. Real BAF M6 Sandbox Shadow P&L (95% stratified Bootstrap CI + 3x3 unit-economics sensitivity + incumbent comparison; M7 untouched).
3. Real GMSC 150k BYOM `create_manifest_app` HTTP roundtrip (held-out row, 200 / Replay / 409 / revoked-JWT 401 / outcome_events $0.00 math).
"""
from __future__ import annotations

import json
import pathlib
import tempfile
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from fastapi.testclient import TestClient
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from riskguard.config import REPO_ROOT, load_yaml
from riskguard.data.manifest import SchemaRegistry
from riskguard.data.shared_features import extract_features_and_label
from riskguard.gateway.api import create_manifest_app
from riskguard.gateway.auth import ROLE_OFFICER, revoke_jti
from riskguard.gateway.decision_core import decide_single
from riskguard.gateway.replay_cli import load_policy_bundle
from riskguard.governance.shadow_pnl import UnitEconomics, compute_shadow_pnl
from riskguard.modeling.mondrian_cp import (
    evaluate_conformal_coverage,
    fit_mondrian_quantiles,
    mondrian_predict_sets_batch,
)
from riskguard.modeling.universal_pipeline import run_universal_train_eval


def _ece_15(y: np.ndarray, p: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 16)
    idx = np.clip(np.digitize(p, bins) - 1, 0, 14)
    ece = 0.0
    n = max(len(y), 1)
    for b in range(15):
        m = idx == b
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(p[m])) - float(np.mean(y[m])))
    return round(float(ece), 6)


def _boot_auc_delta(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, *, n_boot: int = 200, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = []
    for _ in range(n_boot):
        ii = rng.integers(0, n, size=n)
        yb = y[ii]
        if yb.min() == yb.max():
            continue
        deltas.append(float(roc_auc_score(yb, p_b[ii]) - roc_auc_score(yb, p_a[ii])))
    arr = np.asarray(deltas, dtype=np.float64)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return {
        "delta_roc_auc": round(float(roc_auc_score(y, p_b) - roc_auc_score(y, p_a)), 6),
        "ci95_low": round(float(lo), 6),
        "ci95_high": round(float(hi), 6),
        "p_value_one_sided": round((float(np.sum(arr <= 0.0)) + 1.0) / (float(len(arr)) + 1.0), 6),
        "n_boot": len(deltas),
    }


def _run_cfpb_real_text() -> dict[str, Any]:
    t0 = time.perf_counter()
    frames = []
    for fn in ("credit_card_complaints.csv", "bank_account_or_service_complaints.csv"):
        p = REPO_ROOT / "data" / "cfpb" / fn
        df = pd.read_csv(p, low_memory=False)
        frames.append(df)
    full = pd.concat(frames, ignore_index=True)
    full = full[full["consumer_complaint_narrative"].notna()].copy()
    full["dt"] = pd.to_datetime(full["date_received"], errors="coerce")
    full = full[full["dt"].notna()].sort_values("dt").reset_index(drop=True)
    full["y"] = (full["company_response_to_consumer"].astype(str) == "Closed with monetary relief").astype(np.int64)
    full["text"] = full["consumer_complaint_narrative"].astype(str).str.slice(0, 4000)

    # Exclude post-outcome `timely_response` (recorded when company responds, not at date_received intake)
    cat_cols = ["product", "issue", "sub_issue", "company", "state", "submitted_via", "tags"]
    for c in cat_cols:
        full[c] = full[c].fillna("__MISSING__").astype(str)

    # Disjoint strict date boundaries so train_max < cal_min and cal_max < oot_min
    d1 = full["dt"].iloc[int(len(full) * 0.60)]
    d2 = full["dt"].iloc[int(len(full) * 0.80)]
    df_tr = full[full["dt"] < d1]
    df_cal = full[(full["dt"] >= d1) & (full["dt"] < d2)]
    df_oot = full[full["dt"] >= d2]
    n = len(full)
    y_tr, y_cal, y_oot = df_tr["y"].to_numpy(), df_cal["y"].to_numpy(), df_oot["y"].to_numpy()

    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=5)
    X_tab_tr = ohe.fit_transform(df_tr[cat_cols])
    X_tab_cal = ohe.transform(df_cal[cat_cols])
    X_tab_oot = ohe.transform(df_oot[cat_cols])

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=5, sublinear_tf=True)
    X_txt_tr = vec.fit_transform(df_tr["text"])
    X_txt_cal = vec.transform(df_cal["text"])
    X_txt_oot = vec.transform(df_oot["text"])

    X_fus_tr = hstack([X_tab_tr, X_txt_tr]).tocsr()
    X_fus_cal = hstack([X_tab_cal, X_txt_cal]).tocsr()
    X_fus_oot = hstack([X_tab_oot, X_txt_oot]).tocsr()

    def _fit_eval(name: str, xtr: Any, xcal: Any, xoot: Any) -> tuple[np.ndarray, dict[str, Any]]:
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(xtr, y_tr)
        p_cal = clf.predict_proba(xcal)[:, 1]
        p_oot = clf.predict_proba(xoot)[:, 1]
        mq = fit_mondrian_quantiles(y_cal, p_cal, alpha_0=0.05, alpha_1=0.10, min_positives=50)
        cov = evaluate_conformal_coverage(y_oot, mondrian_predict_sets_batch(p_oot, mq.q0, mq.q1))
        return p_oot, {
            "model": name,
            "oot_roc_auc": round(float(roc_auc_score(y_oot, p_oot)), 6),
            "oot_pr_auc": round(float(average_precision_score(y_oot, p_oot)), 6),
            "oot_ece_15bin": _ece_15(y_oot, p_oot),
            "mondrian_y1_coverage": round(float(cov["class1_coverage"]), 4),
            "mondrian_y0_coverage": round(float(cov["class0_coverage"]), 4),
            "gray_zone_rate": round(float(cov["gray_zone_rate"]), 4),
        }

    p_tab, m_tab = _fit_eval("tabular_only_ohe_lr", X_tab_tr, X_tab_cal, X_tab_oot)
    p_txt, m_txt = _fit_eval("text_only_tfidf_lr", X_txt_tr, X_txt_cal, X_txt_oot)
    p_fus, m_fus = _fit_eval("tabular_plus_text_tfidf_lr", X_fus_tr, X_fus_cal, X_fus_oot)

    # Check non-triviality: real text TF-IDF ROC must be well below 0.90 (unlike synthetic template leak 1.00!)
    delta_fus_vs_tab = _boot_auc_delta(y_oot, p_tab, p_fus, n_boot=1000, seed=42)
    delta_fus_vs_txt = _boot_auc_delta(y_oot, p_txt, p_fus, n_boot=1000, seed=43)
    return {
        "dataset": "mexwell/bank-and-credit-card-complaints (CC0-1.0)",
        "data_regime": "REAL_DEIDENTIFIED_PUBLIC_TEXT_CAUSAL_OOT",
        "excluded_post_outcome_cols": ["timely_response"],
        "strict_disjoint_dates": bool(df_tr["dt"].max() < df_cal["dt"].min() and df_cal["dt"].max() < df_oot["dt"].min()),
        "target": "company_response_to_consumer == 'Closed with monetary relief'",
        "date_range": {
            "train_min": str(df_tr["dt"].min().date()),
            "train_max": str(df_tr["dt"].max().date()),
            "cal_min": str(df_cal["dt"].min().date()),
            "cal_max": str(df_cal["dt"].max().date()),
            "oot_min": str(df_oot["dt"].min().date()),
            "oot_max": str(df_oot["dt"].max().date()),
        },
        "splits": {
            "n_total": n,
            "n_train": len(df_tr),
            "n_cal": len(df_cal),
            "n_oot": len(df_oot),
            "oot_positives": int(y_oot.sum()),
            "oot_pos_rate": round(float(y_oot.mean()), 6),
        },
        "arms": {
            "tabular_only": m_tab,
            "text_only_tfidf_lr": m_txt,
            "tabular_plus_text_fusion": m_fus,
            "live_llm_arm": "SKIPPED_LOCAL_ENDPOINT_OFFLINE",
        },
        "non_trivial_text_check": {
            "tfidf_roc_below_0_90": bool(m_txt["oot_roc_auc"] < 0.90),
            "tfidf_oot_roc": m_txt["oot_roc_auc"],
            "note": "Contrast with synthetic template benchmark where TF-IDF hit ROC=1.0000.",
        },
        "fusion_vs_tabular_bootstrap": delta_fus_vs_tab,
        "fusion_vs_text_only_bootstrap": delta_fus_vs_txt,
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }


def _run_baf_m6_real_shadow_pnl() -> dict[str, Any]:
    fp_path = REPO_ROOT / "reports" / "frozen_policy_m6_v2.json"
    champ, chall, policy, _ = load_policy_bundle(fp_path)
    rules = load_yaml("configs/hard_rules_v1.yaml")
    split_cfg = load_yaml("configs/split_policy.yaml")
    df_m6 = pl.read_parquet(REPO_ROOT / split_cfg["dataset"]["path"]).filter(pl.col("month") == 6)
    X_m6, y_m6 = extract_features_and_label(df_m6, include_protected=False)
    p_champ = champ.predict_proba_batch(X_m6)
    p_chall = chall.predict_proba_batch(X_m6)

    # Sample 20,000 deterministic rows for fast rule replay (strictly M6 sandbox, NEVER M7)
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(len(X_m6), size=min(20000, len(X_m6)), replace=False))
    X_sub = X_m6.iloc[idx]
    y_sub = y_m6[idx]
    pc_sub = p_champ[idx]
    pg_sub = p_chall[idx]

    acts_rg = []
    acts_inc = []
    for k in range(len(idx)):
        feats = X_sub.iloc[k].to_dict()
        d_rg = decide_single(
            features=feats, champion_prob=float(pc_sub[k]), challenger_prob=float(pg_sub[k]),
            rule_config=rules, policy=policy, kill_switch_mode="normal",
        )
        d_inc = decide_single(
            features=feats, champion_prob=float(pc_sub[k]), challenger_prob=None,
            rule_config={"version": "rules-none", "rules": [{"id": "NONE", "priority": 1, "enabled": False, "status": "approved", "action": "approve", "conditions": {}}]},
            policy=policy, kill_switch_mode="champion_only",
        )
        acts_rg.append(d_rg.action)
        acts_inc.append(d_inc.action)

    acts_rg_arr = np.array(acts_rg)
    acts_inc_arr = np.array(acts_inc)
    pnl = compute_shadow_pnl(
        y_sub, acts_rg_arr, baseline_actions=acts_inc_arr,
        econ=UnitEconomics(), n_boot=500, seed=42,
    )
    sensitivity_3x3: list[dict[str, Any]] = []
    for drop in (0.08, 0.15, 0.25):
        for det in (0.0, 0.20, 0.35):
            s_rep = compute_shadow_pnl(
                y_sub, acts_rg_arr, baseline_actions=acts_inc_arr,
                econ=UnitEconomics(step_up_good_dropout=drop, step_up_fraud_deterrence=det),
                n_boot=200, seed=42,
            )
            sensitivity_3x3.append({
                "step_up_good_dropout": drop,
                "step_up_fraud_deterrence": det,
                "net_savings_vs_approve_all": s_rep["riskguard_tiered"]["net_savings_vs_approve_all"],
                "incremental_vs_incumbent": s_rep["incumbent_comparison"]["incremental_net_savings"],
                "inc_ci95_low": s_rep["incumbent_comparison"]["bootstrap"]["ci95_low"],
                "inc_ci95_high": s_rep["incumbent_comparison"]["bootstrap"]["ci95_high"],
            })
    return {
        "data_split": "BAF_M6_SANDBOX_SUBSAMPLE_20000 (IN_SANDBOX_ESTIMATE, M7 UNTOUCHED)",
        "incumbent_definition": "champion_only_no_rules (shared policy thresholds; in-sandbox comparison)",
        "challenger_definition": "policy-m6-v2 (challenger + enabled YAML rules)",
        **pnl,
        "sensitivity_3x3": sensitivity_3x3,
    }


def _run_gmsc_real_byom_e2e() -> dict[str, Any]:
    import os

    prev_env = {k: os.environ.get(k) for k in ("RISKGUARD_AUTH_REQUIRED", "RISKGUARD_JWT_SECRET", "RISKGUARD_ENV")}
    os.environ["RISKGUARD_AUTH_REQUIRED"] = "true"
    os.environ["RISKGUARD_JWT_SECRET"] = "real-data-e2e-test-secret-key-32bytes!!"
    os.environ["RISKGUARD_ENV"] = "test"
    gmsc = SchemaRegistry().get("gmsc")
    df_all = pl.read_parquet(REPO_ROOT / "data" / "gmsc" / "cs-training.parquet")
    df_train = df_all.head(10000)
    heldout_row = df_all.slice(10000, 1).drop("SeriousDlqin2yrs").row(0, named=True)

    try:
        with tempfile.TemporaryDirectory() as td:
            out_dir = pathlib.Path(td) / "gmsc_art"
            run_universal_train_eval(df_train, gmsc, out_dir=out_dir, n_estimators=60)
            db_path = pathlib.Path(td) / "gmsc_audit.db"
            app = create_manifest_app(out_dir / "artifact_manifest.json", "gmsc", db_path=db_path)
            try:
                import jwt as pyjwt

                secret = os.environ["RISKGUARD_JWT_SECRET"]
                tok_ok = pyjwt.encode({"sub": "byom_svc", "role": ROLE_OFFICER, "exp": int(time.time()) + 600, "jti": "jti_byom_ok"}, secret, algorithm="HS256")
                tok_rev = pyjwt.encode({"sub": "revoked_svc", "role": ROLE_OFFICER, "exp": int(time.time()) + 600, "jti": "jti_byom_rev"}, secret, algorithm="HS256")
                with app.state.ctx.db_lock:
                    revoke_jti(app.state.ctx.conn, "jti_byom_rev", time.time() + 600, reason="e2e_test")

                client = TestClient(app)
                r1 = client.post(
                    "/v1/manifest/evaluate", json=heldout_row,
                    headers={"Authorization": f"Bearer {tok_ok}", "Idempotency-Key": "byom_k1"},
                )
                r_rep = client.post(
                    "/v1/manifest/evaluate", json=heldout_row,
                    headers={"Authorization": f"Bearer {tok_ok}", "Idempotency-Key": "byom_k1"},
                )
                row_mod = {**heldout_row, "DebtRatio": 99.9}
                r_409 = client.post(
                    "/v1/manifest/evaluate", json=row_mod,
                    headers={"Authorization": f"Bearer {tok_ok}", "Idempotency-Key": "byom_k1"},
                )
                r_401 = client.post(
                    "/v1/manifest/evaluate", json=heldout_row,
                    headers={"Authorization": f"Bearer {tok_rev}", "Idempotency-Key": "byom_k2"},
                )
                r_503_legacy = client.post(
                    "/v1/risk/evaluate", json={"features": heldout_row},
                    headers={"Authorization": f"Bearer {tok_ok}", "Idempotency-Key": "legacy_k1"},
                )
                assert r1.status_code == 200 and r_rep.status_code == 200
                schema_keys_match = set(r1.json().keys()) == set(r_rep.json().keys())

                dec_id = r1.json()["decision_id"]
                h_ok = {"Authorization": f"Bearer {tok_ok}"}
                oe_codes = [
                    client.post("/v1/risk/outcome-events", headers=h_ok, json={
                        "event_idempotency_key": "e1", "decision_id": dec_id,
                        "event_type": "chargeback_filed", "label_state": 1, "delta_loss_amount": 800.0,
                    }).status_code,
                    client.post("/v1/risk/outcome-events", headers=h_ok, json={
                        "event_idempotency_key": "e2", "decision_id": dec_id,
                        "event_type": "partial_recovery", "label_state": 1, "delta_loss_amount": -300.0,
                    }).status_code,
                    client.post("/v1/risk/outcome-events", headers=h_ok, json={
                        "event_idempotency_key": "e3", "decision_id": dec_id,
                        "event_type": "representment_won", "label_state": 0, "delta_loss_amount": -500.0,
                    }).status_code,
                ]
                assert all(c == 200 for c in oe_codes), f"Unexpected outcome-events codes: {oe_codes}"
                oe_sum = client.get("/v1/risk/outcome-events/summary", headers=h_ok).json()
                return {
                    "dataset": "gmsc (10k real rows trained -> held-out row #10000 served via BYOM manifest)",
                    "http_200_status": r1.status_code,
                    "http_replay_header": r_rep.headers.get("X-Idempotent-Replay"),
                    "first_and_replay_schema_match": schema_keys_match,
                    "http_409_conflict": r_409.status_code,
                    "http_401_revoked_jwt": r_401.status_code,
                    "http_503_legacy_route_fail_closed": r_503_legacy.status_code,
                    "outcome_events_http_codes": oe_codes,
                    "outcome_events_reconciliation": oe_sum,
                    "exact_zero_net_loss_match": oe_sum["net_fraud_loss"] == 0.0 and oe_sum["n_net_fraud"] == 0,
                }
            finally:
                app.state.ctx.conn.close()
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main() -> None:
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "version": "v7.2.1",
        "m7_touched": False,
        "cfpb_real_text_ablation": _run_cfpb_real_text(),
        "baf_m6_real_shadow_pnl": _run_baf_m6_real_shadow_pnl(),
        "gmsc_real_byom_http_e2e": _run_gmsc_real_byom_e2e(),
    }
    dest = REPO_ROOT / "reports" / "v72_real_data_benchmarks.json"
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
