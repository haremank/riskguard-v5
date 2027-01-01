"""SR 26-2 (2026-04-17, revising SR 11-7) + NIST AI RMF 1.0 Model Card builder."""
from __future__ import annotations

import hashlib
import json
import pathlib
from datetime import UTC, datetime
from typing import Any

from riskguard.config import REPO_ROOT


def _sha256_if_exists(path: pathlib.Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_model_card(
    *,
    eda_report: dict[str, Any],
    stage1_report: dict[str, Any],
    stage2_report: dict[str, Any],
    m7_report: dict[str, Any],
    harness_report: dict[str, Any],
    parity_report: dict[str, Any],
    out_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Assemble machine-readable governance model_card.json strictly from real measured JSONs."""
    fp = m7_report["frozen_policy"]
    card = {
        "schema_version": "1.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "system_name": "RiskGuard v5.0-Final",
        "governance_frameworks": [
            "FRB/OCC/FDIC SR 26-2 (2026-04-17, Revised Guidance on Model Risk Management, revising SR 11-7)",
            "NIST AI RMF 1.0",
            "ECOA / Regulation B (Adverse Action Notice principles)",
        ],
        "artifact_fingerprints_sha256": {
            "data_base_parquet": eda_report["file_info"].get("parquet_sha256"),
            "champion_no_age_json": _sha256_if_exists(REPO_ROOT / fp["champion_path"]),
            "challenger_no_age_booster_txt": _sha256_if_exists(REPO_ROOT / fp["challenger_dir"] / "lgbm_booster.txt"),
            "frozen_policy_m6_json": _sha256_if_exists(REPO_ROOT / "reports" / "frozen_policy_m6.json"),
            "hard_rules_v1_yaml": _sha256_if_exists(REPO_ROOT / "configs" / "hard_rules_v1.yaml"),
        },
        "data_and_temporal_split": {
            "dataset": eda_report["dataset"],
            "n_rows": eda_report["schema_check"]["n_rows"],
            "n_cols": eda_report["schema_check"]["n_cols"],
            "total_fraud": eda_report["total_fraud"],
            "overall_fraud_rate": eda_report["overall_fraud_rate"],
            "split_protocol": "M0-M3 train | M4 early-stop & Platt | M5 Mondrian CP & FN attribution | M6 rule/threshold sandbox | M7 single-run blind test",
            "dropped_constant_cols": ["device_fraud_count"],
            "min_product_limit": eda_report["proposed_credit_limit"]["min_tier"],
        },
        "models": {
            "champion": {
                "type": "Unweighted optbinning PDO Logistic Regression Scorecard (Good/Bad WOE, Jeffreys +0.5)",
                "class_weight": None,
                "all_betas_negative": stage1_report["variants"]["no_age"]["champion_meta"]["all_betas_negative"],
                "n_features_selected": stage1_report["variants"]["no_age"]["champion_meta"]["n_features_selected"],
                "collinearity_dropped": stage1_report["variants"]["no_age"]["champion_meta"]["collinearity_dropped"],
            },
            "challenger": {
                "type": "Empirically Monotone LightGBM + scale_pos_weight (no SMOTE) + M4 2-param Platt + TreeSHAP",
                "best_iteration": stage1_report["variants"]["no_age"]["challenger_meta"]["best_iteration"],
                "platt_a": stage1_report["variants"]["no_age"]["challenger_meta"]["platt_a"],
                "platt_b": stage1_report["variants"]["no_age"]["challenger_meta"]["platt_b"],
                "confirmed_monotone_features": stage1_report["variants"]["no_age"]["challenger_meta"]["confirmed_monotone_features"],
            },
        },
        "frozen_policy_m6": fp,
        "active_prompt_version": harness_report.get("prompt_version", fp.get("prompt_version")),
        "blind_test_m7_summary": {
            "executed_at": m7_report["executed_at"],
            "single_run_lock": True,
            "champion_m7": m7_report["metrics_m7"]["champion_no_age"],
            "challenger_m7": m7_report["metrics_m7"]["challenger_no_age"],
            "challenger_plus_rules_m7": m7_report["metrics_m7"]["challenger_plus_rules_operating_point"],
            "conformal_m7": m7_report["conformal_m7"],
            "fairness_m7": m7_report["fairness_m7"],
            "cbpe_m7_reconciliation": m7_report["cbpe_m7"],
            "drift_m7_vs_m0_m3": m7_report["drift_m7_vs_m0_m3"],
            "offline_ece_m4": stage1_report["variants"]["no_age"]["metrics_m4"]["challenger_platt"]["ece_15bin"],
            "offline_ece_m6": stage2_report["metrics_m6"]["challenger_no_age"]["ece_15bin"],
            "unlabeled_ece_claimed_on_m7": False,
        },
        "parity_and_determinism": {
            "n_samples": parity_report["n_samples"],
            "max_champion_score_diff": parity_report["max_champion_score_diff"],
            "max_challenger_prob_diff": parity_report["max_challenger_prob_diff"],
            "idempotency_409_conflict_ok": parity_report["idempotency_409_conflict_ok"],
            "latency_p95_ms": parity_report["latency_p95_ms"],
            "passed": parity_report["passed"],
        },
        "agent_governance_eval": {
            "prompt_version": harness_report.get("prompt_version", "prompt-triage-v1"),
            "llm_mode": harness_report["llm_mode"],
            "honest_boundary_note": harness_report["honest_boundary_note"],
            "merged_20_case_eval": {
                k: v for k, v in harness_report["merged_20_case_eval"].items() if k != "per_case"
            },
            "aida_asymmetric_check": harness_report["aida_asymmetric_check"],
            "verifier_unit_red_team_interception_rate": harness_report["red_team_10"]["interception_rate"],
            "red_team_scope_note": "verifier_unit_red_team validates verifier.py Fail-Closed deterministically (separate from live LLM injection fuzzing).",
        },
        "fairness_and_adverse_action": {
            "statutory_protected_attr": ["customer_age"],
            "sensitive_socioecon_attrs": ["income", "employment_status"],
            "excluded_from_primary_model": ["customer_age"],
            "excluded_from_reason_codes": ["customer_age", "income", "employment_status", "limit_to_income_proxy"],
        },
        "known_limitations": [
            "Single-dataset benchmark (Feedzai BAF Base.parquet); no real timestamps, device/account graphs, AML flows, post-origination delinquency/repayment tracking, or APR/cost-of-funds ROI.",
            "Single-node SQLite WAL + FastAPI prototype; no distributed queue or OLAP cluster.",
            (
                f"Agent evaluation executed live via {harness_report['llm_mode']} ({harness_report.get('prompt_version', 'v1')}); red_team_10 validates verifier.py unit defenses deterministically."
                if str(harness_report.get("llm_mode", "")).startswith("live_")
                else "Agent evaluation ran in deterministic mock mode because no live LLM API key was configured."
            ),
            "Monthly label lag (2 months) induces prior shift; M7 exhibits elevated base fraud rate relative to M0-M3.",
        ],
    }
    dest = out_path or (REPO_ROOT / "reports" / "model_card.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return card
