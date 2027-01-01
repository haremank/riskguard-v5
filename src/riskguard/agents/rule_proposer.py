"""Across-Case Rule Proposer: M5 False-Negative shallow tree attribution -> M6 sandbox backtest -> pending_human_approval.

STRICT ISOLATION: Never reads M7! Respects SQLite Refusal Safety hard lock on rejected expression_sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.tree import DecisionTreeClassifier

from riskguard.data.shared_features import CATEGORICAL_COLS, SENSITIVE_REASON_CODE_COLS


def _expression_sha256(expr_yaml: str) -> str:
    norm = " ".join(expr_yaml.strip().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _extract_conjunctive_leaves(
    tree: DecisionTreeClassifier,
    feature_names: list[str],
    X_m5_df: pd.DataFrame,
    y_m5_fn: np.ndarray,
    *,
    min_fn_support: int = 15,
) -> list[dict[str, Any]]:
    """Extract simple <=3-depth conjunctive rules with exact unweighted M5 FN counts."""
    t = tree.tree_
    candidates: list[dict[str, Any]] = []
    base_rate = float(y_m5_fn.mean())

    def dfs(node: int, conds: list[tuple[str, str, float]]) -> None:
        if t.feature[node] == -2:  # leaf
            if len(conds) == 0:
                return
            mask = _eval_rule_mask(X_m5_df, conds)
            tot_cnt = int(mask.sum())
            pos_cnt = int(y_m5_fn[mask].sum())
            if pos_cnt >= min_fn_support and tot_cnt > 0 and (pos_cnt / tot_cnt) > base_rate * 1.5:
                candidates.append({"conditions": conds, "m5_fn_hits": pos_cnt, "m5_total": tot_cnt})
            return
        fname = feature_names[int(t.feature[node])]
        thr = round(float(t.threshold[node]), 4)
        dfs(int(t.children_left[node]), conds + [(fname, "<=", thr)])
        dfs(int(t.children_right[node]), conds + [(fname, ">", thr)])

    dfs(0, [])
    candidates.sort(key=lambda c: (-c["m5_fn_hits"] / max(c["m5_total"], 1), -c["m5_fn_hits"]))
    return candidates


def _eval_rule_mask(X: pd.DataFrame, conds: list[tuple[str, str, float]]) -> np.ndarray:
    mask = np.ones(len(X), dtype=bool)
    for col, op, thr in conds:
        vals = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=np.float64)
        if op == "<=":
            mask &= (~np.isnan(vals)) & (vals <= thr)
        else:
            mask &= (~np.isnan(vals)) & (vals > thr)
    return mask


def propose_candidate_rules_m5_to_m6(
    *,
    X_m5: pd.DataFrame,
    y_m5: np.ndarray,
    baseline_flagged_m5: np.ndarray,
    X_m6: pd.DataFrame,
    y_m6: np.ndarray,
    baseline_flagged_m6: np.ndarray,
    existing_rule_masks_m6: dict[str, np.ndarray],
    conn: sqlite3.Connection,
    max_proposals: int = 3,
    min_samples_leaf: int = 200,
    min_fn_support: int = 15,
    max_delta_fpr: float | None = 0.015,
    min_lift: float = 1.5,
) -> list[dict[str, Any]]:
    """Mine M5 FN shallow tree leaves, backtest marginal Lift & Jaccard on M6, persist pending_human_approval."""
    # Exclude categorical, protected/sensitive, and high-missing raw columns (keep their __is_missing flags!).
    usable_cols = [
        c for c in X_m5.columns
        if c not in CATEGORICAL_COLS
        and c not in SENSITIVE_REASON_CODE_COLS
        and float(pd.to_numeric(X_m5[c], errors="coerce").isna().mean()) <= 0.05
    ]
    raw_mat = np.column_stack([pd.to_numeric(X_m5[c], errors="coerce").to_numpy(dtype=np.float64) for c in usable_cols])
    medians = np.nanmedian(raw_mat, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    inds = np.where(np.isnan(raw_mat))
    mat_m5 = raw_mat.copy()
    mat_m5[inds] = np.take(medians, inds[1])
    fn_target = ((y_m5 == 1) & (~np.asarray(baseline_flagged_m5, dtype=bool))).astype(np.int64)
    if int(fn_target.sum()) < 20:
        return []

    tree = DecisionTreeClassifier(
        max_depth=3, min_samples_leaf=min_samples_leaf, class_weight="balanced", random_state=42
    )
    tree.fit(mat_m5, fn_target)
    leaves = _extract_conjunctive_leaves(tree, usable_cols, X_m5, fn_target, min_fn_support=min_fn_support)

    n_fraud_m6 = max(int(y_m6.sum()), 1)
    n_good_m6 = max(int((y_m6 == 0).sum()), 1)
    base_flag = np.asarray(baseline_flagged_m6, dtype=bool)
    cum_flag = base_flag.copy()
    all_masks: dict[str, np.ndarray] = dict(existing_rule_masks_m6)
    proposals: list[dict[str, Any]] = []

    for leaf in leaves:
        if len(proposals) >= max_proposals:
            break
        conds = leaf["conditions"]
        mask_m6 = _eval_rule_mask(X_m6, conds)
        added_mask = mask_m6 & (~cum_flag)
        delta_tp = int(y_m6[added_mask].sum())
        delta_fp = int(((y_m6 == 0) & added_mask).sum())
        delta_rec = delta_tp / n_fraud_m6
        delta_fpr = delta_fp / n_good_m6
        cum_delta_fpr = int(((y_m6 == 0) & ((cum_flag | mask_m6) & (~base_flag))).sum()) / n_good_m6

        # v2.2/v6.3 cumulative FPR budget gate + redundancy gate
        if max_delta_fpr is not None and (delta_fpr > max_delta_fpr or cum_delta_fpr > max_delta_fpr):
            continue
        base_pos_rate_m6 = max(float(y_m6.mean()), 1e-6)
        cand_pos_rate_m6 = (delta_tp / int(added_mask.sum())) if int(added_mask.sum()) > 0 else 0.0
        if cand_pos_rate_m6 < base_pos_rate_m6 * min_lift and max_delta_fpr is not None:
            continue

        max_jaccard = 0.0
        for emask in all_masks.values():
            inter = int((mask_m6 & emask).sum())
            union = int((mask_m6 | emask).sum())
            max_jaccard = max(max_jaccard, inter / max(union, 1))
        if max_delta_fpr is not None and max_jaccard >= 0.80:
            continue

        # Build YAML proposal (ALWAYS pending_human_approval, NEVER auto-approved!)
        rule_id = f"CAND_{uuid.uuid4().hex[:8].upper()}"
        prod_conds: dict[str, float] = {}
        for f, op, thr in conds:
            prod_conds[f"{f}_le" if op == "<=" else f"{f}_gt"] = thr
        expr_dict = {
            "id": rule_id,
            "priority": 500 + len(proposals) * 10,
            "status": "pending_human_approval",
            "enabled": False,
            "mode": "shadow",
            "action": "step_up_cap",
            "reason_code": f"RC_{rule_id}",
            "depends_on": [],
            "source_month": 5,
            "sandbox_month": 6,
            "conditions": prod_conds,
            "conditions_list": [{"field": f, "op": op, "value": thr} for f, op, thr in conds],
        }
        expr_yaml = yaml.safe_dump(expr_dict, sort_keys=True)
        # F-03: hash BOTH action and conditions so mutating action changes the fingerprint.
        expr_sha = _expression_sha256(
            yaml.safe_dump({"action": expr_dict["action"], "conditions": expr_dict["conditions_list"]}, sort_keys=True)
        )

        # Respect SQLite Refusal Safety trigger: rejected expression_sha256 is permanently blocked!
        inserted = True
        rejection_blocked = False
        try:
            conn.execute(
                """
                INSERT INTO rule_candidates (
                    rule_id, rule_version, expression_yaml, expression_sha256,
                    source_month, sandbox_month, m6_delta_recall, m6_delta_fpr, m6_jaccard_max,
                    status
                ) VALUES (?, 'cand-v1', ?, ?, 5, 6, ?, ?, ?, 'pending_human_approval')
                """,
                (rule_id, expr_yaml, expr_sha, round(delta_rec, 6), round(delta_fpr, 6), round(max_jaccard, 6)),
            )
        except sqlite3.IntegrityError as exc:
            inserted = False
            rejection_blocked = "REFUSAL_SAFETY_VIOLATION" in str(exc)

        trace_out = {
            "needs_human_review": True,
            "rule_id": rule_id,
            "status": "pending_human_approval" if inserted else "blocked_refusal_safety",
            "m6_delta_recall": round(delta_rec, 6),
            "m6_delta_fpr": round(delta_fpr, 6),
            "m6_jaccard_max": round(max_jaccard, 6),
            "source_kind": "offline_strategy_miner",
        }
        # Honest boundary (v2.2): offline sklearn decision-tree miner is NOT an LLM tool-calling Agent;
        # record empty tool_calls_json and explicit execution_mode='rule_miner'.
        conn.execute(
            """
            INSERT INTO agent_traces (
                span_id, trace_id, decision_id, agent_kind, gen_ai_system, gen_ai_model,
                execution_mode, tool_calls_json, aida_triggered, verifier_passed, verifier_errors,
                output_json, fallback_used, created_at
            ) VALUES (?, ?, NULL, 'rule_proposer', 'deterministic_tree_miner', 'sklearn-dt-depth3',
                      'rule_miner', '[]',
                      0, 1, NULL, ?, 0, ?)
            """,
            (f"sp_{uuid.uuid4().hex[:16]}", f"tr_rule_{rule_id}", json.dumps(trace_out), datetime.now(UTC).isoformat()),
        )
        if inserted:
            cum_flag |= mask_m6
            all_masks[rule_id] = mask_m6
        proposals.append(
            {
                "rule_id": rule_id,
                "expression_sha256": expr_sha,
                "conditions": expr_dict["conditions"],
                "m5_fn_hits": leaf["m5_fn_hits"],
                "m6_hits": int(mask_m6.sum()),
                "m6_delta_tp": delta_tp,
                "m6_delta_fp": delta_fp,
                "m6_delta_recall": round(delta_rec, 6),
                "m6_delta_fpr": round(delta_fpr, 6),
                "m6_jaccard_max": round(max_jaccard, 6),
                "inserted": inserted,
                "blocked_by_refusal_safety": rejection_blocked,
                "status": "pending_human_approval" if inserted else "blocked_refusal_safety",
            }
        )
    return proposals
