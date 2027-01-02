"""Kairos-Lite Agentic Experiment Guardrail & Dual-Signal Agent Drift Monitor (Optional Reference Module).

Inspired by `finic-ai/kairos` and the 2026-11 ACM Governance Control-Plane for Agentic AI:
- Enforces experiment budget & metadata/ledger blind-split checks (note: process-level guardrail,
  NOT OS-level container isolation; pass `blind_guard` to verify SHA-256 chain integrity around evals).
- Logs every proposal & outcome through OTel `gen_ai.*` JSONL spans.
- Never auto-deploys: promoted experiments stay `pending_human_approval`.
- Monitors dual-signal drift: (1) agent confidence distribution PSI, (2) action-mix TV distance.
"""
from __future__ import annotations

import math
import pathlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from riskguard.observability.otel_genai import (
    JsonlGenAISpanEmitter,
    build_genai_attributes,
)


class AgentExperimentProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposal_id: str = Field(min_length=3, max_length=64)
    dataset_id: str = Field(min_length=2, max_length=64)
    hypothesis: str = Field(min_length=5, max_length=500)
    feature_or_rule_summary: str = Field(min_length=3, max_length=500)
    touches_blind_split: bool = False
    model_id: str = "coding-agent"


@dataclass(frozen=True)
class ExperimentVerdict:
    proposal_id: str
    status: str  # "pending_human_approval" | "rejected_no_gain" | "blocked_budget" | "blocked_blind_lock"
    delta_pr_auc: float | None
    delta_roc_auc: float | None
    reason: str


class KairosExperimentSandbox:
    """Budgeted, blind-locked, OTel-traced sandbox for coding-agent optimization proposals."""

    def __init__(
        self,
        *,
        baseline_pr_auc: float,
        baseline_roc_auc: float,
        otel_sink_path: pathlib.Path | None = None,
        blind_guard: Any | None = None,
        max_experiments: int = 5,
        min_pr_gain: float = 0.002,
        max_roc_drop: float = 0.002,
    ) -> None:
        self.baseline_pr_auc = float(baseline_pr_auc)
        self.baseline_roc_auc = float(baseline_roc_auc)
        self.max_experiments = max_experiments
        self.min_pr_gain = min_pr_gain
        self.max_roc_drop = max_roc_drop
        self.used_experiments = 0
        self._blind_guard = blind_guard
        self._emitter = JsonlGenAISpanEmitter(otel_sink_path) if otel_sink_path else None

    def evaluate_proposal(
        self,
        proposal: AgentExperimentProposal,
        eval_fn: Callable[[AgentExperimentProposal], dict[str, float]],
    ) -> ExperimentVerdict:
        # Process-level guardrail: reject self-declared blind flags + suspicious metadata tokens.
        blob = f"{proposal.proposal_id} {proposal.hypothesis} {proposal.feature_or_rule_summary}".lower()
        has_blind_token = any(
            tok in blob for tok in ("blind_holdout", "m7_blind", "m7_test", "blind_test", "month 7", "month_7")
        )
        if proposal.touches_blind_split or has_blind_token:
            return self._record(
                proposal,
                ExperimentVerdict(
                    proposal.proposal_id, "blocked_blind_lock", None, None, "BLIND_SPLIT_ACCESS_FORBIDDEN"
                ),
            )
        if self.used_experiments >= self.max_experiments:
            return self._record(
                proposal,
                ExperimentVerdict(
                    proposal.proposal_id, "blocked_budget", None, None, f"EXPERIMENT_BUDGET_EXHAUSTED({self.max_experiments})"
                ),
            )
        self.used_experiments += 1
        ledger_before = self._blind_guard.verify_chain() if self._blind_guard is not None else None
        eval_exc: Exception | None = None
        metrics: dict[str, float] | None = None
        try:
            metrics = eval_fn(proposal)
        except Exception as exc:  # noqa: BLE001 — record failed sandbox runs cleanly in OTel
            eval_exc = exc
        finally:
            ledger_changed = (
                self._blind_guard is not None and self._blind_guard.verify_chain() != ledger_before
            )
        if ledger_changed:
            return self._record(
                proposal,
                ExperimentVerdict(
                    proposal.proposal_id, "blocked_blind_lock", None, None, "BLIND_LEDGER_CHANGED_DURING_EVAL"
                ),
            )
        if eval_exc is not None or metrics is None:
            return self._record(
                proposal,
                ExperimentVerdict(
                    proposal.proposal_id,
                    "rejected_no_gain",
                    None,
                    None,
                    f"EVAL_ERROR:{type(eval_exc).__name__}" if eval_exc is not None else "EVAL_EMPTY",
                ),
            )
        pr = float(metrics.get("pr_auc", float("nan")))
        roc = float(metrics.get("roc_auc", float("nan")))
        if not (math.isfinite(pr) and math.isfinite(roc)):
            return self._record(
                proposal,
                ExperimentVerdict(proposal.proposal_id, "rejected_no_gain", None, None, "NON_FINITE_METRICS"),
            )
        d_pr = round(pr - self.baseline_pr_auc, 6)
        d_roc = round(roc - self.baseline_roc_auc, 6)
        promoted = (d_pr >= self.min_pr_gain) and (d_roc >= -self.max_roc_drop)
        verdict = ExperimentVerdict(
            proposal_id=proposal.proposal_id,
            status="pending_human_approval" if promoted else "rejected_no_gain",
            delta_pr_auc=d_pr,
            delta_roc_auc=d_roc,
            reason="PROMOTED_TO_HUMAN_APPROVAL" if promoted else "INSUFFICIENT_SANDBOX_GAIN",
        )
        return self._record(proposal, verdict)

    def _record(self, proposal: AgentExperimentProposal, verdict: ExperimentVerdict) -> ExperimentVerdict:
        if self._emitter is not None:
            attrs = build_genai_attributes(
                operation="kairos_experiment_eval",
                system="kairos_lite_sandbox",
                model=proposal.model_id,
                extra={
                    "proposal_id": proposal.proposal_id,
                    "dataset_id": proposal.dataset_id,
                    "verdict_status": verdict.status,
                    "delta_pr_auc": verdict.delta_pr_auc,
                    "delta_roc_auc": verdict.delta_roc_auc,
                },
            )
            self._emitter.emit_span(name="kairos.evaluate_proposal", attributes=attrs)
        return verdict


def compute_dual_signal_agent_drift(
    baseline_confidences: np.ndarray,
    current_confidences: np.ndarray,
    baseline_actions: list[str],
    current_actions: list[str],
    *,
    n_bins: int = 10,
    psi_warn: float = 0.20,
    tv_warn: float = 0.15,
) -> dict[str, Any]:
    """Dual-signal Agent drift monitor (2026-11 ACM Control-Plane): confidence PSI + action-mix TV distance."""
    bc_raw = np.asarray(baseline_confidences, dtype=np.float64)
    cc_raw = np.asarray(current_confidences, dtype=np.float64)
    bc = bc_raw[np.isfinite(bc_raw)]
    cc = cc_raw[np.isfinite(cc_raw)]
    if bc.size == 0 or cc.size == 0 or len(baseline_actions) == 0 or len(current_actions) == 0:
        return {
            "confidence_psi": None,
            "action_tv_distance": None,
            "psi_warn_threshold": psi_warn,
            "tv_warn_threshold": tv_warn,
            "drift_alert": True,
            "recommendation": "INSUFFICIENT_DATA",
        }
    bc = np.clip(bc, 0.0, 1.0)
    cc = np.clip(cc, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    eps = 1e-4

    bh, _ = np.histogram(bc, bins=edges)
    ch, _ = np.histogram(cc, bins=edges)
    bp = np.maximum(bh / max(bh.sum(), 1), eps)
    cp = np.maximum(ch / max(ch.sum(), 1), eps)
    bp = bp / bp.sum()
    cp = cp / cp.sum()
    conf_psi = float(np.sum((cp - bp) * np.log(cp / bp)))

    cats = sorted(set(baseline_actions) | set(current_actions))
    bn = max(len(baseline_actions), 1)
    cn = max(len(current_actions), 1)
    tv_dist = 0.5 * sum(abs((baseline_actions.count(c) / bn) - (current_actions.count(c) / cn)) for c in cats)

    alert = (conf_psi >= psi_warn) or (tv_dist >= tv_warn)
    return {
        "confidence_psi": round(conf_psi, 6),
        "action_tv_distance": round(tv_dist, 6),
        "psi_warn_threshold": psi_warn,
        "tv_warn_threshold": tv_warn,
        "drift_alert": bool(alert),
        "recommendation": "PAUSE_AGENT_AND_REVIEW" if alert else "NOMINAL",
    }
