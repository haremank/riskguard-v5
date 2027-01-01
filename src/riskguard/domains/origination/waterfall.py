"""Low-cost-first Credit Origination waterfall (Knockout -> Fraud Fast-Screen -> Soft/Hard Pull -> DTI/APR/Counteroffer).

Prevents wasted bureau hard-pull fees and protects applicant credit reports on early knockouts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Protocol

OriginationAction = Literal["approve", "counteroffer", "manual_review", "decline"]


class BureauPort(Protocol):
    """Port abstracting external credit bureau pulls (FCRA permissible purpose gated)."""

    def soft_pull(self, applicant_token: str) -> dict[str, float]: ...

    def hard_pull(self, applicant_token: str, *, consent_granted: bool) -> dict[str, float]: ...


@dataclass(frozen=True)
class OriginationRequest:
    applicant_token: str
    requested_limit: float
    monthly_income: float
    existing_monthly_debt: float
    annual_term_months: int = 12
    fraud_score: float = 0.0
    knockout_reasons: tuple[str, ...] = ()
    hard_pull_consent: bool = False
    jurisdiction: Literal["US", "US-CO", "EU"] = "US"


@dataclass(frozen=True)
class OriginationDecision:
    action: OriginationAction
    approved_limit: float
    apr: float | None
    dti_post_loan: float | None
    counteroffer_limit: float | None
    soft_pull_called: bool
    hard_pull_called: bool
    stage_terminated: str
    internal_reason_codes: list[str] = field(default_factory=list)
    pd_12m: float | None = None


def _estimate_monthly_payment(principal: float, apr: float, term_months: int) -> float:
    r = max(apr, 0.0) / 12.0
    n = max(term_months, 1)
    if r <= 1e-9:
        return principal / n
    return principal * (r * (1.0 + r) ** n) / (((1.0 + r) ** n) - 1.0)


def _risk_based_apr(pd_12m: float, *, base_apr: float = 0.08, lgd: float = 0.65, max_apr: float = 0.3599) -> float:
    expected_loss_rate = pd_12m * lgd
    return round(min(max_apr, base_apr + 1.35 * expected_loss_rate), 4)


def run_origination_waterfall(
    req: OriginationRequest,
    bureau: BureauPort,
    *,
    fraud_reject_tau: float = 0.25,
    max_dti: float = 0.43,
    min_limit: float = 500.0,
) -> OriginationDecision:
    """Execute staged credit origination keeping zero bureau pulls on knockout or fraud fast-reject."""
    # Fail-Closed guard: reject NaN/Inf numeric inputs before any comparison can silently pass.
    if not all(
        math.isfinite(float(x))
        for x in (req.fraud_score, req.requested_limit, req.monthly_income, req.existing_monthly_debt)
    ):
        return OriginationDecision(
            action="manual_review",
            approved_limit=0.0,
            apr=None,
            dti_post_loan=None,
            counteroffer_limit=None,
            soft_pull_called=False,
            hard_pull_called=False,
            stage_terminated="S0_INVALID_NUMERIC_INPUT",
            internal_reason_codes=["INVALID_NUMERIC_INPUT"],
        )

    # Stage 1: Zero-cost knockout policy
    if req.knockout_reasons:
        return OriginationDecision(
            action="decline",
            approved_limit=0.0,
            apr=None,
            dti_post_loan=None,
            counteroffer_limit=None,
            soft_pull_called=False,
            hard_pull_called=False,
            stage_terminated="S1_KNOCKOUT",
            internal_reason_codes=list(req.knockout_reasons),
        )

    # Stage 2: Application fraud fast-screen (0 bureau pulls on clear fraud)
    if req.fraud_score >= fraud_reject_tau:
        return OriginationDecision(
            action="decline",
            approved_limit=0.0,
            apr=None,
            dti_post_loan=None,
            counteroffer_limit=None,
            soft_pull_called=False,
            hard_pull_called=False,
            stage_terminated="S2_FRAUD_FAST_REJECT",
            internal_reason_codes=["FRAUD_RISK_HIGH"],
        )

    # Stage 3: Soft pull pre-qualification
    soft = bureau.soft_pull(req.applicant_token)
    pd_soft = float(soft.get("pd_12m", 0.10))
    if not math.isfinite(pd_soft):
        return OriginationDecision(
            action="manual_review",
            approved_limit=0.0,
            apr=None,
            dti_post_loan=None,
            counteroffer_limit=None,
            soft_pull_called=True,
            hard_pull_called=False,
            stage_terminated="S3_INVALID_PD_SOFT",
            internal_reason_codes=["INVALID_NUMERIC_INPUT"],
        )
    if pd_soft >= 0.25:
        return OriginationDecision(
            action="decline",
            approved_limit=0.0,
            apr=None,
            dti_post_loan=None,
            counteroffer_limit=None,
            soft_pull_called=True,
            hard_pull_called=False,
            stage_terminated="S3_SOFT_PULL_DECLINE",
            internal_reason_codes=["HIGH_DELINQUENCY_RISK"],
            pd_12m=pd_soft,
        )

    # Stage 4: Consent-gated Hard Pull
    if not req.hard_pull_consent:
        return OriginationDecision(
            action="manual_review",
            approved_limit=0.0,
            apr=None,
            dti_post_loan=None,
            counteroffer_limit=None,
            soft_pull_called=True,
            hard_pull_called=False,
            stage_terminated="S4_AWAITING_HARD_PULL_CONSENT",
            internal_reason_codes=["CONSENT_REQUIRED"],
            pd_12m=pd_soft,
        )

    hard = bureau.hard_pull(req.applicant_token, consent_granted=True)
    pd_12m = float(hard.get("pd_12m", pd_soft))
    if not math.isfinite(pd_12m):
        return OriginationDecision(
            action="manual_review",
            approved_limit=0.0,
            apr=None,
            dti_post_loan=None,
            counteroffer_limit=None,
            soft_pull_called=True,
            hard_pull_called=True,
            stage_terminated="S4_INVALID_PD_HARD",
            internal_reason_codes=["INVALID_NUMERIC_INPUT"],
        )
    apr = _risk_based_apr(pd_12m)

    # Stage 5: Affordability (DTI) & Risk-Based Pricing / Counteroffer
    inc = max(req.monthly_income, 1e-6)
    pmt_req = _estimate_monthly_payment(req.requested_limit, apr, req.annual_term_months)
    dti_req = (req.existing_monthly_debt + pmt_req) / inc
    if dti_req <= max_dti and pd_12m < 0.18:
        return OriginationDecision(
            action="approve",
            approved_limit=round(req.requested_limit, 2),
            apr=apr,
            dti_post_loan=round(dti_req, 4),
            counteroffer_limit=None,
            soft_pull_called=True,
            hard_pull_called=True,
            stage_terminated="S5_APPROVED",
            internal_reason_codes=[],
            pd_12m=pd_12m,
        )

    # Compute maximum affordable counteroffer limit instead of naive 50% haircut.
    dti_exceeded = dti_req > max_dti
    pd_elevated = pd_12m >= 0.18
    co_reasons = []
    if dti_exceeded:
        co_reasons.append("DTI_EXCEEDS_POLICY_LIMIT")
    if pd_elevated:
        co_reasons.append("HIGH_DELINQUENCY_RISK")
    headroom = max_dti * inc - req.existing_monthly_debt
    if headroom > 0 and pd_12m < 0.22:
        unit_pmt = _estimate_monthly_payment(1.0, apr, req.annual_term_months)
        dti_cap = headroom / max(unit_pmt, 1e-9)
        # Apply genuine risk-adjusted limit haircut (75%) when DTI passes but PD is elevated (never emit equal-amount counteroffer!)
        affordable = min(req.requested_limit * 0.75, dti_cap) if (not dti_exceeded and pd_elevated) else min(req.requested_limit, dti_cap)
        if affordable >= min_limit:
            pmt_co = _estimate_monthly_payment(affordable, apr, req.annual_term_months)
            return OriginationDecision(
                action="counteroffer",
                approved_limit=0.0,
                apr=apr,
                dti_post_loan=round((req.existing_monthly_debt + pmt_co) / inc, 4),
                counteroffer_limit=round(affordable, 2),
                soft_pull_called=True,
                hard_pull_called=True,
                stage_terminated="S5_COUNTEROFFER_DTI" if dti_exceeded else "S5_COUNTEROFFER_PD",
                internal_reason_codes=co_reasons or ["HIGH_DELINQUENCY_RISK"],
                pd_12m=pd_12m,
            )

    decline_reasons = (
        ["DTI_EXCEEDS_POLICY_LIMIT", "INSUFFICIENT_INCOME_CAPACITY"]
        if dti_exceeded
        else ["HIGH_DELINQUENCY_RISK"]
    )
    if dti_exceeded and pd_elevated:
        decline_reasons = ["HIGH_DELINQUENCY_RISK", "DTI_EXCEEDS_POLICY_LIMIT", "INSUFFICIENT_INCOME_CAPACITY"]
    return OriginationDecision(
        action="decline",
        approved_limit=0.0,
        apr=None,
        dti_post_loan=round(dti_req, 4),
        counteroffer_limit=None,
        soft_pull_called=True,
        hard_pull_called=True,
        stage_terminated="S5_AFFORDABILITY_DECLINE" if dti_exceeded else "S5_CREDIT_RISK_DECLINE",
        internal_reason_codes=decline_reasons,
        pd_12m=pd_12m,
    )
