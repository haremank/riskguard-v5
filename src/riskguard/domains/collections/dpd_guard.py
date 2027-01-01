"""Deterministic DPD bucketing & FDCPA / Regulation F (12 CFR 1006) outbound contact frequency guard."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DPDBucket = Literal["CURRENT", "DPD_1_30", "DPD_31_60", "DPD_61_90", "DPD_90_PLUS"]


def classify_dpd_bucket(days_past_due: int) -> DPDBucket:
    dpd = max(0, int(days_past_due))
    if dpd == 0:
        return "CURRENT"
    if dpd <= 30:
        return "DPD_1_30"
    if dpd <= 60:
        return "DPD_31_60"
    if dpd <= 90:
        return "DPD_61_90"
    return "DPD_90_PLUS"


@dataclass(frozen=True)
class ContactGuardDecision:
    allowed: bool
    reason: str
    bucket: DPDBucket


def check_fdcpa_reg_f_contact(
    *,
    days_past_due: int,
    calls_last_7_days: int,
    local_hour_24: int,
    cease_and_desist: bool,
    spoke_within_7_days: bool = False,
    bankruptcy_automatic_stay: bool = False,
    attorney_represented: bool = False,
    workplace_prohibited: bool = False,
    borrower_local_hour_24: int | None = None,
    state_call_cap_7d: int | None = None,
) -> ContactGuardDecision:
    """Enforce hard FDCPA/Reg F + statutory guardrails: stay, counsel, workplace, quiet hours, 7-in-7/state cap."""
    bucket = classify_dpd_bucket(days_past_due)
    if bankruptcy_automatic_stay:
        return ContactGuardDecision(allowed=False, reason="BANKRUPTCY_AUTO_STAY_ACTIVE", bucket=bucket)
    if attorney_represented:
        return ContactGuardDecision(allowed=False, reason="ATTORNEY_REPRESENTED_BLOCKED", bucket=bucket)
    if cease_and_desist:
        return ContactGuardDecision(allowed=False, reason="CEASE_AND_DESIST_ACTIVE", bucket=bucket)
    if workplace_prohibited:
        return ContactGuardDecision(allowed=False, reason="WORKPLACE_CONTACT_PROHIBITED", bucket=bucket)
    if not (8 <= int(local_hour_24) < 21):
        return ContactGuardDecision(allowed=False, reason="QUIET_HOURS_BLOCKED", bucket=bucket)
    if borrower_local_hour_24 is not None and not (8 <= int(borrower_local_hour_24) < 21):
        return ContactGuardDecision(allowed=False, reason="QUIET_HOURS_BORROWER_TZ_BLOCKED", bucket=bucket)
    if spoke_within_7_days:
        return ContactGuardDecision(allowed=False, reason="REG_F_CONVERSATION_7D_COOLDOWN", bucket=bucket)
    effective_cap = 7 if state_call_cap_7d is None else min(7, max(0, int(state_call_cap_7d)))
    if int(calls_last_7_days) >= effective_cap:
        reason = "STATE_CALL_CAP_EXCEEDED" if effective_cap < 7 else "REG_F_7_IN_7_CAP_EXCEEDED"
        return ContactGuardDecision(allowed=False, reason=reason, bucket=bucket)
    return ContactGuardDecision(allowed=True, reason="PERMITTED", bucket=bucket)
