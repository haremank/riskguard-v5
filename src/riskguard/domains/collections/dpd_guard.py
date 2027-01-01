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
) -> ContactGuardDecision:
    """Enforce hard FDCPA/Reg F guardrails: 7-in-7 call cap, 8am-9pm quiet hours, cease & desist."""
    bucket = classify_dpd_bucket(days_past_due)
    if cease_and_desist:
        return ContactGuardDecision(allowed=False, reason="CEASE_AND_DESIST_ACTIVE", bucket=bucket)
    if not (8 <= int(local_hour_24) < 21):
        return ContactGuardDecision(allowed=False, reason="QUIET_HOURS_BLOCKED", bucket=bucket)
    if spoke_within_7_days:
        return ContactGuardDecision(allowed=False, reason="REG_F_CONVERSATION_7D_COOLDOWN", bucket=bucket)
    if int(calls_last_7_days) >= 7:
        return ContactGuardDecision(allowed=False, reason="REG_F_7_IN_7_CAP_EXCEEDED", bucket=bucket)
    return ContactGuardDecision(allowed=True, reason="PERMITTED", bucket=bucket)
