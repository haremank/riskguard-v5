"""Jurisdiction-aware Adverse Action notice builder (ECOA §1002.9 <=4 reasons, FCRA §615, EU CCD2 Art. 18(8))."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Jurisdiction = Literal["US", "US-CO", "EU"]

# Safe consumer-facing mappings (NEVER expose raw protected attributes or anti-fraud proxy feature names).
REASON_CODE_CONSUMER_TEXT: dict[str, str] = {
    "HIGH_DELINQUENCY_RISK": "Serious delinquency or elevated credit default risk indicators on credit profile",
    "DTI_EXCEEDS_POLICY_LIMIT": "Debt-to-income ratio exceeds maximum underwriting guideline",
    "INSUFFICIENT_INCOME_CAPACITY": "Verified income capacity is insufficient for the requested credit amount",
    "THIN_CREDIT_FILE": "Length of established credit history is too short",
    "RECENT_INQUIRIES_HIGH": "Too many recent credit inquiries",
    "FRAUD_RISK_HIGH": "Unable to complete identity and application verification",
    "KNOCKOUT_AGE_MIN": "Application does not meet minimum statutory eligibility requirements",
    "KNOCKOUT_GEO": "Product is not currently offered in the applicant's jurisdiction",
    "CONSENT_REQUIRED": "Consumer authorization for credit inquiry was not completed",
    "INVALID_NUMERIC_INPUT": "Application data could not be verified automatically",
}

BLOCKED_CONSUMER_KEYS: frozenset[str] = frozenset({
    "customer_age", "age", "date_of_birth_distinct_emails_4w", "code_gender", "race", "religion",
})


@dataclass(frozen=True)
class AdverseActionNotice:
    jurisdiction: Jurisdiction
    action_taken: str
    principal_reasons: list[dict[str, str]]
    human_review_requestable: bool
    notice_deadline_days: int
    fcra_bureau_disclosure_required: bool
    admt_disclosure_required: bool


def build_adverse_action_notice(
    *,
    jurisdiction: Jurisdiction,
    action_taken: str,
    internal_codes: list[str],
    bureau_used: bool,
) -> AdverseActionNotice:
    """Build compliant consumer adverse action notice capped at 4 specific principal reasons (Reg B 9(b)(2))."""
    reasons: list[dict[str, str]] = []
    for code in internal_codes:
        if code.lower() in BLOCKED_CONSUMER_KEYS:
            continue
        text = REASON_CODE_CONSUMER_TEXT.get(code)
        if text is None:
            # Never silently drop valid non-protected adverse action codes to empty principal_reasons!
            text = "Application did not meet current underwriting policy criteria"
        if all(r["code"] != code for r in reasons):
            reasons.append({"code": code, "statement": text})
        if len(reasons) >= 4:
            break

    # EU CCD2 Art. 18(8) (effective Nov 20, 2026) & GDPR Art. 22(3) mandate human intervention right.
    human_review_ok = True if jurisdiction in ("EU", "US-CO") else (action_taken != "approve")
    deadline = 30
    return AdverseActionNotice(
        jurisdiction=jurisdiction,
        action_taken=action_taken,
        principal_reasons=reasons,
        human_review_requestable=human_review_ok,
        notice_deadline_days=deadline,
        fcra_bureau_disclosure_required=bool(bureau_used and jurisdiction in ("US", "US-CO")),
        admt_disclosure_required=(jurisdiction in ("US-CO", "EU")),
    )
