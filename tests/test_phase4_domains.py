"""Phase 4 modular monolith domain tests: Origination, Collections, Content Safety & import boundaries."""
from __future__ import annotations

import ast
import pathlib

import polars as pl

from riskguard.config import REPO_ROOT
from riskguard.data.manifest import SchemaRegistry
from riskguard.domains.collections.dpd_guard import (
    check_fdcpa_reg_f_contact,
    classify_dpd_bucket,
)
from riskguard.domains.content_safety.prefilter import (
    normalize_ugc_text,
    run_sync_prefilter,
)
from riskguard.domains.content_safety.schemas import (
    PolicyHit,
    aggregate_tiered_enforcement,
    build_dsa_statement_of_reasons,
)
from riskguard.domains.origination.adverse_action import build_adverse_action_notice
from riskguard.domains.origination.waterfall import (
    OriginationRequest,
    run_origination_waterfall,
)
from riskguard.modeling.universal_pipeline import run_universal_train_eval


class _SpyBureau:
    def __init__(self, pd_soft: float = 0.05, pd_hard: float = 0.06) -> None:
        self.soft_calls = 0
        self.hard_calls = 0
        self.pd_soft = pd_soft
        self.pd_hard = pd_hard

    def soft_pull(self, applicant_token: str) -> dict[str, float]:
        self.soft_calls += 1
        return {"pd_12m": self.pd_soft}

    def hard_pull(self, applicant_token: str, *, consent_granted: bool) -> dict[str, float]:
        assert consent_granted is True
        self.hard_calls += 1
        return {"pd_12m": self.pd_hard}


class _FakeHMA:
    def match_media_hash(self, media_sha256: str) -> str | None:
        return "CSAM_DEMO_BANK" if media_sha256.startswith("dead") else None


def test_domain_packages_have_zero_reverse_imports_into_gateway() -> None:
    dom_dir = REPO_ROOT / "src" / "riskguard" / "domains"
    for py_file in dom_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("riskguard.gateway"), f"{py_file} imports {node.module}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("riskguard.gateway"), f"{py_file} imports {alias.name}"


def test_origination_waterfall_bureau_gating_and_counteroffer() -> None:
    # Knockout terminates with 0 bureau pulls
    b1 = _SpyBureau()
    d_ko = run_origination_waterfall(
        OriginationRequest(applicant_token="t1", requested_limit=5000, monthly_income=5000, existing_monthly_debt=500, knockout_reasons=("KNOCKOUT_GEO",)),
        b1,
    )
    assert d_ko.action == "decline" and b1.soft_calls == 0 and b1.hard_calls == 0

    # Fraud fast-reject terminates with 0 bureau pulls
    b2 = _SpyBureau()
    d_fr = run_origination_waterfall(
        OriginationRequest(applicant_token="t2", requested_limit=5000, monthly_income=5000, existing_monthly_debt=500, fraud_score=0.40),
        b2,
    )
    assert d_fr.stage_terminated == "S2_FRAUD_FAST_REJECT" and b2.soft_calls == 0 and b2.hard_calls == 0

    # High requested limit triggers DTI counteroffer instead of naive 50% haircut
    b3 = _SpyBureau(pd_soft=0.04, pd_hard=0.05)
    d_co = run_origination_waterfall(
        OriginationRequest(applicant_token="t3", requested_limit=50000, monthly_income=4000, existing_monthly_debt=1000, hard_pull_consent=True),
        b3,
    )
    assert d_co.action == "counteroffer" and d_co.counteroffer_limit is not None and d_co.counteroffer_limit < 50000
    assert b3.soft_calls == 1 and b3.hard_calls == 1

    # Adverse action notice obeys ECOA <=4, blocks raw protected attributes & mandates EU CCD2 human review
    notice = build_adverse_action_notice(
        jurisdiction="EU",
        action_taken="decline",
        internal_codes=["customer_age", "DTI_EXCEEDS_POLICY_LIMIT", "HIGH_DELINQUENCY_RISK", "THIN_CREDIT_FILE", "RECENT_INQUIRIES_HIGH", "FRAUD_RISK_HIGH"],
        bureau_used=True,
    )
    assert len(notice.principal_reasons) == 4
    assert all(r["code"] != "customer_age" for r in notice.principal_reasons)
    assert notice.human_review_requestable is True and notice.admt_disclosure_required is True


def test_collections_fdcpa_reg_f_guardrails() -> None:
    assert classify_dpd_bucket(0) == "CURRENT"
    assert classify_dpd_bucket(15) == "DPD_1_30"
    assert classify_dpd_bucket(45) == "DPD_31_60"
    assert classify_dpd_bucket(75) == "DPD_61_90"
    assert classify_dpd_bucket(120) == "DPD_90_PLUS"

    assert check_fdcpa_reg_f_contact(days_past_due=20, calls_last_7_days=1, local_hour_24=14, cease_and_desist=True).reason == "CEASE_AND_DESIST_ACTIVE"
    assert check_fdcpa_reg_f_contact(days_past_due=20, calls_last_7_days=1, local_hour_24=22, cease_and_desist=False).reason == "QUIET_HOURS_BLOCKED"
    assert check_fdcpa_reg_f_contact(days_past_due=20, calls_last_7_days=7, local_hour_24=14, cease_and_desist=False).reason == "REG_F_7_IN_7_CAP_EXCEEDED"
    assert check_fdcpa_reg_f_contact(days_past_due=20, calls_last_7_days=2, local_hour_24=14, cease_and_desist=False, spoke_within_7_days=True).reason == "REG_F_CONVERSATION_7D_COOLDOWN"
    assert check_fdcpa_reg_f_contact(days_past_due=20, calls_last_7_days=2, local_hour_24=14, cease_and_desist=False).allowed is True


def test_content_safety_hma_prefilter_cross_modal_and_dsa_sor() -> None:
    # HMA critical match short-circuits and NEVER sends media to external VLM
    v_hma = run_sync_prefilter(item_id="i1", text="hello world", media_sha256="deadbeef1234", hash_matcher=_FakeHMA())
    assert v_hma.max_severity == "critical"
    assert v_hma.final_actions == ["takedown"]
    assert v_hma.send_to_external_vlm is False

    # Confusable Cyrillic + zero-width bypass caught after NFKC normalization
    obfuscated = "ver\u200bify yоur sеed phrаse now"
    assert "verify your seed phrase" in normalize_ugc_text(obfuscated)
    v_txt = run_sync_prefilter(item_id="i2", text=obfuscated)
    assert "takedown" in v_txt.final_actions

    # Cross-modal max-severity override (benign text + severe image)
    v_cm = aggregate_tiered_enforcement(
        "i3",
        [
            PolicyHit(policy_id="TEXT_OK", modality="text", severity="none", recommended_action="pass", confidence=0.99),
            PolicyHit(policy_id="IMG_SCAM_QR", modality="image", severity="high", recommended_action="takedown", dsa_category="SCAM_QR", confidence=0.92),
        ],
    )
    assert v_cm.final_actions[0] == "takedown" and v_cm.route_to_human_appeal_queue is True
    sor = build_dsa_statement_of_reasons(verdict=v_cm, automated_detection=True, automated_decision=True)
    assert sor["schema"] == "eu-dsa-sor/1.0" and "SCAM_QR" in sor["categories"]  # type: ignore[operator]


def test_universal_pipeline_honest_cross_sectional_downgrade(tmp_path: pathlib.Path) -> None:
    reg = SchemaRegistry()
    gmsc = reg.get("gmsc")
    n = 600
    synth = pl.DataFrame({
        "SeriousDlqin2yrs": [1 if i % 6 == 0 else 0 for i in range(n)],
        "RevolvingUtilizationOfUnsecuredLines": [0.9 if i % 6 == 0 else 0.1 for i in range(n)],
        "age": [35 + (i % 30) for i in range(n)],
        "DebtRatio": [0.8 if i % 6 == 0 else 0.2 for i in range(n)],
    })
    rep = run_universal_train_eval(synth, gmsc, out_dir=tmp_path / "gmsc_art", n_estimators=30)
    assert rep["evaluation_validity"] == "CROSS_SECTIONAL_IID_ONLY"
    assert rep["oot_metrics_applicable"] is False
    assert rep["gini_stability"] == "NOT_APPLICABLE_NO_TEMPORAL_AXIS"
    assert "age" in rep["protected_attrs_excluded"]
    assert (tmp_path / "gmsc_art" / "artifact_manifest.json").exists()
