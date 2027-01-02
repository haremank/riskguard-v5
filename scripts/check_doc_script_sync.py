#!/usr/bin/env python3
"""Zero-heavy-infra doc <-> script <-> ADR sync check for RiskGuard CI."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_PATHS = [
    "scripts/publish_audit.py",
    "scripts/check_doc_script_sync.py",
    "src/riskguard/governance/plot_reports.py",
    "src/riskguard/governance/ab_eval_m7.py",
    "src/riskguard/agents/gray_zone_loop.py",
    "docs/adr/ADR-001-no-llm-on-realtime-gateway.md",
    "docs/adr/ADR-002-cost-ratio-grid-and-delayed-labels.md",
    "docs/adr/ADR-003-sqlite-wal-lease-and-single-writer.md",
    "docs/adr/ADR-004-ui-svg-vs-echarts-and-no-dbos.md",
    "docs/adr/ADR-005-label-shift-vs-covariate-cp-and-ecoa-lda.md",
    "docs/adr/ADR-006-universal-dataset-contracts-and-domain-separation.md",
    "LICENSE",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CHANGELOG.md",
    "README.zh-CN.md",
    "docs/ARCHITECTURE.md",
    "docs/ARCHITECTURE.zh-CN.md",
    "docs/demo_report.html",
    "docs/index.html",
    "docs/explainer.spec.json",
    "docs/visual-explainer/SKILL.md",
    "scripts/build_explainer.py",
    "docs/CASE_STUDY_WHY_WE_CUT_LLMS.md",
    "docs/PORTFOLIO_EXEC_SUMMARY.md",
    "docs/ECOA_LDA_MEMO.md",
    "docs/SHOW_HN_LAUNCH_KIT.md",
    "examples/custom_model_wrap.py",
    "scripts/run_v72_real_data_benchmarks.py",
    "reports/v72_real_data_benchmarks.json",
    ".devcontainer/devcontainer.json",
    "docker-compose.demo.yml",
    "src/riskguard/demo.py",
    "src/riskguard/governance/shadow_pnl.py",
    "docs/USAGE_AND_CLI_GUIDE.md",
]

REQUIRED_REPORT_META = ("generated_at", "git_sha", "llm_mode")


def main() -> int:
    errors: list[str] = []

    for rel in REQUIRED_PATHS:
        if not (ROOT / rel).exists():
            errors.append(f"MISSING_REQUIRED: {rel}")

    for md_name in ("README.md", "README.zh-CN.md"):
        md_file = ROOT / md_name
        if md_file.exists():
            txt = md_file.read_text(encoding="utf-8")
            for m in re.finditer(r"\]\((docs/[^)#]+|scripts/[^)#]+|src/[^)#]+|examples/[^)#]+)\)", txt):
                target = m.group(1)
                if not (ROOT / target).exists():
                    errors.append(f"BROKEN_{md_name}_LINK: {target}")

    # Ensure current-state docs don't contradict v7.2 CONSERVATIVE_SAFE_MODE receipt (87.32% vs stale 89.99%)
    acp_json = ROOT / "reports" / "v23_adaptive_cp_m7.json"
    if acp_json.exists():
        acp = json.loads(acp_json.read_text(encoding="utf-8"))
        if acp.get("density_ratio_ess_audit", {}).get("fallback_mode") == "CONSERVATIVE_SAFE_MODE":
            for doc_rel in ("docs/CASE_STUDY_WHY_WE_CUT_LLMS.md", "docs/FAILURE_GALLERY.md"):
                doc_p = ROOT / doc_rel
                if doc_p.exists():
                    dtxt = doc_p.read_text(encoding="utf-8")
                    if "CONSERVATIVE_SAFE_MODE" not in dtxt or "87.32%" not in dtxt:
                        errors.append(f"STALE_ADAPTIVE_CP_DOC: {doc_rel} missing CONSERVATIVE_SAFE_MODE / 87.32%")

    ab_json = ROOT / "reports" / "v22_m7_ab_benchmark.json"
    if ab_json.exists():
        data = json.loads(ab_json.read_text(encoding="utf-8"))
        for k in REQUIRED_REPORT_META:
            if not data.get(k):
                errors.append(f"MISSING_AB_META: {k} in reports/v22_m7_ab_benchmark.json")

    if errors:
        print("DOC_SCRIPT_SYNC=FAIL")
        for e in errors:
            print(" ", e)
        return 1
    print(f"DOC_SCRIPT_SYNC=PASS checked={len(REQUIRED_PATHS)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
