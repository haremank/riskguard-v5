"""Security, anti-fabrication & regression tests for scripts/build_explainer.py and scripts/publish_audit.py."""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import build_explainer as be
import publish_audit as pa


def _minimal_spec(ref_file: str = "r.json", ref_path: str = "val", tone: str = "ok") -> dict:
    return {
        "brand": "Test",
        "version": "v1",
        "title": "Test {{ref:m}}",
        "hero": {"headline": "H {{ref:m}}", "subtitle": "S", "links": []},
        "refs": {
            "m": {"file": ref_file, "json_path": ref_path, "fmt": "usd2"},
            "lo": {"file": ref_file, "json_path": "lo"},
            "hi": {"file": ref_file, "json_path": "hi"},
            "sens": {"file": ref_file, "json_path": "sens"},
        },
        "before_after": {"before": {"title": "B", "body": "b"}, "after": {"title": "A", "body": "a"}},
        "kpis": [
            {
                "id": "k1", "label": "K1", "value_ref": "m", "tone": tone,
                "badge": "b", "plain_desc": "d", "ci_low_ref": "lo", "ci_high_ref": "hi",
            }
        ],
        "architecture": {
            "layers": [{"plain_title": "L1", "plain_desc": "d", "metric": "{{ref:m}}"}],
            "trace_notes": {"all": "a", "good": "g", "gray": "y"},
            "hot_boundary": "0-LLM",
        },
        "evidence_panels": {
            "text_ablation": {"title": "T", "subtitle": "S", "max_val": 1.0, "bars": [], "receipt_refs": ["m"]},
            "heatmap": {"title": "H", "subtitle": "S", "cells_ref": "sens"},
        },
        "failure_cards": [],
        "boundaries": [],
    }


def _sens_9() -> list[dict]:
    out = []
    for d in (0.08, 0.15, 0.25):
        for dt in (0.0, 0.2, 0.35):
            out.append({
                "step_up_good_dropout": d,
                "step_up_fraud_deterrence": dt,
                "net_savings_vs_approve_all": -4206.5 if (d == 0.25 and dt == 0.0) else 1000.0,
                "incremental_vs_incumbent": 2000.0,
                "inc_ci95_low": 500.0,
                "inc_ci95_high": 3500.0,
            })
    return out


def test_real_riskguard_explainer_builds_zero_js_strict_csp() -> None:
    spec = json.loads((ROOT / "docs" / "explainer.spec.json").read_text(encoding="utf-8"))
    doc, summary = be.build_html(spec, ROOT)
    assert summary["ok"] is True
    assert summary["inline_scripts"] == 0
    assert "<script" not in doc.lower()
    assert "innerHTML" not in doc
    assert "script-src" not in doc or "script-src 'none'" in doc or "default-src 'none'" in doc
    assert "-$4,206" in doc
    assert "$-" not in doc
    assert "SKIPPED_LOCAL_ENDPOINT_OFFLINE" in doc
    assert "CONSERVATIVE_SAFE_MODE" in doc


def test_path_traversal_and_non_json_blocked(tmp_path: pathlib.Path) -> None:
    (tmp_path / "r.json").write_text(json.dumps({"val": 1, "lo": 0.1, "hi": 2.0, "sens": _sens_9()}), encoding="utf-8")
    with pytest.raises(be.ExplainerError, match="PATH_TRAVERSAL_BLOCKED"):
        be.build_html(_minimal_spec(ref_file="../../.env"), tmp_path)
    (tmp_path / "secret.txt").write_text("nope", encoding="utf-8")
    with pytest.raises(be.ExplainerError, match="NON_JSON_SOURCE_BLOCKED"):
        be.build_html(_minimal_spec(ref_file="secret.txt"), tmp_path)


def test_missing_key_nan_xss_and_ci_cross_zero_gates(tmp_path: pathlib.Path) -> None:
    # Missing JSON key fails closed
    (tmp_path / "r.json").write_text(json.dumps({"val": 10, "lo": 1, "hi": 2, "sens": _sens_9()}), encoding="utf-8")
    with pytest.raises(be.ExplainerError, match="MISSING_JSON_KEY"):
        be.build_html(_minimal_spec(ref_path="no_such_key"), tmp_path)

    # NaN in JSON fails closed
    (tmp_path / "r.json").write_text('{"val": NaN, "lo": 1, "hi": 2, "sens": []}', encoding="utf-8")
    with pytest.raises(be.ExplainerError, match="NON_FINITE_JSON_CONSTANT"):
        be.build_html(_minimal_spec(), tmp_path)

    # CI crossing zero with tone='ok' fails honesty gate
    (tmp_path / "r.json").write_text(json.dumps({"val": 10, "lo": -5, "hi": 20, "sens": _sens_9()}), encoding="utf-8")
    with pytest.raises(be.ExplainerError, match="HONESTY_VIOLATION"):
        be.build_html(_minimal_spec(tone="ok"), tmp_path)

    # XSS string is escaped inertly
    payload = '</script><img src=x onerror="alert(1)">'
    (tmp_path / "r.json").write_text(json.dumps({"val": payload, "lo": 1, "hi": 2, "sens": _sens_9()}), encoding="utf-8")
    doc, _ = be.build_html(_minimal_spec(tone="neutral"), tmp_path)
    assert "<img src=x" not in doc
    assert "&lt;/script&gt;&lt;img" in doc


def test_publish_audit_catches_unix_paths_and_generic_drive(tmp_path: pathlib.Path) -> None:
    unix_leak = "/" + "home" + "/" + "alice" + "/secret"
    win_leak = "D:" + "\\" + "work" + "\\" + "proj"
    uri_leak = "file:" + "///" + "home" + "/bob/a.txt"
    sample = tmp_path / "leak.md"
    sample.write_text(f"bad {unix_leak} and {win_leak} and {uri_leak}", encoding="utf-8")
    hits = pa.scan_dir(tmp_path, allow_self=False)
    labels = {h.split()[0] for h in hits}
    assert "local_unix_path" in labels
    assert "local_win_path" in labels
    assert "file_uri" in labels
