"""Unified `riskguard` CLI (zero heavy deps, argparse, --json stdout & standardized exit codes).

Exit codes:
  0 = ok
  1 = runtime/unexpected error
  2 = contract/schema/audit gate failed
  3 = blind-test lock violation
  4 = offline-online parity mismatch
"""
from __future__ import annotations

import argparse
import json
import pathlib
import zipfile
from typing import Any

import polars as pl

from riskguard.config import REPO_ROOT
from riskguard.data.manifest import DatasetManifest, SchemaRegistry
from riskguard.data.splitter import split_by_manifest

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONTRACT_FAIL = 2
EXIT_BLIND_LOCKED = 3
EXIT_PARITY_MISMATCH = 4


def _emit(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for k, v in payload.items():
            print(f"{k}: {v}")


def _safe_extract_zip(zip_path: pathlib.Path, dest_dir: pathlib.Path) -> list[str]:
    """Extract ZIP entries safely preventing Zip Slip path traversal."""
    root = dest_dir.resolve()
    extracted: list[str] = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            target = (root / info.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"ZIP_SLIP_BLOCKED: {info.filename!r}")
        zf.extractall(root)
        extracted = [i.filename for i in zf.infolist()]
    return extracted


def _build_polars_overrides(manifest: DatasetManifest) -> dict[str, Any]:
    dtype_map: dict[str, Any] = {
        "Float64": pl.Float64,
        "Float32": pl.Float32,
        "Int64": pl.Int64,
        "Int32": pl.Int32,
        "Utf8": pl.Utf8,
        "String": pl.String,
        "Boolean": pl.Boolean,
    }
    out: dict[str, Any] = {}
    for col, dt_name in manifest.source.dtype_overrides.items():
        if dt_name in dtype_map:
            out[col] = dtype_map[dt_name]
    return out


def _load_manifest_frame(manifest: DatasetManifest, *, sample: int | None = None) -> tuple[pl.DataFrame, pathlib.Path]:
    rp = manifest.resolved_data_path(REPO_ROOT)
    if rp is None:
        raise FileNotFoundError(
            f"No local data file found for dataset={manifest.dataset_id!r} "
            f"(checked {manifest.source.cached_parquet} and {manifest.source.paths})"
        )
    if rp.suffix.lower() == ".parquet":
        lf = pl.scan_parquet(rp)
        df = lf.head(sample).collect() if sample is not None else lf.collect()
    elif rp.suffix.lower() == ".csv":
        df = pl.read_csv(
            rp,
            n_rows=sample,
            infer_schema_length=100000,
            schema_overrides=_build_polars_overrides(manifest) or None,
            null_values=["NA", "N/A", "null", "NULL", ""],
        )
    else:
        raise ValueError(f"UNSUPPORTED_FORMAT: {rp.suffix}")
    return df, rp


def _validate_manifest_frame(df: pl.DataFrame, manifest: DatasetManifest) -> dict[str, Any]:
    missing_cols = [c for c in manifest.roles.required_cols if c not in df.columns]
    if manifest.roles.target_col not in df.columns and manifest.roles.target_col not in missing_cols:
        missing_cols.append(manifest.roles.target_col)
    null_ratios: dict[str, float] = {}
    if df.height > 0:
        for c in manifest.roles.required_cols:
            if c in df.columns:
                n_null = int(df.select(pl.col(c).null_count()).item())
                if n_null > 0:
                    null_ratios[c] = round(n_null / df.height, 6)
    target_ok = False
    pos_rate: float | None = None
    if manifest.roles.target_col in df.columns and df.height > 0:
        uniq = sorted(set(df.select(pl.col(manifest.roles.target_col).drop_nulls().unique()).to_series().to_list()))
        target_ok = all(v in (0, 1) and not isinstance(v, str) for v in uniq)
        pos_rate = round(float(df.select(pl.col(manifest.roles.target_col).cast(pl.Float64).mean()).item() or 0.0), 6)
    # Verify custom sentinel counts
    custom_hits: dict[str, int] = {}
    for col, svals in manifest.missing_sentinels.custom_sentinels.items():
        if col in df.columns:
            custom_hits[col] = int(df.filter(pl.col(col).is_in(svals)).height)
    passed = (len(missing_cols) == 0) and target_ok
    return {
        "dataset_id": manifest.dataset_id,
        "schema_sha256": manifest.schema_sha256(),
        "n_rows": int(df.height),
        "n_cols": int(df.width),
        "missing_required_cols": missing_cols,
        "target_binary_ok": target_ok,
        "pos_rate": pos_rate,
        "null_ratios_required": null_ratios,
        "custom_sentinel_hits": custom_hits,
        "has_temporal_axis": manifest.split.has_temporal_axis,
        "oot_metrics_applicable": manifest.split.has_temporal_axis,
        "passed": passed,
    }


def _cmd_datasets(args: argparse.Namespace) -> int:
    reg = SchemaRegistry()
    rows = reg.summary()
    if args.json:
        print(json.dumps({"datasets": rows, "count": len(rows)}, ensure_ascii=False, indent=2))
    else:
        print(f"Registered datasets ({len(rows)}):")
        for r in rows:
            st = f"LOCAL ({r['local_path']})" if r["local_available"] else "MISSING"
            print(f"  - {r['dataset_id']:28s} | {r['domain']:20s} | {r['split_strategy']:26s} | {st}")
    return EXIT_OK


def _cmd_ingest(args: argparse.Namespace) -> int:
    reg = SchemaRegistry()
    m = reg.get(args.dataset)
    src = pathlib.Path(args.source).resolve()
    if not src.exists():
        _emit({"ok": False, "error": f"Source not found: {src}"}, as_json=args.json)
        return EXIT_ERROR
    out_pq = pathlib.Path(args.out).resolve() if args.out else (REPO_ROOT / (m.source.cached_parquet or f"data/{m.dataset_id}.parquet"))
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == ".zip":
        tmp_dir = out_pq.parent / f".unpack_{m.dataset_id}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        files = _safe_extract_zip(src, tmp_dir)
        csv_candidates = [tmp_dir / f for f in files if f.lower().endswith(".csv")]
        if not csv_candidates:
            _emit({"ok": False, "error": "No CSV inside ZIP"}, as_json=args.json)
            return EXIT_CONTRACT_FAIL
        df = pl.read_csv(csv_candidates[0], infer_schema_length=20000)
    elif src.suffix.lower() == ".csv":
        df = pl.read_csv(
            src,
            infer_schema_length=100000,
            schema_overrides=_build_polars_overrides(m) or None,
            null_values=["NA", "N/A", "null", "NULL", ""],
        )
    elif src.suffix.lower() == ".parquet":
        df = pl.read_parquet(src)
    else:
        _emit({"ok": False, "error": f"Unsupported source extension: {src.suffix}"}, as_json=args.json)
        return EXIT_CONTRACT_FAIL
    tmp_pq = out_pq.with_suffix(".parquet.tmp")
    df.write_parquet(tmp_pq, compression="zstd")
    tmp_pq.replace(out_pq)
    val = _validate_manifest_frame(df, m)
    _emit({"ok": val["passed"], "parquet": str(out_pq), "validation": val}, as_json=args.json)
    return EXIT_OK if val["passed"] else EXIT_CONTRACT_FAIL


def _cmd_validate(args: argparse.Namespace) -> int:
    reg = SchemaRegistry()
    m = reg.get(args.dataset)
    df, rp = _load_manifest_frame(m, sample=args.sample)
    rep = _validate_manifest_frame(df, m)
    rep["source_path"] = str(rp)
    _emit(rep, as_json=args.json)
    return EXIT_OK if rep["passed"] else EXIT_CONTRACT_FAIL


def _cmd_split(args: argparse.Namespace) -> int:
    reg = SchemaRegistry()
    m = reg.get(args.dataset)
    df, rp = _load_manifest_frame(m, sample=args.sample)
    sp = split_by_manifest(df, m, unlock_blind=False)
    out = {
        "dataset_id": m.dataset_id,
        "source_path": str(rp),
        "schema_sha256": m.schema_sha256(),
        "split_mode": sp.split_mode,
        "evaluation_validity": sp.evaluation_validity,
        "blind_split_name": sp.blind_split_name,
        "oot_metrics_applicable": sp.oot_metrics_applicable,
        "warnings": sp.warnings,
        "stats": sp.stats,
    }
    _emit(out, as_json=args.json)
    return EXIT_OK


def _cmd_train(args: argparse.Namespace) -> int:
    from riskguard.modeling.universal_pipeline import run_universal_train_eval

    reg = SchemaRegistry()
    m = reg.get(args.dataset)
    df, rp = _load_manifest_frame(m, sample=args.sample)
    val = _validate_manifest_frame(df, m)
    if not val["passed"]:
        _emit({"ok": False, "error": "CONTRACT_VALIDATION_FAILED", "validation": val}, as_json=args.json)
        return EXIT_CONTRACT_FAIL
    out_dir = pathlib.Path(args.out_dir).resolve() if args.out_dir else (REPO_ROOT / "reports" / "artifacts" / f"universal_{m.dataset_id}")
    rep = run_universal_train_eval(
        df,
        m,
        out_dir=out_dir,
        unlock_blind=bool(args.unlock_blind),
        eval_id=args.eval_id,
        ledger_path=REPO_ROOT / "reports" / "blind_access_ledger.jsonl",
        n_estimators=int(args.n_estimators),
    )
    rep["source_path"] = str(rp)
    _emit(rep, as_json=args.json)
    return EXIT_OK


def _cmd_eval_report(args: argparse.Namespace) -> int:
    reg = SchemaRegistry()
    m = reg.get(args.dataset)
    found: dict[str, Any] = {}
    for rel in m.reference_reports:
        p = REPO_ROOT / rel
        if p.exists():
            found[rel] = json.loads(p.read_text(encoding="utf-8"))
    out = {
        "dataset_id": m.dataset_id,
        "domain": m.domain,
        "evaluation_validity": "CAUSAL_TEMPORAL_OOT" if m.split.has_temporal_axis else "CROSS_SECTIONAL_IID_ONLY",
        "oot_metrics_applicable": m.split.has_temporal_axis,
        "locked_blind_report": m.split.locked_blind_report,
        "available_reports": sorted(found.keys()),
        "metrics_note": "NOT_APPLICABLE_FOR_OOT" if not m.split.has_temporal_axis else "See reference reports",
    }
    if "reports/ieee_cis_stage2_report.json" in found:
        r = found["reports/ieee_cis_stage2_report.json"]
        out["ieee_oot_m5"] = r.get("metrics_oot_m5")
        out["ieee_mondrian_cp"] = r.get("mondrian_cp_oot_m5")
    if "reports/m7_blind_test_result.json" in found:
        r = found["reports/m7_blind_test_result.json"]
        out["baf_m7_champion"] = r.get("metrics_m7", {}).get("champion_no_age")
        out["baf_m7_challenger"] = r.get("metrics_m7", {}).get("challenger_no_age")
    _emit(out, as_json=args.json)
    return EXIT_OK


def _cmd_replay(args: argparse.Namespace) -> int:
    from riskguard.gateway.api import resolve_active_rules_path
    from riskguard.gateway.replay_cli import replay_audit_db

    v2_pol = REPO_ROOT / "reports" / "frozen_policy_m6_v2.json"
    pol = pathlib.Path(args.policy) if args.policy else (v2_pol if v2_pol.exists() else REPO_ROOT / "reports" / "frozen_policy_m6.json")
    rules = pathlib.Path(args.rules) if args.rules else resolve_active_rules_path(REPO_ROOT / "configs" / "hard_rules_v1.yaml")
    res = replay_audit_db(pathlib.Path(args.db), pol, rules)
    _emit(res, as_json=args.json)
    return EXIT_OK if res["passed"] else EXIT_PARITY_MISMATCH


def _cmd_audit_export(args: argparse.Namespace) -> int:
    import importlib.util

    audit_py = REPO_ROOT / "scripts" / "publish_audit.py"
    spec = importlib.util.spec_from_file_location("publish_audit", audit_py)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    hits = mod.scan_dir(pathlib.Path(args.target).resolve())
    out = {"status": "PASS" if not hits else "FAIL", "count": len(hits), "findings": hits[:40]}
    _emit(out, as_json=args.json)
    return EXIT_OK if not hits else EXIT_CONTRACT_FAIL


def _cmd_serve(args: argparse.Namespace) -> int:
    import os

    import uvicorn

    if args.artifact_manifest:
        reg = SchemaRegistry()
        m = reg.get(args.dataset)
        from riskguard.data.adapter import sha256_file_hex, verify_artifact_manifest

        mpath = pathlib.Path(args.artifact_manifest)
        sibling_model = mpath.parent / "lgbm_booster.txt"
        sibling_state = mpath.parent / "feature_state.json"
        if not sibling_model.exists():
            raise FileNotFoundError(f"ARTIFACT_MODEL_MISSING: {sibling_model}")
        if not sibling_state.exists():
            raise FileNotFoundError(f"ARTIFACT_STATE_MISSING: {sibling_state}")
        art = verify_artifact_manifest(
            mpath,
            expected_dataset_manifest=m,
            model_file_path=sibling_model,
        )
        if sha256_file_hex(sibling_state) != art.state_sha256:
            raise ValueError(f"ARTIFACT_STATE_SHA_MISMATCH: {sibling_state}")
        os.environ["RISKGUARD_ARTIFACT_MANIFEST"] = str(mpath.resolve())
        os.environ["RISKGUARD_DATASET_ID"] = str(args.dataset)
        uvicorn.run("riskguard.gateway.api:create_manifest_app", host=args.host, port=args.port, factory=True)
        return EXIT_OK
    uvicorn.run("riskguard.gateway.api:app", host=args.host, port=args.port)
    return EXIT_OK


def _cmd_demo(args: argparse.Namespace) -> int:
    from riskguard.demo import run_demo

    rep = run_demo(out_dir=pathlib.Path(args.out_dir), n_rows=int(args.rows), seed=int(args.seed))
    _emit(rep, as_json=args.json)
    return EXIT_OK


def _cmd_shadow_pnl(args: argparse.Namespace) -> int:
    from riskguard.governance.shadow_pnl import UnitEconomics, run_shadow_pnl_from_file

    econ = UnitEconomics(
        fraud_loss_per_case=float(args.fraud_loss),
        good_ltv_per_account=float(args.good_ltv),
        manual_review_cost=float(args.review_cost),
        step_up_cost=float(args.step_up_cost),
        step_up_good_dropout=float(args.step_up_dropout),
        step_up_fraud_deterrence=float(args.step_up_deterrence),
        bureau_cost_saved_per_fast_reject=float(args.bureau_saved),
        analyst_review_catch_rate=float(args.analyst_catch_rate),
        analyst_good_release_rate=float(args.analyst_release_rate),
    )
    rep = run_shadow_pnl_from_file(
        pathlib.Path(args.data),
        label_col=args.label_col,
        action_col=args.action_col,
        baseline_action_col=args.baseline_action_col,
        amount_col=args.amount_col,
        econ=econ,
        n_boot=int(args.bootstrap_iters),
        out_dir=pathlib.Path(args.out_dir) if args.out_dir else None,
    )
    _emit(rep, as_json=args.json)
    return EXIT_OK


def _cmd_rules_replay(args: argparse.Namespace) -> int:
    import yaml

    from riskguard.gateway.decision_core import evaluate_hard_rules

    cfg = yaml.safe_load(pathlib.Path(args.rules).read_text(encoding="utf-8"))
    lf = pl.scan_parquet(args.data)
    if args.limit:
        lf = lf.head(int(args.limit))
    df = lf.collect()
    rows = df.to_dicts()
    tcol = args.target_col if args.target_col in df.columns else None
    enforced_hits = 0
    shadow_hits = 0
    tp = 0
    fp = 0
    n_pos = 0
    n_neg = 0
    for r in rows:
        all_h, _, _ = evaluate_hard_rules(r, cfg, include_shadow=True)
        enf = [h for h in all_h if str(h.get("mode") or "enforce").lower() != "shadow"]
        shd = [h for h in all_h if str(h.get("mode") or "enforce").lower() == "shadow"]
        hit_e = len(enf) > 0
        if hit_e:
            enforced_hits += 1
        if shd:
            shadow_hits += 1
        if tcol is not None:
            yv = int(r[tcol])
            if yv == 1:
                n_pos += 1
                if hit_e:
                    tp += 1
            else:
                n_neg += 1
                if hit_e:
                    fp += 1
    out: dict[str, Any] = {
        "ok": True,
        "rules": str(args.rules),
        "n_rows": len(rows),
        "enforced_hits": enforced_hits,
        "enforced_hit_rate": round(enforced_hits / max(len(rows), 1), 6),
        "shadow_hits": shadow_hits,
    }
    if tcol is not None:
        out["precision"] = round(tp / max(tp + fp, 1), 6)
        out["recall"] = round(tp / max(n_pos, 1), 6)
        out["fpr"] = round(fp / max(n_neg, 1), 6)
    _emit(out, as_json=args.json)
    return EXIT_OK


def _cmd_rules_rollback(args: argparse.Namespace) -> int:
    import os
    from datetime import UTC, datetime

    import yaml

    from riskguard.gateway.rule_guards import (
        compute_rule_version_sha,
        validate_rule_config,
    )

    target = pathlib.Path(args.target)
    if not target.exists():
        raise FileNotFoundError(f"Rules file not found: {target}")
    cfg = yaml.safe_load(target.read_text(encoding="utf-8"))
    validate_rule_config(cfg)
    pointer = pathlib.Path(args.pointer)
    pointer.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "active_rules_path": str(target),
        "rule_version": str(cfg.get("version", "unknown")),
        "rule_version_sha": compute_rule_version_sha(cfg),
        "switched_at": datetime.now(UTC).isoformat(),
    }
    tmp = pointer.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, pointer)
    _emit({"ok": True, **payload}, as_json=args.json)
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="riskguard", description="RiskGuard unified multi-dataset & governance CLI.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ds = sub.add_parser("datasets", help="Manage registered DatasetManifests.")
    ds_sub = p_ds.add_subparsers(dest="ds_cmd", required=True)
    p_ls = ds_sub.add_parser("list", help="List all registered datasets and local availability.")
    p_ls.add_argument("--json", action="store_true", default=False)

    p_ing = sub.add_parser("ingest", help="Convert CSV/ZIP/Parquet into Zstd Parquet and validate contract.")
    p_ing.add_argument("--dataset", required=True)
    p_ing.add_argument("--source", required=True)
    p_ing.add_argument("--out", default=None)
    p_ing.add_argument("--json", action="store_true", default=False)

    p_val = sub.add_parser("validate", help="Validate local dataset against DatasetManifest contract.")
    p_val.add_argument("--dataset", required=True)
    p_val.add_argument("--sample", type=int, default=None)
    p_val.add_argument("--json", action="store_true", default=False)

    p_sp = sub.add_parser("split", help="Inspect causal split, embargo, maturity censoring & blind lock.")
    p_sp.add_argument("--dataset", required=True)
    p_sp.add_argument("--sample", type=int, default=None)
    p_sp.add_argument("--json", action="store_true", default=False)

    p_tr = sub.add_parser("train", help="Run universal causal train/eval pipeline driven by DatasetManifest.")
    p_tr.add_argument("--dataset", required=True)
    p_tr.add_argument("--out-dir", default=None)
    p_tr.add_argument("--sample", type=int, default=None)
    p_tr.add_argument("--n-estimators", type=int, default=300)
    p_tr.add_argument("--unlock-blind", action="store_true", default=False)
    p_tr.add_argument("--eval-id", default=None)
    p_tr.add_argument("--json", action="store_true", default=False)

    p_er = sub.add_parser("eval-report", help="Summarize locked/available evaluation reports for a dataset.")
    p_er.add_argument("--dataset", required=True)
    p_er.add_argument("--json", action="store_true", default=False)

    p_rp = sub.add_parser("replay", help="Replay SQLite decisions deterministically using shared PolicyBundle.")
    p_rp.add_argument("--db", required=True)
    p_rp.add_argument("--policy", default=None)
    p_rp.add_argument("--rules", default=None)
    p_rp.add_argument("--json", action="store_true", default=False)

    p_ae = sub.add_parser("audit-export", help="Run publish_audit secret/PII gate before external export.")
    p_ae.add_argument("--target", default=".")
    p_ae.add_argument("--json", action="store_true", default=False)

    p_sv = sub.add_parser("serve", help="Start FastAPI decision gateway (with optional manifest fail-closed check).")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8000)
    p_sv.add_argument("--dataset", default="baf")
    p_sv.add_argument("--artifact-manifest", default=None)
    p_sv.add_argument("--json", action="store_true", default=False)

    p_ru = sub.add_parser("rules", help="Rule replay sandbox & atomic pointer rollback.")
    ru_sub = p_ru.add_subparsers(dest="ru_cmd", required=True)
    p_rr = ru_sub.add_parser("replay", help="Replay YAML rule pack over parquet data.")
    p_rr.add_argument("--rules", required=True)
    p_rr.add_argument("--data", required=True)
    p_rr.add_argument("--target-col", default="fraud_bool")
    p_rr.add_argument("--limit", type=int, default=None)
    p_rr.add_argument("--json", action="store_true", default=False)
    p_rb = ru_sub.add_parser("rollback", help="Atomically switch active rules pointer.")
    p_rb.add_argument("--target", required=True)
    p_rb.add_argument("--pointer", default="configs/rules_active.json")
    p_rb.add_argument("--json", action="store_true", default=False)

    p_dm = sub.add_parser("demo", help="Zero-data 60s synthetic end-to-end governance demo.")
    p_dm.add_argument("--out-dir", default="demo_out")
    p_dm.add_argument("--rows", type=int, default=3600)
    p_dm.add_argument("--seed", type=int, default=42)
    p_dm.add_argument("--json", action="store_true", default=False)

    p_pnl = sub.add_parser("shadow-pnl", help="CRO-ready Shadow P&L financial replay over scored CSV/Parquet.")
    p_pnl.add_argument("--data", required=True)
    p_pnl.add_argument("--label-col", default="fraud_bool")
    p_pnl.add_argument("--action-col", default="action")
    p_pnl.add_argument("--baseline-action-col", default=None)
    p_pnl.add_argument("--amount-col", default=None)
    p_pnl.add_argument("--fraud-loss", type=float, default=1200.0)
    p_pnl.add_argument("--good-ltv", type=float, default=180.0)
    p_pnl.add_argument("--review-cost", type=float, default=8.5)
    p_pnl.add_argument("--step-up-cost", type=float, default=1.2)
    p_pnl.add_argument("--step-up-dropout", type=float, default=0.08)
    p_pnl.add_argument("--step-up-deterrence", type=float, default=0.35)
    p_pnl.add_argument("--bureau-saved", type=float, default=2.5)
    p_pnl.add_argument("--analyst-catch-rate", type=float, default=0.85)
    p_pnl.add_argument("--analyst-release-rate", type=float, default=0.94)
    p_pnl.add_argument("--bootstrap-iters", type=int, default=500)
    p_pnl.add_argument("--out-dir", default=None)
    p_pnl.add_argument("--json", action="store_true", default=False)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.cmd == "datasets" and args.ds_cmd == "list":
            return _cmd_datasets(args)
        if args.cmd == "ingest":
            return _cmd_ingest(args)
        if args.cmd == "validate":
            return _cmd_validate(args)
        if args.cmd == "split":
            return _cmd_split(args)
        if args.cmd == "train":
            return _cmd_train(args)
        if args.cmd == "eval-report":
            return _cmd_eval_report(args)
        if args.cmd == "replay":
            return _cmd_replay(args)
        if args.cmd == "audit-export":
            return _cmd_audit_export(args)
        if args.cmd == "serve":
            return _cmd_serve(args)
        if args.cmd == "rules" and args.ru_cmd == "replay":
            return _cmd_rules_replay(args)
        if args.cmd == "rules" and args.ru_cmd == "rollback":
            return _cmd_rules_rollback(args)
        if args.cmd == "demo":
            return _cmd_demo(args)
        if args.cmd == "shadow-pnl":
            return _cmd_shadow_pnl(args)
        return EXIT_ERROR
    except Exception as exc:  # noqa: BLE001 - top-level CLI boundary emits structured JSON errors
        _emit({"ok": False, "error_type": type(exc).__name__, "error": str(exc)}, as_json=bool(getattr(args, "json", False)))
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
