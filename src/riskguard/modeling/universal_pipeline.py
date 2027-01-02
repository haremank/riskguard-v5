"""Universal manifest-driven causal train & eval pipeline (zero dataset hardcoding).

Works across:
- Feedzai BAF (explicit_period)
- IEEE-CIS (event_time_with_embargo)
- ULB Credit Card Fraud (event_time_with_embargo, 0.172% fraud)
- Give Me Some Credit (cross_sectional_iid_only — honestly disables OOT & Gini Stability!)
- Home Credit / custom tabular manifests
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
from datetime import UTC, datetime
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from riskguard.data.adapter import ArtifactManifest, sha256_file_hex
from riskguard.data.blind_lock import BlindLockGuard
from riskguard.data.manifest import DatasetManifest
from riskguard.data.splitter import split_by_manifest
from riskguard.modeling.mondrian_cp import (
    evaluate_conformal_coverage,
    fit_mondrian_quantiles,
    mondrian_predict_sets_batch,
)
from riskguard.modeling.stability_metrics import compute_gini_stability
from riskguard.modeling.train_stage1 import compute_ece


def _fit_temp_platt(z_val: np.ndarray, y_val: np.ndarray) -> tuple[float, float]:
    """Scale-safe 2-param Platt calibration on raw logits (prevents slope collapse on extreme imbalance)."""
    z = np.asarray(z_val, dtype=np.float64)
    med = float(np.median(z))
    iqr = float(np.percentile(z, 75) - np.percentile(z, 25))
    scale = max(iqr, float(np.std(z)), 1e-3)
    zs = (z - med) / scale
    lr = LogisticRegression(C=10.0, solver="lbfgs", max_iter=1000)
    lr.fit(zs.reshape(-1, 1), y_val)
    a_s = float(lr.coef_[0][0])
    b_s = float(lr.intercept_[0])
    return a_s / scale, b_s - a_s * med / scale


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _binary_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    if np.unique(y).size < 2:
        return {"roc_auc": 0.0, "pr_auc": 0.0, "ks": 0.0, "recall_at_1pct_fpr": 0.0, "recall_at_5pct_fpr": 0.0, "ece_15bin": 0.0}
    fpr, tpr, _ = roc_curve(y, p)
    ks = float(np.max(np.abs(tpr - fpr)))
    rec_1 = float(np.max(tpr[fpr <= 0.01])) if np.any(fpr <= 0.01) else 0.0
    rec_5 = float(np.max(tpr[fpr <= 0.05])) if np.any(fpr <= 0.05) else 0.0
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 6),
        "pr_auc": round(float(average_precision_score(y, p)), 6),
        "ks": round(ks, 6),
        "recall_at_1pct_fpr": round(rec_1, 6),
        "recall_at_5pct_fpr": round(rec_5, 6),
        "ece_15bin": round(compute_ece(y, p), 6),
    }


def _select_feature_cols(df: pl.DataFrame, manifest: DatasetManifest) -> list[str]:
    r = manifest.roles
    excluded = set(r.protected_attrs) | set(r.constant_drop_cols) | set(r.text_cols) | set(r.media_uri_cols)
    for role_col in (
        r.target_col,
        r.entity_id_col,
        r.event_time_col,
        r.label_available_time_col,
        r.period_col,
        "TransactionID",
        "uid",
        "dt_month",
        "__index_level_0__",
        "",
    ):
        if role_col is not None:
            excluded.add(role_col)
    return [c for c in df.columns if c not in excluded and not c.startswith("Unnamed:")]


def _fit_cat_vocab(pdf: pd.DataFrame, cat_cols: list[str]) -> dict[str, list[str]]:
    vocab: dict[str, list[str]] = {}
    for c in cat_cols:
        if c in pdf.columns:
            vals = pdf[c].astype(object).where(pdf[c].notna(), "__MISSING__").astype(str)
            vocab[c] = sorted(set(vals.tolist()))
    return vocab


def _encode_features(
    df: pl.DataFrame,
    manifest: DatasetManifest,
    feature_cols: list[str],
    cat_vocab: dict[str, list[str]],
) -> pd.DataFrame:
    pdf = df.select([c for c in feature_cols if c in df.columns]).to_pandas()
    ms = manifest.missing_sentinels
    neg1 = set(ms.neg_one_cols)
    neg_miss = set(ms.neg_as_missing_cols)
    dp_clamp = set(ms.dp_clamp_zero_cols)
    custom = ms.custom_sentinels
    out: dict[str, np.ndarray] = {}
    for c in feature_cols:
        if c not in pdf.columns:
            out[c] = np.full(len(df), np.nan, dtype=np.float64)
            continue
        if c in cat_vocab:
            cmap = {v: float(i) for i, v in enumerate(cat_vocab[c])}
            vals = pdf[c].astype(object).where(pdf[c].notna(), "__MISSING__").astype(str).to_numpy()
            out[c] = np.array([cmap.get(v, -1.0) for v in vals], dtype=np.float64)
            continue
        arr = pd.to_numeric(pdf[c], errors="coerce").to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        if c in neg1:
            arr[arr == -1.0] = np.nan
        if c in neg_miss:
            arr[arr < 0.0] = np.nan
        if c in dp_clamp:
            arr = np.where(np.isnan(arr), np.nan, np.maximum(arr, 0.0))
        if c in custom:
            for sv in custom[c]:
                if isinstance(sv, (int, float)):
                    arr[arr == float(sv)] = np.nan
        out[c] = arr
    return pd.DataFrame(out, index=pdf.index)


def _cost_grid_metrics(y: np.ndarray, p: np.ndarray, ratios: tuple[float, ...] = (10.0, 20.0, 50.0)) -> dict[str, Any]:
    out: dict[str, Any] = {}
    pos_n = max(int((y == 1).sum()), 1)
    neg_n = max(int((y == 0).sum()), 1)
    for r in ratios:
        tau = 1.0 / (1.0 + r)
        pred = p >= tau
        rec = float(np.sum(pred & (y == 1)) / pos_n)
        fpr = float(np.sum(pred & (y == 0)) / neg_n)
        fn = float(np.sum(~pred & (y == 1)))
        fp = float(np.sum(pred & (y == 0)))
        norm_cost = (r * fn + fp) / max(len(y), 1)
        out[f"r_{int(r)}"] = {
            "tau": round(tau, 6),
            "recall": round(rec, 6),
            "fpr": round(fpr, 6),
            "norm_cost_per_row": round(norm_cost, 6),
        }
    return out


def run_universal_train_eval(
    df: pl.DataFrame,
    manifest: DatasetManifest,
    *,
    out_dir: pathlib.Path,
    unlock_blind: bool = False,
    eval_id: str | None = None,
    ledger_path: pathlib.Path | None = None,
    n_estimators: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Train & evaluate a manifest-driven LightGBM+Platt+MondrianCP pipeline with provenance."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = split_by_manifest(df, manifest, unlock_blind=unlock_blind, seed=seed)

    target_col = manifest.roles.target_col
    feature_cols = _select_feature_cols(splits.train, manifest)
    cat_cols = [c for c in manifest.roles.categorical_cols if c in feature_cols]
    # Also auto-detect string/categorical Polars columns not listed explicitly.
    for c in feature_cols:
        if c not in cat_cols and splits.train.schema[c] in (pl.Utf8, pl.String, pl.Categorical):
            cat_cols.append(c)

    train_pdf_cat = splits.train.select(cat_cols).to_pandas() if cat_cols else pd.DataFrame()
    cat_vocab = _fit_cat_vocab(train_pdf_cat, cat_cols)

    X_tr = _encode_features(splits.train, manifest, feature_cols, cat_vocab)
    X_va = _encode_features(splits.val, manifest, feature_cols, cat_vocab)
    X_ca = _encode_features(splits.cal, manifest, feature_cols, cat_vocab)
    X_sb = _encode_features(splits.sandbox, manifest, feature_cols, cat_vocab)

    y_tr = splits.train.select(pl.col(target_col).cast(pl.Int64)).to_numpy().ravel()
    y_va = splits.val.select(pl.col(target_col).cast(pl.Int64)).to_numpy().ravel()
    y_ca = splits.cal.select(pl.col(target_col).cast(pl.Int64)).to_numpy().ravel()
    y_sb = splits.sandbox.select(pl.col(target_col).cast(pl.Int64)).to_numpy().ravel()

    # v6.3 backport from v6.2 competition_upgrades: unweighted binary_logloss prevents extreme-spw calibration collapse.
    dtr = lgb.Dataset(X_tr.to_numpy(dtype=np.float64), label=y_tr, feature_name=feature_cols)
    dva = lgb.Dataset(X_va.to_numpy(dtype=np.float64), label=y_va, reference=dtr)

    booster = lgb.train(
        {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": max(20, min(100, len(y_tr) // 200)),
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "seed": seed,
            "deterministic": True,
            "force_row_wise": True,
            "verbose": -1,
            "n_jobs": 4,
        },
        dtr,
        num_boost_round=n_estimators,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    best_it = int(booster.best_iteration or n_estimators)

    z_va = booster.predict(X_va.to_numpy(dtype=np.float64), raw_score=True, num_iteration=best_it)
    z_ca = booster.predict(X_ca.to_numpy(dtype=np.float64), raw_score=True, num_iteration=best_it)
    z_sb = booster.predict(X_sb.to_numpy(dtype=np.float64), raw_score=True, num_iteration=best_it)

    pa, pb = _fit_temp_platt(z_va, y_va)
    p_va = _sigmoid(pa * z_va + pb)
    p_ca = _sigmoid(pa * z_ca + pb)
    p_sb = _sigmoid(pa * z_sb + pb)

    # Mondrian CP calibrated strictly on cal split — report honestly when underpowered!
    cal_pos = int((y_ca == 1).sum())
    cal_underpowered = cal_pos < manifest.split.min_positives_cal
    if cal_underpowered:
        splits.warnings.append(
            f"CAL_UNDERPOWERED_MONDRIAN_CP: cal_pos={cal_pos} < min_positives_cal={manifest.split.min_positives_cal}"
        )
    min_pos_eff = min(manifest.split.min_positives_cal, max(1, cal_pos))
    mq = fit_mondrian_quantiles(y_ca, p_ca, alpha_0=0.05, alpha_1=0.10, min_positives=min_pos_eff)
    cp_sb = evaluate_conformal_coverage(y_sb, mondrian_predict_sets_batch(p_sb, mq.q0, mq.q1))

    # Persist booster via Python UTF-8 I/O (avoids LightGBM C++ fopen failures on Windows non-ASCII paths).
    booster_path = out_dir / "lgbm_booster.txt"
    booster_path.write_text(booster.model_to_string(), encoding="utf-8")
    model_sha = sha256_file_hex(booster_path)

    state_payload = {
        "dataset_id": manifest.dataset_id,
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "cat_vocab": cat_vocab,
        "platt_a": round(pa, 8),
        "platt_b": round(pb, 8),
        "q0": round(mq.q0, 8),
        "q1": round(mq.q1, 8),
    }
    state_json = json.dumps(state_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    state_path = out_dir / "feature_state.json"
    state_path.write_bytes((state_json + "\n").encode("utf-8"))
    state_sha = hashlib.sha256(state_path.read_bytes()).hexdigest()

    schema_sha = manifest.schema_sha256()
    art = ArtifactManifest(
        dataset_id=manifest.dataset_id,
        schema_sha256=schema_sha,
        state_sha256=state_sha,
        feature_names=feature_cols,
        model_version=f"{manifest.dataset_id}-lgbm-platt-v1",
        model_sha256=model_sha,
        policy_version=f"{manifest.dataset_id}-universal-v1",
        created_at=datetime.now(UTC).isoformat(),
    )
    (out_dir / "artifact_manifest.json").write_text(art.model_dump_json(indent=2) + "\n", encoding="utf-8")

    # Optional Gini stability ONLY when temporal axis exists!
    gini_stability: dict[str, Any] | str = "NOT_APPLICABLE_NO_TEMPORAL_AXIS"
    if splits.oot_metrics_applicable:
        if manifest.roles.period_col and manifest.roles.period_col in splits.sandbox.columns:
            pv = np.concatenate([
                splits.val.select(manifest.roles.period_col).to_numpy().ravel(),
                splits.cal.select(manifest.roles.period_col).to_numpy().ravel(),
                splits.sandbox.select(manifest.roles.period_col).to_numpy().ravel(),
            ])
            yv = np.concatenate([y_va, y_ca, y_sb])
            sv = np.concatenate([p_va, p_ca, p_sb])
            gini_stability = compute_gini_stability(pv, yv, sv)
        elif manifest.roles.event_time_col and manifest.roles.event_time_col in splits.sandbox.columns:
            tv = np.concatenate([
                splits.val.select(pl.col(manifest.roles.event_time_col).cast(pl.Float64)).to_numpy().ravel(),
                splits.cal.select(pl.col(manifest.roles.event_time_col).cast(pl.Float64)).to_numpy().ravel(),
                splits.sandbox.select(pl.col(manifest.roles.event_time_col).cast(pl.Float64)).to_numpy().ravel(),
            ])
            edges = np.quantile(tv, np.linspace(0.0, 1.0, 7))
            buckets = np.clip(np.searchsorted(edges[1:-1], tv, side="right"), 0, 5)
            gini_stability = compute_gini_stability(buckets, np.concatenate([y_va, y_ca, y_sb]), np.concatenate([p_va, p_ca, p_sb]))

    # Optional blind holdout evaluation (strictly ledger-logged, never touches locked BAF M7 report!)
    blind_eval: dict[str, Any] | None = None
    unlock_record: dict[str, Any] | None = None
    if unlock_blind and splits.blind_holdout is not None:
        if manifest.split.locked_blind_report:
            raise ValueError(
                f"BLIND_LOCKED_PROTECTED: {manifest.dataset_id} has locked report {manifest.split.locked_blind_report}; "
                "refusing automatic blind re-run."
            )
        if ledger_path is not None:
            guard = BlindLockGuard(ledger_path)
            unlock_record = guard.record_unlock(
                dataset_id=manifest.dataset_id,
                eval_id=eval_id or f"cli-{manifest.dataset_id}-eval",
                model_sha256=model_sha,
                threshold_lock_sha256=state_sha,
            )
        X_bl = _encode_features(splits.blind_holdout, manifest, feature_cols, cat_vocab)
        y_bl = splits.blind_holdout.select(pl.col(target_col).cast(pl.Int64)).to_numpy().ravel()
        z_bl = booster.predict(X_bl.to_numpy(dtype=np.float64), raw_score=True, num_iteration=best_it)
        p_bl = _sigmoid(pa * z_bl + pb)
        cp_bl = evaluate_conformal_coverage(y_bl, mondrian_predict_sets_batch(p_bl, mq.q0, mq.q1))
        k_n = max(1, math.floor(0.02 * len(y_bl)))
        top_idx = np.argsort(-p_bl)[:k_n]
        prec_k = float(y_bl[top_idx].mean()) if k_n > 0 else 0.0
        blind_eval = {
            "split_name": splits.blind_split_name,
            "n_rows": len(y_bl),
            "n_pos": int((y_bl == 1).sum()),
            "pos_rate": round(float(y_bl.mean()), 6),
            "metrics": _binary_metrics(y_bl, p_bl),
            "cost_grid": _cost_grid_metrics(y_bl, p_bl),
            "top_2pct": {
                "k": k_n,
                "precision_at_k": round(prec_k, 6),
                "recall_at_k": round(float(y_bl[top_idx].sum() / max((y_bl == 1).sum(), 1)), 6),
                "alerts_per_fraud": round(1.0 / prec_k, 2) if prec_k > 0 else None,
            },
            "mondrian_cp": {k: round(v, 6) for k, v in cp_bl.items()},
            "unlock_ledger_record": unlock_record,
        }

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset_id": manifest.dataset_id,
        "domain": manifest.domain,
        "schema_sha256": schema_sha,
        "state_sha256": state_sha,
        "model_sha256": model_sha,
        "split_mode": splits.split_mode,
        "evaluation_validity": splits.evaluation_validity,
        "oot_metrics_applicable": splits.oot_metrics_applicable,
        "warnings": splits.warnings,
        "n_features": len(feature_cols),
        "n_categorical": len(cat_cols),
        "protected_attrs_excluded": manifest.roles.protected_attrs,
        "model_meta": {
            "best_iteration": best_it,
            "scale_pos_weight": 1.0,
            "unweighted_logloss": True,
            "platt_a": round(pa, 6),
            "platt_b": round(pb, 6),
            "platt_slope_ok": bool(abs(pa) > 1e-3),
        },
        "splits_stats": splits.stats,
        "metrics_val": _binary_metrics(y_va, p_va),
        "metrics_sandbox": _binary_metrics(y_sb, p_sb),
        "cost_grid_sandbox": _cost_grid_metrics(y_sb, p_sb),
        "mondrian_cp_sandbox": {"q0": round(mq.q0, 6), "q1": round(mq.q1, 6), **{k: round(v, 6) for k, v in cp_sb.items()}},
        "gini_stability": gini_stability,
        "blind_eval": blind_eval,
        "artifact_dir": str(out_dir),
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
