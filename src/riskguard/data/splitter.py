"""Universal TemporalSplitter with embargo, two-sided label maturity & honest cross-sectional downgrade."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from riskguard.data.manifest import DatasetManifest


@dataclass
class TemporalSplits:
    """Strictly ordered splits with blind holdout hidden (None) unless explicitly unlocked."""

    train: pl.DataFrame
    val: pl.DataFrame
    cal: pl.DataFrame
    sandbox: pl.DataFrame
    blind_holdout: pl.DataFrame | None
    split_mode: str
    evaluation_validity: str  # "CAUSAL_TEMPORAL_OOT" | "CROSS_SECTIONAL_IID_ONLY"
    blind_split_name: str  # "blind_oot" | "blind_holdout_iid"
    oot_metrics_applicable: bool
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def apply_label_maturity_filter(
    df: pl.DataFrame,
    *,
    event_time_col: str,
    label_available_time_col: str | None = None,
    maturity_window_days: int = 0,
    cutoff_time: float,
    time_unit: str = "days",
) -> tuple[pl.DataFrame, int]:
    """Two-sided right-censoring filter preventing immature y=0 and early-exposed y=1 bias.

    Retains only rows whose observation window has fully matured by `cutoff_time`.
    Returns (filtered_df, n_censored).
    """
    n_before = int(df.height)
    if label_available_time_col and label_available_time_col in df.columns:
        out = df.filter(pl.col(label_available_time_col) <= cutoff_time)
        return out, n_before - int(out.height)
    if maturity_window_days <= 0:
        return df, 0
    scale = {"seconds": 86400.0, "days": 1.0, "weeks": 1.0 / 7.0, "months": 1.0 / 30.4375}.get(time_unit, 1.0)
    win = float(maturity_window_days) * scale
    out = df.filter((pl.col(event_time_col).cast(pl.Float64) + win) <= float(cutoff_time))
    return out, n_before - int(out.height)


def _segment_stats(df: pl.DataFrame | None, target_col: str) -> dict[str, Any]:
    if df is None:
        return {"locked": True, "n_rows": None, "n_pos": None, "pos_rate": None}
    n = int(df.height)
    if n == 0:
        return {"locked": False, "n_rows": 0, "n_pos": 0, "pos_rate": None}
    n_pos = int(df.select(pl.col(target_col).cast(pl.Int64).sum()).item() or 0)
    return {"locked": False, "n_rows": n, "n_pos": n_pos, "pos_rate": round(n_pos / n, 6)}


def _compute_entity_overlap(a: pl.DataFrame, b: pl.DataFrame, entity_col: str | None) -> int | None:
    if not entity_col or entity_col not in a.columns or entity_col not in b.columns:
        return None
    sa = set(a.select(pl.col(entity_col).drop_nulls().unique()).to_series().to_list())
    sb = set(b.select(pl.col(entity_col).drop_nulls().unique()).to_series().to_list())
    return len(sa & sb)


def split_by_manifest(
    df: pl.DataFrame,
    manifest: DatasetManifest,
    *,
    unlock_blind: bool = False,
    seed: int = 42,
) -> TemporalSplits:
    """Split a DataFrame strictly according to DatasetManifest with anti-leakage guards."""
    sp = manifest.split
    target_col = manifest.roles.target_col
    if target_col not in df.columns:
        raise ValueError(f"MISSING_TARGET_COL: {target_col!r}")

    warnings: list[str] = []
    if sp.strategy == "cross_sectional_iid_only":
        warnings.append(
            "NO_TEMPORAL_AXIS: dataset lacks timestamp/period; OOT & Gini Stability are NOT_APPLICABLE."
        )
        n = int(df.height)
        y = df.select(pl.col(target_col).cast(pl.Int64)).to_numpy().ravel()
        rng = np.random.default_rng(seed)
        pos_idx = np.where(y == 1)[0]
        neg_idx = np.where(y == 0)[0]
        rng.shuffle(pos_idx)
        rng.shuffle(neg_idx)
        fracs = np.asarray(sp.fractions, dtype=np.float64)
        fracs = fracs / np.sum(fracs)
        cum = np.cumsum(fracs)

        def _slice(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
            return arr[round(lo * len(arr)): round(hi * len(arr))]

        idx_tr = np.concatenate([_slice(pos_idx, 0.0, cum[0]), _slice(neg_idx, 0.0, cum[0])])
        idx_va = np.concatenate([_slice(pos_idx, cum[0], cum[1]), _slice(neg_idx, cum[0], cum[1])])
        idx_ca = np.concatenate([_slice(pos_idx, cum[1], cum[2]), _slice(neg_idx, cum[1], cum[2])])
        idx_sb = np.concatenate([_slice(pos_idx, cum[2], cum[3]), _slice(neg_idx, cum[2], cum[3])])
        idx_bl = np.concatenate([_slice(pos_idx, cum[3], 1.0), _slice(neg_idx, cum[3], 1.0)])

        df_tr = df[idx_tr.tolist()]
        df_va = df[idx_va.tolist()]
        df_ca = df[idx_ca.tolist()]
        df_sb = df[idx_sb.tolist()]
        df_bl = df[idx_bl.tolist()] if unlock_blind else None
        return TemporalSplits(
            train=df_tr,
            val=df_va,
            cal=df_ca,
            sandbox=df_sb,
            blind_holdout=df_bl,
            split_mode=sp.strategy,
            evaluation_validity="CROSS_SECTIONAL_IID_ONLY",
            blind_split_name="blind_holdout_iid",
            oot_metrics_applicable=False,
            warnings=warnings,
            stats={
                "n_total": n,
                "train": _segment_stats(df_tr, target_col),
                "val": _segment_stats(df_va, target_col),
                "cal": _segment_stats(df_ca, target_col),
                "sandbox": _segment_stats(df_sb, target_col),
                "blind_holdout_iid": _segment_stats(df_bl, target_col),
            },
        )

    if sp.strategy == "explicit_period":
        pcol = manifest.roles.period_col
        if not pcol or pcol not in df.columns:
            raise ValueError(f"MISSING_PERIOD_COL: {pcol!r}")
        df_tr = df.filter(pl.col(pcol).is_in(sp.train_periods))
        df_va = df.filter(pl.col(pcol) == sp.val_period)
        df_ca = df.filter(pl.col(pcol) == sp.cal_period)
        df_sb = df.filter(pl.col(pcol) == sp.sandbox_period)
        df_bl = df.filter(pl.col(pcol) == sp.blind_period) if unlock_blind else None
        cal_pos = int(df_ca.select(pl.col(target_col).cast(pl.Int64).sum()).item() or 0)
        if cal_pos < sp.min_positives_cal:
            raise ValueError(f"CAL_MINORITY_GUARD: {cal_pos} < min_positives_cal={sp.min_positives_cal}")
        return TemporalSplits(
            train=df_tr,
            val=df_va,
            cal=df_ca,
            sandbox=df_sb,
            blind_holdout=df_bl,
            split_mode=sp.strategy,
            evaluation_validity="CAUSAL_TEMPORAL_OOT",
            blind_split_name="blind_oot",
            oot_metrics_applicable=True,
            warnings=warnings,
            stats={
                "n_total": int(df.height),
                "train": _segment_stats(df_tr, target_col),
                "val": _segment_stats(df_va, target_col),
                "cal": _segment_stats(df_ca, target_col),
                "sandbox": _segment_stats(df_sb, target_col),
                "blind_oot": _segment_stats(df_bl, target_col),
                "entity_overlap_train_sandbox": _compute_entity_overlap(df_tr, df_sb, manifest.roles.entity_id_col),
            },
        )

    # event_time_with_embargo / rolling_time_window
    tcol = manifest.roles.event_time_col
    if not tcol or tcol not in df.columns:
        raise ValueError(f"MISSING_EVENT_TIME_COL: {tcol!r}")
    ordered = df.sort(tcol)
    n = int(ordered.height)
    fracs = np.asarray(sp.fractions, dtype=np.float64)
    fracs = fracs / np.sum(fracs)
    c = np.cumsum(fracs)
    b1, b2, b3, b4 = [round(x * n) for x in c[:4]]
    t_vals = ordered.select(pl.col(tcol).cast(pl.Float64)).to_numpy().ravel()
    _unit_div = {
        "seconds": 1.0,
        "minutes": 60.0,
        "hours": 3600.0,
        "days": 86400.0,
        "weeks": 604800.0,
        "months": 2629800.0,
    }.get(sp.time_unit, 1.0)
    emb = float(sp.embargo_seconds) / _unit_div

    df_tr = ordered[:b1]
    n_censored_train = 0
    if manifest.label_maturity.maturity_window_days > 0 and manifest.label_maturity.censor_incomplete_tail:
        df_tr, n_censored_train = apply_label_maturity_filter(
            df_tr,
            event_time_col=tcol,
            label_available_time_col=manifest.roles.label_available_time_col,
            maturity_window_days=manifest.label_maturity.maturity_window_days,
            cutoff_time=float(t_vals[b1 - 1]) if b1 > 0 else 0.0,
            time_unit=sp.time_unit,
        )

    t1 = float(t_vals[b1 - 1]) + emb if b1 > 0 else float("-inf")
    t2 = float(t_vals[b2 - 1]) + emb if b2 > 0 else float("-inf")
    t3 = float(t_vals[b3 - 1]) + emb if b3 > 0 else float("-inf")
    t4 = float(t_vals[b4 - 1]) + emb if b4 > 0 else float("-inf")

    df_va = ordered.filter((pl.col(tcol).cast(pl.Float64) > t1) & (pl.col(tcol).cast(pl.Float64) <= float(t_vals[b2 - 1])))
    df_ca = ordered.filter((pl.col(tcol).cast(pl.Float64) > t2) & (pl.col(tcol).cast(pl.Float64) <= float(t_vals[b3 - 1])))
    df_sb = ordered.filter((pl.col(tcol).cast(pl.Float64) > t3) & (pl.col(tcol).cast(pl.Float64) <= float(t_vals[b4 - 1])))
    df_bl = ordered.filter(pl.col(tcol).cast(pl.Float64) > t4) if unlock_blind else None

    if emb > 0:
        warnings.append(f"EMBARGO_APPLIED: {sp.embargo_seconds}s ({emb:g} {sp.time_unit}) excluded at every split boundary.")
    cal_pos = int(df_ca.select(pl.col(manifest.roles.target_col).cast(pl.Int64).sum()).item() or 0)
    if cal_pos < sp.min_positives_cal:
        warnings.append(f"LOW_CAL_POSITIVES: cal_pos={cal_pos} < min_positives_cal={sp.min_positives_cal}")
    if n_censored_train > 0:
        warnings.append(f"LABEL_MATURITY_CENSORED: {n_censored_train} immature rows dropped from train tail.")

    return TemporalSplits(
        train=df_tr,
        val=df_va,
        cal=df_ca,
        sandbox=df_sb,
        blind_holdout=df_bl,
        split_mode=sp.strategy,
        evaluation_validity="CAUSAL_TEMPORAL_OOT",
        blind_split_name="blind_oot",
        oot_metrics_applicable=True,
        warnings=warnings,
        stats={
            "n_total": n,
            "n_censored_train": n_censored_train,
            "embargo": emb,
            "train": _segment_stats(df_tr, target_col),
            "val": _segment_stats(df_va, target_col),
            "cal": _segment_stats(df_ca, target_col),
            "sandbox": _segment_stats(df_sb, target_col),
            "blind_oot": _segment_stats(df_bl, target_col),
            "entity_overlap_train_sandbox": _compute_entity_overlap(df_tr, df_sb, manifest.roles.entity_id_col),
        },
    )
