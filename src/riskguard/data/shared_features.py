"""Single pure feature engineering kernel shared by offline training & online FastAPI (Parity < 1e-6)."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from riskguard.data.verify_baf_schema import assert_no_protected_features

TARGET_COL = "fraud_bool"
TIME_COL = "month"
CONSTANT_DROP_COLS: tuple[str, ...] = ("device_fraud_count",)

PROTECTED_ATTRS: tuple[str, ...] = ("customer_age",)
SENSITIVE_SOCIOECON_ATTRS: tuple[str, ...] = ("income", "employment_status")

# Never expose protected or sensitive socioeconomic attributes in adverse action / SHAP Top-3 notices.
SENSITIVE_REASON_CODE_COLS: frozenset[str] = frozenset({
    "customer_age",
    "income",
    "employment_status",
    "limit_to_income_proxy",
})

SENTINEL_NEG_ONE_COLS: tuple[str, ...] = (
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
)

NEGATIVE_AS_MISSING_COLS: tuple[str, ...] = ("intended_balcon_amount",)
DP_CLAMP_ZERO_COLS: tuple[str, ...] = ("velocity_6h",)

CATEGORICAL_COLS: tuple[str, ...] = (
    "payment_type",
    "employment_status",
    "housing_status",
    "source",
    "device_os",
)

NUMERIC_BASE_COLS: tuple[str, ...] = (
    "income",
    "name_email_similarity",
    "prev_address_months_count",
    "current_address_months_count",
    "days_since_request",
    "intended_balcon_amount",
    "zip_count_4w",
    "velocity_6h",
    "velocity_24h",
    "velocity_4w",
    "bank_branch_count_8w",
    "date_of_birth_distinct_emails_4w",
    "credit_risk_score",
    "email_is_free",
    "phone_home_valid",
    "phone_mobile_valid",
    "bank_months_count",
    "has_other_cards",
    "proposed_credit_limit",
    "foreign_request",
    "session_length_in_minutes",
    "keep_alive_session",
    "device_distinct_emails_8w",
)

MISSING_FLAG_COLS: tuple[str, ...] = tuple(
    f"{c}__is_missing" for c in (*SENTINEL_NEG_ONE_COLS, *NEGATIVE_AS_MISSING_COLS)
)

DERIVED_NUMERIC_COLS: tuple[str, ...] = (
    "vel_spike_6h_4w",
    "vel_spike_24h_4w",
    "addr_stability_ratio",
    "limit_to_income_proxy",
)

RAW_INPUT_REQUIRED_COLS: tuple[str, ...] = (
    *NUMERIC_BASE_COLS,
    *CATEGORICAL_COLS,
    *PROTECTED_ATTRS,
)


def get_model_feature_columns(*, include_protected: bool = False) -> list[str]:
    """Return canonical ordered feature columns for both offline training and online serving."""
    cols: list[str] = [
        *NUMERIC_BASE_COLS,
        *MISSING_FLAG_COLS,
        *DERIVED_NUMERIC_COLS,
        *CATEGORICAL_COLS,
    ]
    if include_protected:
        cols.insert(0, "customer_age")
    assert_no_protected_features(cols, allow_protected=include_protected)
    return cols


def _to_json_scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isnan(fval) or math.isinf(fval):
            return None
        # Normalize -0.0 to 0.0 for canonical hashing
        if fval == 0.0:
            return 0.0
        return round(fval, 10)
    return str(value)


def canonicalize_features(features: dict[str, Any]) -> dict[str, Any]:
    """Canonical JSON-safe representation used for hashing and audit persistence."""
    return {str(k): _to_json_scalar(v) for k, v in sorted(features.items(), key=lambda kv: str(kv[0]))}


def compute_feature_sha256(features: dict[str, Any]) -> str:
    """Deterministic SHA-256 over canonicalized feature JSON (NaN->None, -0.0->0.0)."""
    canon = canonicalize_features(features)
    payload = json.dumps(
        canon, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _parse_optional_float(val: Any, *, strict: bool = True) -> float:
    if val is None:
        return float("nan")
    if isinstance(val, bool):
        if strict:
            raise TypeError(f"BOOLEAN_NOT_NUMERIC: {val!r}")
        return float("nan")
    try:
        fval = float(val)
    except (TypeError, ValueError):
        if strict:
            raise
        return float("nan")
    return fval if math.isfinite(fval) else float("nan")


def _normalize_cat_scalar(val: Any) -> str:
    if val is None:
        return "__MISSING__"
    if isinstance(val, (float, np.floating)) and (math.isnan(float(val)) or math.isinf(float(val))):
        return "__MISSING__"
    s = str(val)
    return "__MISSING__" if s.strip() == "" else s


def transform_single_row(
    raw: dict[str, Any], *, include_protected: bool = False, strict: bool = True
) -> dict[str, Any]:
    """Pure stateless single-row transformation identical to transform_batch_df.

    strict=True (default, online API): raises ValueError/TypeError on invalid non-numeric strings (422).
    strict=False (dirty-data parity): coerces invalid strings/inf to NaN matching transform_batch_df.
    """
    out: dict[str, Any] = {}

    if include_protected:
        out["customer_age"] = _parse_optional_float(raw.get("customer_age"), strict=strict)

    for col in NUMERIC_BASE_COLS:
        val = _parse_optional_float(raw.get(col), strict=strict)
        if col in SENTINEL_NEG_ONE_COLS:
            is_miss = 1.0 if (math.isnan(val) or val == -1.0) else 0.0
            out[f"{col}__is_missing"] = is_miss
            out[col] = float("nan") if is_miss == 1.0 else val
        elif col in NEGATIVE_AS_MISSING_COLS:
            is_miss = 1.0 if (math.isnan(val) or val < 0.0) else 0.0
            out[f"{col}__is_missing"] = is_miss
            out[col] = float("nan") if is_miss == 1.0 else val
        elif col in DP_CLAMP_ZERO_COLS:
            out[col] = float("nan") if math.isnan(val) else max(val, 0.0)
        else:
            out[col] = val

    v6 = out["velocity_6h"]
    v24 = out["velocity_24h"]
    v4w = out["velocity_4w"]
    denom_v4w = float("nan") if math.isnan(v4w) else max(v4w, 1.0)
    out["vel_spike_6h_4w"] = (
        float("nan") if (math.isnan(v6) or math.isnan(denom_v4w)) else (v6 / denom_v4w)
    )
    out["vel_spike_24h_4w"] = (
        float("nan") if (math.isnan(v24) or math.isnan(denom_v4w)) else (v24 / denom_v4w)
    )

    curr_m = out["current_address_months_count"]
    prev_m = out["prev_address_months_count"]
    if math.isnan(curr_m) or math.isnan(prev_m):
        out["addr_stability_ratio"] = float("nan")
    else:
        out["addr_stability_ratio"] = curr_m / (curr_m + prev_m + 1.0)

    lim = out["proposed_credit_limit"]
    inc = out["income"]
    if math.isnan(lim) or math.isnan(inc):
        out["limit_to_income_proxy"] = float("nan")
    else:
        out["limit_to_income_proxy"] = lim / max(inc, 0.05)

    for col in CATEGORICAL_COLS:
        out[col] = _normalize_cat_scalar(raw.get(col))

    ordered_cols = get_model_feature_columns(include_protected=include_protected)
    return {c: out[c] for c in ordered_cols}


def transform_batch_df(
    df: pd.DataFrame | pl.DataFrame, *, include_protected: bool = False
) -> pd.DataFrame:
    """Vectorized batch transformation mathematically identical to transform_single_row."""
    pdf = df.to_pandas() if isinstance(df, pl.DataFrame) else df.copy()
    data: dict[str, Any] = {}

    if include_protected:
        data["customer_age"] = pd.to_numeric(pdf["customer_age"], errors="coerce").to_numpy(dtype=np.float64)

    for col in NUMERIC_BASE_COLS:
        arr = pd.to_numeric(pdf[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        if col in SENTINEL_NEG_ONE_COLS:
            miss = np.isnan(arr) | (arr == -1.0)
            data[f"{col}__is_missing"] = miss.astype(np.float64)
            arr[miss] = np.nan
            data[col] = arr
        elif col in NEGATIVE_AS_MISSING_COLS:
            miss = np.isnan(arr) | (arr < 0.0)
            data[f"{col}__is_missing"] = miss.astype(np.float64)
            arr[miss] = np.nan
            data[col] = arr
        elif col in DP_CLAMP_ZERO_COLS:
            data[col] = np.where(np.isnan(arr), np.nan, np.maximum(arr, 0.0))
        else:
            data[col] = arr

    v6 = data["velocity_6h"]
    v24 = data["velocity_24h"]
    v4w = data["velocity_4w"]
    denom_v4w = np.where(np.isnan(v4w), np.nan, np.maximum(v4w, 1.0))
    data["vel_spike_6h_4w"] = np.where(np.isnan(v6) | np.isnan(denom_v4w), np.nan, v6 / denom_v4w)
    data["vel_spike_24h_4w"] = np.where(np.isnan(v24) | np.isnan(denom_v4w), np.nan, v24 / denom_v4w)

    curr_m = data["current_address_months_count"]
    prev_m = data["prev_address_months_count"]
    data["addr_stability_ratio"] = np.where(
        np.isnan(curr_m) | np.isnan(prev_m), np.nan, curr_m / (curr_m + prev_m + 1.0)
    )

    lim = data["proposed_credit_limit"]
    inc = data["income"]
    data["limit_to_income_proxy"] = np.where(
        np.isnan(lim) | np.isnan(inc), np.nan, lim / np.maximum(inc, 0.05)
    )

    for col in CATEGORICAL_COLS:
        s = pdf[col]
        norm = s.where(s.notna(), "__MISSING__").astype(str)
        data[col] = norm.where(norm.str.strip() != "", "__MISSING__").to_numpy()

    ordered_cols = get_model_feature_columns(include_protected=include_protected)
    return pd.DataFrame({c: data[c] for c in ordered_cols}, index=pdf.index)


def split_baf_months(
    df: pl.DataFrame,
    *,
    train_months: tuple[int, ...] = (0, 1, 2, 3),
    val_month: int = 4,
    cal_month: int = 5,
    sandbox_month: int = 6,
    blind_month: int = 7,
) -> dict[str, pl.DataFrame]:
    """Strict 5-segment whole-month zero-leakage partition with overlap guard."""
    sets = [set(train_months), {val_month}, {cal_month}, {sandbox_month}, {blind_month}]
    seen: set[int] = set()
    for s in sets:
        if seen & s:
            raise ValueError(f"MONTH_LEAKAGE: overlapping months {seen & s}")
        seen |= s
    return {
        "train_m0_m3": df.filter(pl.col(TIME_COL).is_in(list(train_months))),
        "val_m4": df.filter(pl.col(TIME_COL) == val_month),
        "cal_m5": df.filter(pl.col(TIME_COL) == cal_month),
        "sandbox_m6": df.filter(pl.col(TIME_COL) == sandbox_month),
        "blind_m7": df.filter(pl.col(TIME_COL) == blind_month),
    }


def extract_features_and_label(
    df: pl.DataFrame, *, include_protected: bool = False
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return transformed feature DataFrame and binary fraud_bool numpy array."""
    X = transform_batch_df(df, include_protected=include_protected)
    y = df.select(TARGET_COL).to_numpy().ravel().astype(np.int64)
    return X, y
