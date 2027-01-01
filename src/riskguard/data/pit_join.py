"""Point-in-Time (ASOF) multi-table joiner enforcing zero future leakage and row-count conservation."""
from __future__ import annotations

import polars as pl


def point_in_time_asof_join(
    base_df: pl.DataFrame,
    aux_df: pl.DataFrame,
    *,
    by_keys: list[str],
    base_time_col: str,
    aux_time_col: str,
    tolerance: str | float | None = None,
    suffix: str = "_aux",
) -> pl.DataFrame:
    """Backward ASOF join keeping strictly aux_time <= base_time and asserting row conservation."""
    n_before = int(base_df.height)
    base_sorted = base_df.sort([*by_keys, base_time_col] if by_keys else [base_time_col])
    aux_sorted = aux_df.sort([*by_keys, aux_time_col] if by_keys else [aux_time_col])

    # Cast time columns to identical float dtype for consistent numeric comparison when non-datetime.
    b_dtype = base_sorted.schema[base_time_col]
    a_dtype = aux_sorted.schema[aux_time_col]
    if b_dtype != a_dtype and b_dtype.is_numeric() and a_dtype.is_numeric():
        base_sorted = base_sorted.with_columns(pl.col(base_time_col).cast(pl.Float64))
        aux_sorted = aux_sorted.with_columns(pl.col(aux_time_col).cast(pl.Float64))

    joined = base_sorted.join_asof(
        aux_sorted,
        left_on=base_time_col,
        right_on=aux_time_col,
        by=by_keys or None,
        strategy="backward",
        tolerance=tolerance,
        suffix=suffix,
    )
    if int(joined.height) != n_before:
        raise ValueError(
            f"ASOF_ROW_FANOUT_VIOLATION: expected {n_before} rows, got {joined.height} after joining aux table"
        )
    return joined


def assert_no_future_leak(
    df: pl.DataFrame, *, decision_time_col: str, feature_available_time_col: str
) -> None:
    """Assert every matched auxiliary timestamp satisfies available_time <= decision_time."""
    if feature_available_time_col not in df.columns:
        return
    leaked = int(
        df.filter(
            pl.col(feature_available_time_col).is_not_null()
            & (pl.col(feature_available_time_col) > pl.col(decision_time_col))
        ).height
    )
    if leaked > 0:
        raise ValueError(f"FUTURE_LEAKAGE_DETECTED: {leaked} rows have {feature_available_time_col} > {decision_time_col}")
