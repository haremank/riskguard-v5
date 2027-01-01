"""Day 1 module: BAF CSV->Parquet conversion, schema/Pandera verification, 3 sentinel mutations, DuckDB 3-CTE audit & EDA JSON."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from datetime import UTC, datetime
from typing import Any

import duckdb
import pandas as pd
import pandera.pandas as pa
import polars as pl

from riskguard.config import REPO_ROOT, load_yaml

EXPECTED_REQUIRED_COLS = [
    "fraud_bool",
    "income",
    "name_email_similarity",
    "prev_address_months_count",
    "current_address_months_count",
    "customer_age",
    "days_since_request",
    "intended_balcon_amount",
    "payment_type",
    "zip_count_4w",
    "velocity_6h",
    "velocity_24h",
    "velocity_4w",
    "bank_branch_count_8w",
    "date_of_birth_distinct_emails_4w",
    "employment_status",
    "credit_risk_score",
    "email_is_free",
    "housing_status",
    "phone_home_valid",
    "phone_mobile_valid",
    "bank_months_count",
    "has_other_cards",
    "proposed_credit_limit",
    "foreign_request",
    "source",
    "session_length_in_minutes",
    "device_os",
    "keep_alive_session",
    "device_distinct_emails_8w",
    "device_fraud_count",
    "month",
]

SENTINEL_NEG_ONE_COLS = [
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
]

PROTECTED_ATTRS = ("customer_age",)


def sha256_file(path: pathlib.Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_parquet(csv_path: pathlib.Path | None, parquet_path: pathlib.Path) -> dict[str, Any]:
    """Convert Base.csv -> Base.parquet via polars if parquet does not yet exist."""
    info: dict[str, Any] = {"converted": False, "parquet_path": str(parquet_path)}
    if parquet_path.exists():
        info["parquet_sha256"] = sha256_file(parquet_path)
        info["parquet_bytes"] = parquet_path.stat().st_size
        if csv_path and csv_path.exists():
            info["source_csv_sha256"] = sha256_file(csv_path)
            info["source_csv_bytes"] = csv_path.stat().st_size
        return info
    if csv_path is None or not csv_path.exists():
        raise FileNotFoundError(f"Neither parquet ({parquet_path}) nor csv ({csv_path}) exists.")
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df = pl.read_csv(csv_path, infer_schema_length=10000)
    tmp_path = parquet_path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp_path, compression="zstd")
    tmp_path.replace(parquet_path)
    info.update(
        {
            "converted": True,
            "source_csv_path": str(csv_path),
            "source_csv_bytes": csv_path.stat().st_size,
            "source_csv_sha256": sha256_file(csv_path),
            "parquet_bytes": parquet_path.stat().st_size,
            "parquet_sha256": sha256_file(parquet_path),
        }
    )
    return info


def build_baf_schema() -> pa.DataFrameSchema:
    """Pandera contract for raw Feedzai BAF Base rows (before -1/negative-missing cleaning)."""
    return pa.DataFrameSchema(
        {
            "fraud_bool": pa.Column(int, checks=pa.Check.isin([0, 1]), nullable=False, coerce=True),
            "month": pa.Column(int, checks=pa.Check.in_range(0, 7), nullable=False, coerce=True),
            "customer_age": pa.Column(int, checks=pa.Check.gt(0), nullable=False, coerce=True),
            "income": pa.Column(float, checks=pa.Check.in_range(0.0, 1.0), nullable=False, coerce=True),
            "proposed_credit_limit": pa.Column(float, checks=pa.Check.gt(0.0), nullable=False, coerce=True),
            "prev_address_months_count": pa.Column(float, checks=pa.Check.ge(-1.0), nullable=False, coerce=True),
            "current_address_months_count": pa.Column(float, checks=pa.Check.ge(-1.0), nullable=False, coerce=True),
            "bank_months_count": pa.Column(float, checks=pa.Check.ge(-1.0), nullable=False, coerce=True),
            "session_length_in_minutes": pa.Column(float, checks=pa.Check.ge(-1.0), nullable=False, coerce=True),
            "device_distinct_emails_8w": pa.Column(float, checks=pa.Check.ge(-1.0), nullable=False, coerce=True),
            "intended_balcon_amount": pa.Column(float, nullable=False, coerce=True),
            "velocity_6h": pa.Column(float, nullable=False, coerce=True),
            "device_fraud_count": pa.Column(int, checks=pa.Check.ge(0), nullable=False, coerce=True),
        },
        strict=False,
    )


def assert_no_protected_features(feature_cols: list[str], allow_protected: bool = False) -> None:
    """Guard blocking statutory protected attributes from entering model features unless explicitly ablated."""
    if allow_protected:
        return
    hits = [c for c in feature_cols if c in PROTECTED_ATTRS]
    if hits:
        raise ValueError(f"PROTECTED_ATTR_LEAK: {hits} disallowed when allow_protected=False")


def run_sentinel_mutations(sample_pd: pd.DataFrame, schema: pa.DataFrameSchema) -> dict[str, Any]:
    """Run the 3 high-kill sentinel mutation tests locked by SPEC_V5_FINAL.md."""
    results: dict[str, Any] = {}

    # Mutation 1: invalid sentinel -999 injected into prev_address_months_count
    m1 = sample_pd.copy()
    m1.loc[m1.index[0], "prev_address_months_count"] = -999
    try:
        schema.validate(m1)
        results["mutation_1_neg_sentinel"] = {"caught": False, "error": None}
    except pa.errors.SchemaError as exc:
        results["mutation_1_neg_sentinel"] = {"caught": True, "error": type(exc).__name__}

    # Mutation 2: NaN injected into non-nullable proposed_credit_limit
    m2 = sample_pd.copy()
    m2.loc[m2.index[0], "proposed_credit_limit"] = float("nan")
    try:
        schema.validate(m2)
        results["mutation_2_nan_injection"] = {"caught": False, "error": None}
    except pa.errors.SchemaError as exc:
        results["mutation_2_nan_injection"] = {"caught": True, "error": type(exc).__name__}

    # Mutation 3: protected attribute customer_age passed to model feature list
    try:
        assert_no_protected_features(["income", "credit_risk_score", "customer_age"], allow_protected=False)
        results["mutation_3_protected_attr_block"] = {"caught": False, "error": None}
    except ValueError as exc:
        results["mutation_3_protected_attr_block"] = {"caught": True, "error": str(exc)}

    all_caught = all(v["caught"] for v in results.values())
    if not all_caught:
        raise RuntimeError(f"Sentinel mutation check failed: {results}")
    return {"all_caught": all_caught, "details": results}


def run_audit(parquet_path: pathlib.Path, csv_path: pathlib.Path | None, out_path: pathlib.Path) -> dict[str, Any]:
    policy = load_yaml("configs/split_policy.yaml")
    min_m5_pos = int(policy["splits"]["min_m5_positives"])
    file_info = ensure_parquet(csv_path, parquet_path)

    df = pl.read_parquet(parquet_path)
    missing_cols = [c for c in EXPECTED_REQUIRED_COLS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in EXPECTED_REQUIRED_COLS]
    if missing_cols:
        raise ValueError(f"Missing required BAF columns: {missing_cols}")

    schema = build_baf_schema()
    # Validate full contract on Pandas view of validated columns (fast for 1M rows)
    contract_cols = list(schema.columns.keys())
    contract_pd = df.select(contract_cols).to_pandas()
    schema.validate(contract_pd)

    mutations = run_sentinel_mutations(contract_pd.head(64).copy(), schema)

    n_rows = int(df.height)
    monthly_df = (
        df.group_by("month")
        .agg(
            pl.len().alias("n_rows"),
            pl.col("fraud_bool").sum().alias("n_fraud"),
            pl.col("fraud_bool").mean().alias("fraud_rate"),
            pl.col("proposed_credit_limit").mean().alias("avg_limit"),
            pl.col("proposed_credit_limit").filter(pl.col("fraud_bool") == 1).mean().alias("avg_limit_fraud"),
            pl.col("proposed_credit_limit").filter(pl.col("fraud_bool") == 0).mean().alias("avg_limit_good"),
        )
        .sort("month")
    )
    monthly_rows = [
        {
            "month": int(r["month"]),
            "n_rows": int(r["n_rows"]),
            "n_fraud": int(r["n_fraud"]),
            "fraud_rate": round(float(r["fraud_rate"]), 6),
            "avg_limit": round(float(r["avg_limit"]), 2),
            "avg_limit_fraud": round(float(r["avg_limit_fraud"]), 2) if r["avg_limit_fraud"] is not None else None,
            "avg_limit_good": round(float(r["avg_limit_good"]), 2) if r["avg_limit_good"] is not None else None,
        }
        for r in monthly_df.to_dicts()
    ]
    m5_entry = next((r for r in monthly_rows if r["month"] == 5), None)
    if m5_entry is None or m5_entry["n_fraud"] < min_m5_pos:
        raise AssertionError(f"M5 positive count guard failed: {m5_entry} < {min_m5_pos}")

    sentinel_stats: dict[str, Any] = {}
    for col in SENTINEL_NEG_ONE_COLS:
        cnt_neg1 = int(df.select((pl.col(col) == -1).sum()).item())
        cnt_lt_neg1 = int(df.select((pl.col(col) < -1).sum()).item())
        col_min = float(df.select(pl.col(col).min()).item())
        col_max = float(df.select(pl.col(col).max()).item())
        sentinel_stats[col] = {
            "count_eq_neg1": cnt_neg1,
            "ratio_eq_neg1": round(cnt_neg1 / n_rows, 6),
            "count_lt_neg1": cnt_lt_neg1,
            "min": round(col_min, 4),
            "max": round(col_max, 4),
        }

    ib_neg_cnt = int(df.select((pl.col("intended_balcon_amount") < 0).sum()).item())
    ib_stats = {
        "count_lt_0": ib_neg_cnt,
        "ratio_lt_0": round(ib_neg_cnt / n_rows, 6),
        "min": round(float(df.select(pl.col("intended_balcon_amount").min()).item()), 4),
        "p50": round(float(df.select(pl.col("intended_balcon_amount").median()).item()), 4),
        "max": round(float(df.select(pl.col("intended_balcon_amount").max()).item()), 4),
    }

    v6_neg_cnt = int(df.select((pl.col("velocity_6h") < 0).sum()).item())
    v6_stats = {
        "count_lt_0": v6_neg_cnt,
        "ratio_lt_0": round(v6_neg_cnt / n_rows, 6),
        "min": round(float(df.select(pl.col("velocity_6h").min()).item()), 4),
        "p50": round(float(df.select(pl.col("velocity_6h").median()).item()), 4),
        "max": round(float(df.select(pl.col("velocity_6h").max()).item()), 4),
    }

    dfc_counts = (
        df.group_by("device_fraud_count")
        .agg(pl.len().alias("n_rows"))
        .sort("device_fraud_count")
        .to_dicts()
    )
    dfc_stats = {
        "unique_values": [int(r["device_fraud_count"]) for r in dfc_counts],
        "is_constant_zero": len(dfc_counts) == 1 and int(dfc_counts[0]["device_fraud_count"]) == 0,
        "nonzero_count": int(df.select((pl.col("device_fraud_count") != 0).sum()).item()),
        "value_counts": {str(int(r["device_fraud_count"])): int(r["n_rows"]) for r in dfc_counts},
    }

    pcl_tiers = (
        df.group_by("proposed_credit_limit")
        .agg(
            pl.len().alias("n_rows"),
            pl.col("fraud_bool").sum().alias("n_fraud"),
            pl.col("fraud_bool").mean().alias("fraud_rate"),
        )
        .sort("proposed_credit_limit")
        .to_dicts()
    )
    avg_lim_f = float(df.filter(pl.col("fraud_bool") == 1).select(pl.col("proposed_credit_limit").mean()).item())
    avg_lim_g = float(df.filter(pl.col("fraud_bool") == 0).select(pl.col("proposed_credit_limit").mean()).item())
    pcl_stats = {
        "overall_avg_fraud": round(avg_lim_f, 2),
        "overall_avg_good": round(avg_lim_g, 2),
        "direction_fraud_gt_good": avg_lim_f > avg_lim_g,
        "min_tier": float(min(r["proposed_credit_limit"] for r in pcl_tiers)),
        "n_distinct_tiers": len(pcl_tiers),
        "tiers": [
            {
                "limit": float(r["proposed_credit_limit"]),
                "n_rows": int(r["n_rows"]),
                "n_fraud": int(r["n_fraud"]),
                "fraud_rate": round(float(r["fraud_rate"]), 6),
            }
            for r in pcl_tiers
        ],
    }

    def _age_group_summary(frame: pl.DataFrame) -> list[dict[str, Any]]:
        rows = (
            frame.with_columns(
                pl.when(pl.col("customer_age") >= 50).then(pl.lit("50+")).otherwise(pl.lit("<50")).alias("age_group")
            )
            .group_by("age_group")
            .agg(
                pl.len().alias("n_rows"),
                pl.col("fraud_bool").sum().alias("n_fraud"),
                pl.col("fraud_bool").mean().alias("fraud_rate"),
                pl.col("proposed_credit_limit").mean().alias("avg_limit"),
            )
            .sort("age_group")
            .to_dicts()
        )
        return [
            {
                "age_group": str(r["age_group"]),
                "n_rows": int(r["n_rows"]),
                "n_fraud": int(r["n_fraud"]),
                "fraud_rate": round(float(r["fraud_rate"]), 6),
                "avg_limit": round(float(r["avg_limit"]), 2),
            }
            for r in rows
        ]

    age_overall = _age_group_summary(df)
    age_m0_3 = _age_group_summary(df.filter(pl.col("month").is_in([0, 1, 2, 3])))

    # Execute 3-CTE DuckDB cohort audit SQL verbatim
    sql_path = REPO_ROOT / "sql" / "baf_cohort_audit.sql"
    sql_text = sql_path.read_text(encoding="utf-8")
    con = duckdb.connect(":memory:")
    sql_rel = con.execute(sql_text)
    sql_cols = [d[0] for d in sql_rel.description]
    sql_rows = [dict(zip(sql_cols, row)) for row in sql_rel.fetchall()]
    con.close()

    total_fraud = int(df.select(pl.col("fraud_bool").sum()).item())
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": policy["dataset"]["name"],
        "file_info": file_info,
        "schema_check": {
            "n_rows": n_rows,
            "n_cols": len(df.columns),
            "columns": df.columns,
            "dtypes": {c: str(dt) for c, dt in zip(df.columns, df.dtypes)},
            "missing_required_cols": missing_cols,
            "extra_cols": extra_cols,
            "pandera_passed": True,
        },
        "total_fraud": total_fraud,
        "overall_fraud_rate": round(total_fraud / n_rows, 6),
        "m5_positives_guard": {
            "min_required": min_m5_pos,
            "actual_m5_n_fraud": m5_entry["n_fraud"],
            "passed": True,
        },
        "monthly_cohorts": monthly_rows,
        "sentinel_neg_one_cols": sentinel_stats,
        "intended_balcon_amount_neg": ib_stats,
        "velocity_6h_neg": v6_stats,
        "device_fraud_count": dfc_stats,
        "proposed_credit_limit": pcl_stats,
        "customer_age_50plus_baseline": {
            "overall": age_overall,
            "m0_to_m3": age_m0_3,
        },
        "null_counts": {c: int(v) for c, v in df.null_count().to_dicts()[0].items() if int(v) > 0},
        "sentinel_mutations": mutations,
        "duckdb_cohort_audit_sql": {
            "sql_file": "sql/baf_cohort_audit.sql",
            "row_count": len(sql_rows),
            "rows": sql_rows,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Feedzai BAF Base.parquet schema and EDA assumptions.")
    parser.add_argument("--csv", type=pathlib.Path, default=REPO_ROOT / "data" / "Base.csv")
    parser.add_argument("--parquet", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    rep = run_audit(args.parquet, args.csv, args.out)
    print(
        f"OK rows={rep['schema_check']['n_rows']} cols={rep['schema_check']['n_cols']} "
        f"fraud={rep['total_fraud']} ({rep['overall_fraud_rate']:.5f}) "
        f"M5_n1={rep['m5_positives_guard']['actual_m5_n_fraud']} "
        f"dfc_const0={rep['device_fraud_count']['is_constant_zero']} "
        f"mutations_all_caught={rep['sentinel_mutations']['all_caught']} "
        f"sql_rows={rep['duckdb_cohort_audit_sql']['row_count']} -> {args.out}"
    )


if __name__ == "__main__":
    main()
