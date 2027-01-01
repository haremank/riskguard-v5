#!/usr/bin/env python3
"""Generate a tiny (<100KB) deterministic synthetic BAF-schema sample fixture for zero-credential cold start."""
from __future__ import annotations

import json
import pathlib

import numpy as np


def main() -> None:
    rng = np.random.default_rng(2027)
    out = pathlib.Path(__file__).resolve().parent.parent / "sample_data" / "synthetic_baf_sample.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(120):
        fraud = int(rng.random() < 0.08)
        rows.append({
            "case_id": f"SYN_{i:04d}",
            "month": int(rng.choice([4, 5, 6, 7])),
            "fraud_bool": fraud,
            "income": round(float(rng.uniform(0.1, 0.9)), 2),
            "name_email_similarity": round(float(rng.uniform(0.0, 1.0) * (0.45 if fraud else 1.0)), 4),
            "credit_risk_score": int(rng.normal(190 if fraud else 110, 45)),
            "foreign_request": int(rng.random() < (0.35 if fraud else 0.05)),
            "email_is_free": int(rng.random() < 0.55),
            "velocity_6h": round(float(rng.exponential(5500 if fraud else 2500)), 1),
            "velocity_4w": round(float(rng.exponential(4200 if fraud else 3800)), 1),
            "proposed_credit_limit": float(rng.choice([200, 500, 1000, 1500, 2000])),
            "device_distinct_emails_8w": int(rng.choice([1, 2, 3]) if fraud else rng.choice([0, 1, 1, 1])),
            "customer_age": int(rng.choice([20, 30, 40, 50, 60])),
        })
    out.write_text(json.dumps({"schema": "synthetic-baf-v1", "n": len(rows), "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
