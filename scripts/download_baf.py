#!/usr/bin/env python3
"""Helper script for downloading the official Feedzai Bank Account Fraud (BAF) Base dataset.

Requires your own Kaggle API credentials (~/.kaggle/kaggle.json) — this repository ships NO raw data.
For instant zero-credential verification, use `sample_data/synthetic_baf_sample.json`.
"""
from __future__ import annotations

import hashlib
import pathlib
import subprocess
import sys


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    data_dir = pathlib.Path(__file__).resolve().parent.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    print("Dataset: sgpjesus/bank-account-fraud-dataset-neurips-2022 (Kaggle)")
    print(f"Target dir: {data_dir}")
    cmd = ["kaggle", "datasets", "download", "-d", "sgpjesus/bank-account-fraud-dataset-neurips-2022", "-p", str(data_dir), "--unzip"]
    try:
        subprocess.check_call(cmd)
    except FileNotFoundError:
        print("ERROR: `kaggle` CLI not installed. Install via `pip install kaggle` and configure ~/.kaggle/kaggle.json.", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as exc:
        print(f"ERROR: Kaggle download failed ({exc.returncode}). Check credentials/license acceptance.", file=sys.stderr)
        return exc.returncode
    csv_path = data_dir / "Base.csv"
    if csv_path.exists():
        print(f"Base.csv sha256={sha256_file(csv_path)} size={csv_path.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
