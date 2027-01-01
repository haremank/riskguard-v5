"""Zero-leakage IEEE-CIS feature engineering inspired by Chris Deotte (0.9600 solution).

Production safety invariants (fixing Kaggle competition leakage patterns):
- NEVER calls pd.concat([train, test]) for Frequency Encoding or Group Aggregations!
- EntityStatsEncoder fits strictly on training rows; unseen entities fall back to global priors.
- Causal UID velocity uses ONLY past transactions (strictly sorted by TransactionDT).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import pathlib
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

START_DATE = dt.datetime(2017, 11, 30)

BASE_NUM_COLS: tuple[str, ...] = (
    "TransactionAmt",
    "dist1",
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
    "C1", "C2", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12", "C13", "C14",
    "D1", "D2", "D3", "D4", "D10", "D11", "D15",
    "V12", "V13", "V19", "V20", "V35", "V36", "V45", "V53", "V54", "V62",
    "V70", "V75", "V76", "V82", "V83", "V87", "V91", "V127", "V130", "V131",
    "V258", "V281", "V283", "V294", "V307", "V308", "V310", "V312", "V314", "V317",
    "id_01", "id_02", "id_05", "id_06", "id_13", "id_19", "id_20",
)

BASE_CAT_COLS: tuple[str, ...] = (
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "M1", "M2", "M3", "M4", "M6",
    "DeviceType",
    "id_30",
    "id_31",
)

FREQ_ENCODE_COLS: tuple[str, ...] = ("card1", "addr1", "P_emaildomain", "uid")


def _norm_entity_id(val: Any) -> str:
    """Normalize float/int entity IDs identically ('13926.0' == '13926'); missing -> ''."""
    if val is None or (isinstance(val, (float, np.floating)) and (math.isnan(float(val)) or math.isinf(float(val)))):
        return ""
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return ""
    try:
        fv = float(s)
        if math.isfinite(fv) and fv.is_integer():
            return str(int(fv))
    except ValueError:
        pass
    return s


def add_base_time_and_uid_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive deterministic stateless time, cents, and Chris Deotte anonymous UID features.

    Missing card1/addr1/D1 components never collapse into a shared '-1_-1_NA' super-hotkey:
    incomplete anchors yield uid='' (bypassed by causal velocity).
    """
    out = df.copy()
    tx_dt = pd.to_numeric(out["TransactionDT"], errors="coerce").to_numpy(dtype=np.float64)
    day = tx_dt / 86400.0
    out["tx_day"] = day
    out["tx_hour"] = np.floor((tx_dt % 86400.0) / 3600.0)
    out["tx_dow"] = np.floor(day) % 7.0

    # Relative month index (0..5) covering ~6 months of IEEE-CIS train data (zero test peeking)
    month_idx = np.floor(day / 30.4375).astype(np.int64)
    out["dt_month"] = np.clip(month_idx, 0, 5)

    amt = pd.to_numeric(out["TransactionAmt"], errors="coerce").to_numpy(dtype=np.float64)
    out["amt_log"] = np.log1p(np.maximum(amt, 0.0))
    out["amt_cents"] = np.where(np.isnan(amt), np.nan, np.round(amt - np.floor(amt), 4))
    out["amt_is_whole"] = np.where(np.isnan(amt), 0.0, (np.abs(amt - np.round(amt)) < 1e-6).astype(np.float64))

    d1 = pd.to_numeric(out["D1"], errors="coerce").fillna(-999.0).to_numpy(dtype=np.float64)
    c1_list = [_norm_entity_id(v) for v in out["card1"].tolist()]
    a1_list = [_norm_entity_id(v) for v in out["addr1"].tolist()]
    uids: list[str] = []
    for c1, a1, dv, d1v in zip(c1_list, a1_list, day, d1):
        if not c1 or not a1 or not math.isfinite(dv):
            uids.append("")
        elif d1v >= 0:
            uids.append(f"{c1}_{a1}_{math.floor(dv - d1v)}")
        else:
            uids.append(f"{c1}_{a1}_NA")
    out["uid"] = pd.Series(uids, index=out.index)
    out["email_match"] = (
        out["P_emaildomain"].notna()
        & out["R_emaildomain"].notna()
        & (out["P_emaildomain"].astype(str) == out["R_emaildomain"].astype(str))
    ).astype(np.float64)
    return out


def compute_causal_uid_velocity(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal past 1h & 24h transaction counts per UID using O(N) dual deques.

    Guards:
    - Empty/missing UIDs are bypassed (never collide into a shared '-1_-1_NA' super-hotkey).
    - Optional TransactionID deduplication prevents double-counting retried transactions.
    - Non-finite TransactionDT or TransactionAmt never corrupts window eviction or amount diffs.
    """
    out = df.copy()
    raw_dts = pd.to_numeric(out["TransactionDT"], errors="coerce").to_numpy(dtype=np.float64)
    safe_dts = np.where(np.isfinite(raw_dts), raw_dts, np.inf)
    order = np.argsort(safe_dts, kind="mergesort")
    dts = raw_dts[order]
    uids = out["uid"].fillna("").astype(str).to_numpy()[order]
    amts = pd.to_numeric(out["TransactionAmt"], errors="coerce").to_numpy(dtype=np.float64)[order]
    tx_ids = out["TransactionID"].to_numpy()[order] if "TransactionID" in out.columns else None

    v1h = np.zeros(len(out), dtype=np.float64)
    v24h = np.zeros(len(out), dtype=np.float64)
    prev_amt_diff = np.full(len(out), np.nan, dtype=np.float64)
    hist_24h: dict[str, deque[tuple[float, float]]] = {}
    hist_1h: dict[str, deque[float]] = {}
    seen_ids: set[str] = set()

    for pos in range(len(order)):
        u = uids[pos]
        t = dts[pos]
        if not u or not math.isfinite(t):
            v1h[pos] = np.nan
            v24h[pos] = np.nan
            continue
        tid = str(tx_ids[pos]) if tx_ids is not None else None
        is_dup = (tid is not None) and (tid in seen_ids)
        a = amts[pos]
        q24 = hist_24h.get(u)
        q1 = hist_1h.get(u)
        if q24 is None or q1 is None:
            q24 = deque()
            q1 = deque()
            hist_24h[u] = q24
            hist_1h[u] = q1
        cutoff_24h = t - 86400.0
        cutoff_1h = t - 3600.0
        while q24 and q24[0][0] < cutoff_24h:
            q24.popleft()
        while q1 and q1[0] < cutoff_1h:
            q1.popleft()
        if q24:
            v24h[pos] = float(len(q24))
            v1h[pos] = float(len(q1))
            last_a = q24[-1][1]
            if math.isfinite(a) and math.isfinite(last_a):
                prev_amt_diff[pos] = a - last_a
        if not is_dup:
            q24.append((t, a))
            q1.append(t)
            if tid is not None:
                seen_ids.add(tid)

    inv_v1h = np.empty(len(out), dtype=np.float64)
    inv_v24h = np.empty(len(out), dtype=np.float64)
    inv_diff = np.empty(len(out), dtype=np.float64)
    inv_v1h[order] = v1h
    inv_v24h[order] = v24h
    inv_diff[order] = prev_amt_diff
    out["uid_tx_cnt_1h"] = inv_v1h
    out["uid_tx_cnt_24h"] = inv_v24h
    out["uid_prev_amt_diff"] = inv_diff
    return out


@dataclass
class EntityStatsEncoder:
    """Strictly train-only Frequency & Group Aggregation encoder (zero train/test concat leakage!)."""

    freq_maps: dict[str, dict[str, float]]
    uid_amt_mean: dict[str, float]
    uid_amt_std: dict[str, float]
    card1_amt_mean: dict[str, float]
    card1_amt_std: dict[str, float]
    global_amt_mean: float
    global_amt_std: float
    cat_vocab: dict[str, list[str]]

    @classmethod
    def fit(cls, df_train: pd.DataFrame) -> EntityStatsEncoder:
        n = max(len(df_train), 1)
        freq_maps: dict[str, dict[str, float]] = {}
        for col in FREQ_ENCODE_COLS:
            norm_s = pd.Series([_norm_entity_id(v) or "__MISSING__" for v in df_train[col].tolist()], index=df_train.index)
            vc = norm_s.value_counts(dropna=False)
            freq_maps[col] = {str(k): float(v / n) for k, v in vc.items()}

        amt = pd.to_numeric(df_train["TransactionAmt"], errors="coerce")
        g_mean = float(amt.mean()) if not math.isnan(float(amt.mean())) else 0.0
        g_std = float(amt.std()) if (amt.std() is not None and float(amt.std()) > 1e-6) else 1.0

        uid_grp = pd.DataFrame({"k": df_train["uid"].fillna("").astype(str), "a": amt}).groupby("k")["a"].agg(["mean", "std"])
        c1_norm = pd.Series([_norm_entity_id(v) or "-1" for v in df_train["card1"].tolist()], index=df_train.index)
        card_grp = pd.DataFrame({"k": c1_norm, "a": amt}).groupby("k")["a"].agg(["mean", "std"])

        cat_vocab: dict[str, list[str]] = {}
        for col in BASE_CAT_COLS:
            if col in df_train.columns:
                uniq = sorted(set(df_train[col].fillna("__MISSING__").astype(str).tolist()))
                cat_vocab[col] = uniq

        return cls(
            freq_maps=freq_maps,
            uid_amt_mean={str(k): float(v) for k, v in uid_grp["mean"].dropna().items()},
            uid_amt_std={str(k): float(v) for k, v in uid_grp["std"].dropna().items()},
            card1_amt_mean={str(k): float(v) for k, v in card_grp["mean"].dropna().items()},
            card1_amt_std={str(k): float(v) for k, v in card_grp["std"].dropna().items()},
            global_amt_mean=g_mean,
            global_amt_std=g_std,
            cat_vocab=cat_vocab,
        )

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        cols: dict[str, Any] = {}
        for col in BASE_NUM_COLS:
            if col in df.columns:
                cols[col] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            else:
                cols[col] = np.full(len(df), np.nan, dtype=np.float64)

        for extra in ("tx_hour", "tx_dow", "amt_log", "amt_cents", "amt_is_whole", "email_match", "uid_tx_cnt_1h", "uid_tx_cnt_24h", "uid_prev_amt_diff"):
            cols[extra] = pd.to_numeric(df[extra], errors="coerce").to_numpy(dtype=np.float64)

        for col in FREQ_ENCODE_COLS:
            fmap = self.freq_maps[col]
            s = [_norm_entity_id(v) or "__MISSING__" for v in df[col].tolist()]
            cols[f"{col}_fe"] = np.array([fmap.get(v, 0.0) for v in s], dtype=np.float64)

        amt = cols["TransactionAmt"]
        uid_s = df["uid"].fillna("").astype(str).to_numpy()
        c1_s = np.array([_norm_entity_id(v) or "-1" for v in df["card1"].tolist()], dtype=object)
        u_mean = np.array([self.uid_amt_mean.get(v, self.global_amt_mean) for v in uid_s], dtype=np.float64)
        u_std = np.array([max(self.uid_amt_std.get(v, self.global_amt_std), 1.0) for v in uid_s], dtype=np.float64)
        c_mean = np.array([self.card1_amt_mean.get(v, self.global_amt_mean) for v in c1_s], dtype=np.float64)
        c_std = np.array([max(self.card1_amt_std.get(v, self.global_amt_std), 1.0) for v in c1_s], dtype=np.float64)
        cols["amt_to_uid_mean"] = amt / np.maximum(u_mean, 1.0)
        cols["amt_z_uid"] = (amt - u_mean) / u_std
        cols["amt_z_card1"] = (amt - c_mean) / c_std

        for col in BASE_CAT_COLS:
            if col in self.cat_vocab:
                mapping = {v: float(i) for i, v in enumerate(self.cat_vocab[col])}
                if col in df.columns:
                    vals = df[col].fillna("__MISSING__").astype(str).to_numpy()
                    cols[col] = np.array([mapping.get(v, -1.0) for v in vals], dtype=np.float64)
                else:
                    cols[col] = np.full(len(df), -1.0, dtype=np.float64)

        return pd.DataFrame(cols, index=df.index)

    def state_sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "freq_maps": self.freq_maps,
            "uid_amt_mean": self.uid_amt_mean,
            "uid_amt_std": self.uid_amt_std,
            "card1_amt_mean": self.card1_amt_mean,
            "card1_amt_std": self.card1_amt_std,
            "global_amt_mean": self.global_amt_mean,
            "global_amt_std": self.global_amt_std,
            "cat_vocab": self.cat_vocab,
        }

    def save(self, path: pathlib.Path) -> str:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=True, separators=(",", ":")), encoding="utf-8")
        return self.state_sha256()

    @classmethod
    def load(cls, path: pathlib.Path) -> EntityStatsEncoder:
        raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        return cls(**raw)

    def transform_single(self, raw: dict[str, Any]) -> dict[str, float]:
        """Single-row online inference strictly sharing add_base_time_and_uid_features() + transform()."""
        row = dict(raw)
        for col in ("TransactionDT", "TransactionAmt", "D1", "card1", "addr1", "P_emaildomain", "R_emaildomain", *FREQ_ENCODE_COLS):
            row.setdefault(col, np.nan)
        df_one = add_base_time_and_uid_features(pd.DataFrame([row]))
        for vcol, default in (("uid_tx_cnt_1h", 0.0), ("uid_tx_cnt_24h", 0.0), ("uid_prev_amt_diff", np.nan)):
            if vcol not in df_one.columns:
                df_one[vcol] = default
        return {k: float(v) for k, v in self.transform(df_one).iloc[0].to_dict().items()}


def load_or_build_ieee_parquet(ieee_dir: str, out_parquet: str) -> pl.DataFrame:
    """Unzip if needed, join train_transaction + train_identity via Polars, cache to Zstd Parquet."""
    import pathlib
    import zipfile

    pq = pathlib.Path(out_parquet)
    if pq.exists():
        return pl.read_parquet(pq)
    d = pathlib.Path(ieee_dir)
    for zname in ("train_transaction.csv.zip", "train_identity.csv.zip"):
        zp = d / zname
        csv_name = zname[:-4]
        if zp.exists() and not (d / csv_name).exists():
            root = d.resolve()
            with zipfile.ZipFile(zp) as zf:
                for info in zf.infolist():
                    if not (root / info.filename).resolve().is_relative_to(root):
                        raise ValueError(f"ZIP_SLIP_BLOCKED: {info.filename!r}")
                zf.extractall(root)
    tx_cols = ["TransactionID", "isFraud", "TransactionDT"] + [
        c for c in (*BASE_NUM_COLS, *BASE_CAT_COLS) if not c.startswith(("id_", "Device"))
    ]
    id_cols = ["TransactionID"] + [
        c for c in (*BASE_NUM_COLS, *BASE_CAT_COLS) if c.startswith(("id_", "Device"))
    ]
    df_tx = pl.read_csv(d / "train_transaction.csv", columns=tx_cols, infer_schema_length=20000)
    df_id = pl.read_csv(d / "train_identity.csv", columns=id_cols, infer_schema_length=20000)
    joined = df_tx.join(df_id, on="TransactionID", how="left")
    pq.parent.mkdir(parents=True, exist_ok=True)
    joined.write_parquet(pq, compression="zstd")
    return joined
