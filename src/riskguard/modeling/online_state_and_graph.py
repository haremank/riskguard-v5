"""Online streaming velocity state store (Feldera-style parity) + bounded 1-hop entity graph features.

Eliminates training-serving skew on stateful rolling windows without deploying heavy Flink/GNN infra,
and avoids GNN neighbor explosion via bounded degree caps (`max_degree`).
"""
from __future__ import annotations

import math
import pathlib
import sqlite3
import threading
from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class VelocitySnapshot:
    cnt_1h: int
    cnt_24h: int
    cnt_7d: int
    time_since_last_sec: float | None
    prev_amt_diff: float | None


class OnlineVelocityStore(Protocol):
    """Port abstracting online rolling window state (memory / SQLite / Redis)."""

    def observe(self, entity_key: str, ts_sec: float, amount: float) -> VelocitySnapshot: ...


class InMemoryVelocityStore:
    """Thread-safe O(1)-amortized sliding window store matching offline causal deques 1:1."""

    def __init__(self, *, max_events_per_entity: int = 2000) -> None:
        self._lock = threading.Lock()
        self._max_events = max_events_per_entity
        self._events: dict[str, deque[tuple[float, float]]] = {}

    def observe(self, entity_key: str, ts_sec: float, amount: float) -> VelocitySnapshot:
        if not entity_key or not math.isfinite(ts_sec):
            return VelocitySnapshot(0, 0, 0, None, None)
        with self._lock:
            dq = self._events.get(entity_key)
            if dq is None:
                dq = deque(maxlen=self._max_events)
                self._events[entity_key] = dq
            while dq and dq[0][0] < ts_sec - 604800.0:
                dq.popleft()

            c1 = sum(1 for t, _ in dq if t >= ts_sec - 3600.0)
            c24 = sum(1 for t, _ in dq if t >= ts_sec - 86400.0)
            c7 = len(dq)
            if dq:
                last_t, last_a = dq[-1]
                ts_last = ts_sec - last_t
                diff = (amount - last_a) if (math.isfinite(amount) and math.isfinite(last_a)) else None
            else:
                ts_last, diff = None, None
            dq.append((ts_sec, amount if math.isfinite(amount) else float("nan")))
            return VelocitySnapshot(c1, c24, c7, ts_last, diff)


class SqliteVelocityStore:
    """Durable restart-safe SQLite WAL backing for OnlineVelocityStore."""

    def __init__(self, db_path: str | pathlib.Path) -> None:
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS entity_velocity_events (
                entity_key TEXT NOT NULL,
                ts_sec     REAL NOT NULL,
                amount     REAL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_vel_ent_ts ON entity_velocity_events(entity_key, ts_sec)"
        )

    def observe(self, entity_key: str, ts_sec: float, amount: float) -> VelocitySnapshot:
        if not entity_key or not math.isfinite(ts_sec):
            return VelocitySnapshot(0, 0, 0, None, None)
        with self._lock:
            self._conn.execute(
                "DELETE FROM entity_velocity_events WHERE entity_key = ? AND ts_sec < ?",
                (entity_key, ts_sec - 604800.0),
            )
            rows = self._conn.execute(
                "SELECT ts_sec, amount FROM entity_velocity_events WHERE entity_key = ? ORDER BY ts_sec ASC",
                (entity_key,),
            ).fetchall()
            c1 = sum(1 for t, _ in rows if t >= ts_sec - 3600.0)
            c24 = sum(1 for t, _ in rows if t >= ts_sec - 86400.0)
            c7 = len(rows)
            if rows:
                last_t, last_a = rows[-1]
                ts_last = ts_sec - float(last_t)
                diff = (amount - float(last_a)) if (last_a is not None and math.isfinite(amount)) else None
            else:
                ts_last, diff = None, None
            safe_amt = amount if math.isfinite(amount) else None
            self._conn.execute(
                "INSERT INTO entity_velocity_events (entity_key, ts_sec, amount) VALUES (?, ?, ?)",
                (entity_key, float(ts_sec), safe_amt),
            )
            return VelocitySnapshot(c1, c24, c7, ts_last, diff)

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def build_bounded_1hop_entity_features(
    df: pd.DataFrame,
    *,
    entity_pairs: tuple[tuple[str, str], ...] = (("card1", "addr1"), ("card1", "P_emaildomain"), ("addr1", "P_emaildomain")),
    train_mask: np.ndarray | None = None,
    max_degree: int = 500,
) -> pd.DataFrame:
    """Build strictly train-bounded 1-hop bipartite distinct-neighbor counts (avoids GNN neighbor explosion).

    High distinct-neighbor counts (e.g., 1 card linked to many addresses/emails, or 1 email linked
    to many cards) expose coordinated fraud rings in O(N) time and O(1) online lookup.
    """
    n = len(df)
    mask = np.ones(n, dtype=bool) if train_mask is None else np.asarray(train_mask, dtype=bool)
    out: dict[str, np.ndarray] = {}

    for src_col, dst_col in entity_pairs:
        if src_col not in df.columns or dst_col not in df.columns:
            continue
        s_raw = df[src_col].astype(object).where(df[src_col].notna(), "").astype(str).to_numpy()
        d_raw = df[dst_col].astype(object).where(df[dst_col].notna(), "").astype(str).to_numpy()
        src_to_dst: dict[str, set[str]] = {}
        dst_to_src: dict[str, set[str]] = {}
        for i in np.where(mask)[0]:
            sv, dv = s_raw[i], d_raw[i]
            if not sv or not dv:
                continue
            ss = src_to_dst.setdefault(sv, set())
            if len(ss) < max_degree:
                ss.add(dv)
            ds = dst_to_src.setdefault(dv, set())
            if len(ds) < max_degree:
                ds.add(sv)
        out[f"hop1_{src_col}_uniq_{dst_col}"] = np.array(
            [float(len(src_to_dst[sv])) if sv in src_to_dst else 0.0 for sv in s_raw], dtype=np.float32
        )
        out[f"hop1_{dst_col}_uniq_{src_col}"] = np.array(
            [float(len(dst_to_src[dv])) if dv in dst_to_src else 0.0 for dv in d_raw], dtype=np.float32
        )
    return pd.DataFrame(out, index=df.index)
