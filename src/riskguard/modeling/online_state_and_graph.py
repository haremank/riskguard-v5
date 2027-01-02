"""Online streaming velocity state store (Feldera-style parity) + bounded 1-hop entity graph features.

Eliminates training-serving skew on stateful rolling windows without deploying heavy Flink/GNN infra,
and avoids GNN neighbor explosion via bounded degree caps (`max_degree`).
"""
from __future__ import annotations

import bisect
import math
import pathlib
import sqlite3
import threading
from collections import OrderedDict, deque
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
    """Thread-safe bounded sliding window store with LRU entity eviction & out-of-order safety."""

    def __init__(
        self,
        *,
        max_events_per_entity: int = 2000,
        max_entities: int = 50_000,
    ) -> None:
        self._lock = threading.Lock()
        self._max_events = max_events_per_entity
        self._max_entities = max(1, max_entities)
        self._events: OrderedDict[str, deque[tuple[float, float]]] = OrderedDict()

    def observe(self, entity_key: str, ts_sec: float, amount: float) -> VelocitySnapshot:
        if not entity_key or not math.isfinite(ts_sec):
            return VelocitySnapshot(0, 0, 0, None, None)
        safe_amt = amount if math.isfinite(amount) else float("nan")
        with self._lock:
            dq = self._events.get(entity_key)
            if dq is None:
                if len(self._events) >= self._max_entities:
                    self._events.popitem(last=False)
                dq = deque(maxlen=self._max_events)
                self._events[entity_key] = dq
            else:
                self._events.move_to_end(entity_key)

            # Anchor window pruning on max(latest_seen, ts_sec) so late/out-of-order arrivals never wipe valid events.
            horizon_ts = max(ts_sec, dq[-1][0]) if dq else ts_sec
            while dq and dq[0][0] < horizon_ts - 604800.0:
                dq.popleft()
            if ts_sec < horizon_ts - 604800.0:
                return VelocitySnapshot(0, 0, 0, None, None)

            # Compute snapshot strictly against events at or before `ts_sec` (causal, non-negative delta).
            prior = [(t, a) for t, a in dq if t <= ts_sec and t >= ts_sec - 604800.0]
            c1 = sum(1 for t, _ in prior if t >= ts_sec - 3600.0)
            c24 = sum(1 for t, _ in prior if t >= ts_sec - 86400.0)
            c7 = len(prior)
            if prior:
                last_t, last_a = prior[-1]
                ts_last = max(0.0, ts_sec - last_t)
                diff = (amount - last_a) if (math.isfinite(amount) and math.isfinite(last_a)) else None
            else:
                ts_last, diff = None, None

            # Keep deque sorted by timestamp (O(1) fast path for in-order events).
            if not dq or ts_sec >= dq[-1][0]:
                dq.append((ts_sec, safe_amt))
            else:
                items = list(dq)
                times = [t for t, _ in items]
                idx = bisect.bisect_right(times, ts_sec)
                items.insert(idx, (ts_sec, safe_amt))
                dq.clear()
                dq.extend(items[-self._max_events:])
            return VelocitySnapshot(c1, c24, c7, ts_last, diff)

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)


class SqliteVelocityStore:
    """Durable restart-safe SQLite WAL backing for OnlineVelocityStore (atomic BEGIN IMMEDIATE)."""

    def __init__(
        self,
        db_path: str | pathlib.Path,
        *,
        max_events_per_entity: int = 2000,
    ) -> None:
        self._lock = threading.Lock()
        self._max_events = max(1, max_events_per_entity)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None, timeout=5.0)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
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
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                max_row = self._conn.execute(
                    "SELECT MAX(ts_sec) FROM entity_velocity_events WHERE entity_key = ?",
                    (entity_key,),
                ).fetchone()
                horizon_ts = max(ts_sec, float(max_row[0])) if (max_row and max_row[0] is not None) else ts_sec
                self._conn.execute(
                    "DELETE FROM entity_velocity_events WHERE entity_key = ? AND ts_sec < ?",
                    (entity_key, horizon_ts - 604800.0),
                )
                if ts_sec < horizon_ts - 604800.0:
                    self._conn.execute("COMMIT;")
                    return VelocitySnapshot(0, 0, 0, None, None)
                rows = self._conn.execute(
                    "SELECT ts_sec, amount FROM entity_velocity_events WHERE entity_key = ? AND ts_sec <= ? AND ts_sec >= ? ORDER BY ts_sec ASC",
                    (entity_key, ts_sec, ts_sec - 604800.0),
                ).fetchall()
                c1 = sum(1 for t, _ in rows if t >= ts_sec - 3600.0)
                c24 = sum(1 for t, _ in rows if t >= ts_sec - 86400.0)
                c7 = len(rows)
                if rows:
                    last_t, last_a = rows[-1]
                    ts_last = max(0.0, ts_sec - float(last_t))
                    diff = (amount - float(last_a)) if (last_a is not None and math.isfinite(amount)) else None
                else:
                    ts_last, diff = None, None
                safe_amt = amount if math.isfinite(amount) else None
                self._conn.execute(
                    "INSERT INTO entity_velocity_events (entity_key, ts_sec, amount) VALUES (?, ?, ?)",
                    (entity_key, float(ts_sec), safe_amt),
                )
                # Enforce per-entity cap matching InMemoryVelocityStore.
                self._conn.execute(
                    """
                    DELETE FROM entity_velocity_events
                    WHERE entity_key = ? AND rowid NOT IN (
                        SELECT rowid FROM entity_velocity_events
                        WHERE entity_key = ?
                        ORDER BY ts_sec DESC, rowid DESC
                        LIMIT ?
                    )
                    """,
                    (entity_key, entity_key, self._max_events),
                )
                self._conn.execute("COMMIT;")
                return VelocitySnapshot(c1, c24, c7, ts_last, diff)
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise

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
