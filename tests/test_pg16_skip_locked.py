"""PostgreSQL 16 `FOR UPDATE SKIP LOCKED` 8-worker zero-duplicate claim test.

Skips cleanly in local/SQLite-only environments when `RISKGUARD_PG_DSN` is unset.
Runs live against `postgres:16-alpine` in `.github/workflows/ci-pg16-concurrency.yml`.
"""
from __future__ import annotations

import os
import threading
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest

PG_DSN = os.environ.get("RISKGUARD_PG_DSN", "").strip()


@pytest.mark.skipif(not PG_DSN, reason="RISKGUARD_PG_DSN not configured (runs in ci-pg16-concurrency.yml)")
def test_pg16_skip_locked_8_workers_40_jobs_zero_duplicates() -> None:
    psycopg = pytest.importorskip("psycopg")
    table = f"triage_jobs_ci_{uuid.uuid4().hex[:10]}"
    n_jobs = 40
    n_workers = 8

    with psycopg.connect(PG_DSN, autocommit=True) as conn:
        conn.execute(
            f"""
            CREATE TABLE {table} (
                job_id TEXT PRIMARY KEY,
                status TEXT NOT NULL DEFAULT 'PENDING',
                worker_id TEXT,
                attempts INT NOT NULL DEFAULT 0,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )
        with conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {table} (job_id, status) VALUES (%s, 'PENDING')",
                [(f"job-{i:03d}",) for i in range(n_jobs)],
            )

    barrier = threading.Barrier(n_workers)

    def worker(worker_idx: int) -> list[str]:
        claimed: list[str] = []
        wid = f"worker-{worker_idx}"
        with psycopg.connect(PG_DSN, autocommit=False) as conn:
            barrier.wait(timeout=15)
            while True:
                with conn.cursor() as cur:
                    cur.execute(
                        f"""
                        WITH next_job AS (
                            SELECT job_id
                            FROM {table}
                            WHERE status = 'PENDING'
                            ORDER BY job_id
                            FOR UPDATE SKIP LOCKED
                            LIMIT 1
                        )
                        UPDATE {table} AS t
                        SET status = 'RUNNING', worker_id = %s, attempts = t.attempts + 1
                        FROM next_job
                        WHERE t.job_id = next_job.job_id
                        RETURNING t.job_id
                        """,
                        (wid,),
                    )
                    row = cur.fetchone()
                conn.commit()
                if row is None:
                    break
                claimed.append(str(row[0]))
        return claimed

    try:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            worker_lists = list(pool.map(worker, range(n_workers)))

        all_claimed = [jid for lst in worker_lists for jid in lst]
        counts = Counter(all_claimed)
        assert len(all_claimed) == n_jobs, f"Expected {n_jobs} claims, got {len(all_claimed)}"
        assert len(counts) == n_jobs, f"Duplicate or missing job IDs: {counts}"
        assert all(v == 1 for v in counts.values()), "Found job claimed more than once"

        with psycopg.connect(PG_DSN, autocommit=True) as conn:
            rem = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE status <> 'RUNNING' OR attempts <> 1").fetchone()
            assert rem is not None and rem[0] == 0
    finally:
        with psycopg.connect(PG_DSN, autocommit=True) as conn:
            conn.execute(f"DROP TABLE IF EXISTS {table}")
