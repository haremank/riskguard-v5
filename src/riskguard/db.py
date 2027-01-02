"""SQLite audit database connection factory with mandatory governance PRAGMAs and read-only URI helper."""
from __future__ import annotations

import contextlib
import pathlib
import sqlite3
from collections.abc import Iterator

SCHEMA_PATH = pathlib.Path(__file__).with_name("schema.sql")


def connect_audit_db(
    db_path: str | pathlib.Path, *, init_schema: bool = True, check_same_thread: bool = True
) -> sqlite3.Connection:
    """Open an audit SQLite connection enforcing foreign_keys, WAL, and busy_timeout."""
    path_str = str(db_path)
    if path_str != ":memory:":
        pathlib.Path(path_str).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path_str, isolation_level=None, check_same_thread=check_same_thread)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    if path_str != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = FULL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    if init_schema:
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        # Idempotent forward migrations for pre-existing local SQLite audit DBs.
        trace_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(agent_traces);").fetchall()}
        if "prompt_version" not in trace_cols:
            conn.execute("ALTER TABLE agent_traces ADD COLUMN prompt_version TEXT;")
        if "execution_mode" not in trace_cols:
            conn.execute("ALTER TABLE agent_traces ADD COLUMN execution_mode TEXT NOT NULL DEFAULT 'live_llm';")
        dec_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(decisions);").fetchall()}
        for col, ddl in (
            ("appeal_eligibility", "TEXT"),
            ("effective_limit", "REAL"),
            ("priority_level", "TEXT"),
            ("hard_rule_hits_json", "TEXT"),
            ("shadow_rule_hits_json", "TEXT"),
            ("champion_prob", "REAL"),
            ("amount_proxy", "REAL"),
        ):
            if col not in dec_cols:
                conn.execute(f"ALTER TABLE decisions ADD COLUMN {col} {ddl};")
        ovr_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(human_overrides);").fetchall()}
        if "reason_code" not in ovr_cols:
            conn.execute("ALTER TABLE human_overrides ADD COLUMN reason_code TEXT NOT NULL DEFAULT 'OTHER_LEGACY';")
        if "pending_second_approval" not in ovr_cols:
            conn.execute(
                "ALTER TABLE human_overrides ADD COLUMN pending_second_approval INTEGER NOT NULL DEFAULT 0;"
            )
        outbox_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(outbox_events);").fetchall()}
        if "next_retry_at" not in outbox_cols:
            conn.execute("ALTER TABLE outbox_events ADD COLUMN next_retry_at TEXT;")
        if "lease_expires_at" not in outbox_cols:
            conn.execute("ALTER TABLE outbox_events ADD COLUMN lease_expires_at REAL;")
        # Re-assert foreign_keys after executescript for safety across SQLite builds.
        conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def connect_readonly_db(db_path: str | pathlib.Path, *, check_same_thread: bool = True) -> sqlite3.Connection:
    """Open a physically read-only SQLite connection (URI mode=ro + query_only=ON + busy_timeout).

    Note: Caller must ensure the WAL DB file was initialized first via connect_audit_db().
    """
    p = pathlib.Path(db_path).resolve()
    uri = f"{p.as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, isolation_level=None, check_same_thread=check_same_thread)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


@contextlib.contextmanager
def immediate_tx(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Short atomic BEGIN IMMEDIATE transaction (<10ms state transitions ONLY; never hold across network I/O)."""
    conn.execute("BEGIN IMMEDIATE;")
    try:
        yield conn
        conn.execute("COMMIT;")
    except BaseException:
        with contextlib.suppress(sqlite3.Error):
            conn.execute("ROLLBACK;")
        raise
