# ADR-003: SQLite WAL Short Transactions, Lease Recovery, and Migration Threshold

- **Status**: Accepted
- **Context**: In a single-host prototype, holding `BEGIN IMMEDIATE` across external LLM HTTP calls stalls all concurrent writers, and a crashed worker can strand `triage_jobs` in `RUNNING` forever.
- **Decision**: Every `BEGIN IMMEDIATE` block is bounded to `<10ms` pure state transitions (never wrapping HTTP I/O). Reads use physically read-only URI connections (`mode=ro` + `PRAGMA query_only=ON`). Jobs carry `lease_expires_at` with an idempotent reaper (`RUNNING -> UNKNOWN`).
- **Migration Threshold**: Beyond `~50` write QPS or multi-node deployment, migrate `triage_jobs` to PostgreSQL with `SELECT ... FOR UPDATE SKIP LOCKED` (optional schema already lives in `src/riskguard/pg_schema.sql`).
