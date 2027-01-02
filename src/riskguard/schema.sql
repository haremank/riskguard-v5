-- RiskGuard v7.1 immutable audit, delayed-outcome feedback & governance schema
-- Always open connections with: PRAGMA foreign_keys = ON; PRAGMA journal_mode = WAL; PRAGMA busy_timeout = 5000;

CREATE TABLE IF NOT EXISTS decisions (
    decision_id        TEXT PRIMARY KEY,
    idempotency_key    TEXT UNIQUE NOT NULL,
    request_month      INTEGER,
    features_json      TEXT NOT NULL CHECK (json_valid(features_json)),
    feature_sha256     TEXT NOT NULL,
    model_version      TEXT NOT NULL,
    rule_version       TEXT NOT NULL,
    policy_version     TEXT NOT NULL,
    prompt_version     TEXT,
    champion_score     REAL NOT NULL,
    challenger_prob    REAL,
    conformal_set      TEXT NOT NULL CHECK (conformal_set IN ('{0}', '{1}', '{0,1}', 'EMPTY')),
    action             TEXT NOT NULL CHECK (action IN ('approve', 'step_up_cap', 'manual_review', 'reject')),
    limit_multiplier   REAL NOT NULL CHECK (limit_multiplier BETWEEN 0.0 AND 1.0),
    reason_codes_json  TEXT NOT NULL CHECK (json_valid(reason_codes_json)),
    kill_switch_mode   TEXT NOT NULL CHECK (kill_switch_mode IN ('normal', 'champion_only', 'rules_only')),
    latency_ms         REAL NOT NULL CHECK (latency_ms >= 0.0),
    trace_id           TEXT NOT NULL,
    appeal_eligibility TEXT,
    effective_limit    REAL,
    priority_level     TEXT,
    hard_rule_hits_json TEXT CHECK (hard_rule_hits_json IS NULL OR json_valid(hard_rule_hits_json)),
    shadow_rule_hits_json TEXT CHECK (shadow_rule_hits_json IS NULL OR json_valid(shadow_rule_hits_json)),
    champion_prob      REAL,
    amount_proxy       REAL,
    created_at         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_traces (
    span_id            TEXT PRIMARY KEY,
    trace_id           TEXT NOT NULL,
    decision_id        TEXT REFERENCES decisions(decision_id),
    agent_kind         TEXT NOT NULL CHECK (agent_kind IN ('case_triage', 'rule_proposer')),
    gen_ai_system      TEXT,
    gen_ai_model       TEXT,
    prompt_version     TEXT,
    execution_mode     TEXT NOT NULL DEFAULT 'live_llm' CHECK (execution_mode IN ('live_llm', 'deterministic_mock', 'kill_switch_disabled', 'fallback_deterministic', 'rule_miner')),
    prompt_tokens      INTEGER CHECK (prompt_tokens IS NULL OR prompt_tokens >= 0),
    completion_tokens  INTEGER CHECK (completion_tokens IS NULL OR completion_tokens >= 0),
    tool_calls_json    TEXT NOT NULL CHECK (json_valid(tool_calls_json)),
    aida_triggered     INTEGER NOT NULL DEFAULT 0 CHECK (aida_triggered IN (0, 1)),
    verifier_passed    INTEGER CHECK (verifier_passed IS NULL OR verifier_passed IN (0, 1)),
    verifier_errors    TEXT CHECK (verifier_errors IS NULL OR json_valid(verifier_errors)),
    output_json        TEXT NOT NULL CHECK (
        json_valid(output_json)
        AND json_extract(output_json, '$.needs_human_review') = 1
    ),
    fallback_used      INTEGER NOT NULL DEFAULT 0 CHECK (fallback_used IN (0, 1)),
    created_at         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rule_candidates (
    rule_id            TEXT PRIMARY KEY,
    rule_version       TEXT NOT NULL,
    expression_yaml    TEXT NOT NULL,
    expression_sha256  TEXT NOT NULL,
    source_month       INTEGER NOT NULL,
    sandbox_month      INTEGER NOT NULL,
    m6_delta_recall    REAL,
    m6_delta_fpr       REAL,
    m6_jaccard_max     REAL,
    status             TEXT NOT NULL CHECK (status IN ('pending_human_approval', 'approved', 'rejected')),
    decided_by         TEXT,
    decided_reason     TEXT,
    decided_at         TEXT
);

CREATE TABLE IF NOT EXISTS human_overrides (
    override_id        TEXT PRIMARY KEY,
    decision_id        TEXT NOT NULL REFERENCES decisions(decision_id),
    old_action         TEXT NOT NULL CHECK (old_action IN ('approve', 'step_up_cap', 'manual_review', 'reject')),
    new_action         TEXT NOT NULL CHECK (new_action IN ('approve', 'step_up_cap', 'manual_review', 'reject')),
    reviewer_id        TEXT NOT NULL,
    reason_code        TEXT NOT NULL DEFAULT 'OTHER_LEGACY',
    reason             TEXT NOT NULL,
    pending_second_approval INTEGER NOT NULL DEFAULT 0 CHECK (pending_second_approval IN (0, 1)),
    policy_rev         TEXT NOT NULL,
    created_at         TEXT NOT NULL
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_decisions_month_action ON decisions(request_month, action);
CREATE INDEX IF NOT EXISTS idx_decisions_created_at ON decisions(created_at);
CREATE INDEX IF NOT EXISTS idx_agent_traces_decision ON agent_traces(decision_id);
CREATE INDEX IF NOT EXISTS idx_agent_traces_created_at ON agent_traces(created_at);
CREATE INDEX IF NOT EXISTS idx_overrides_decision ON human_overrides(decision_id);

-- 7 Physical Governance Triggers
-- 1-2) decisions: strictly immutable audit envelope
CREATE TRIGGER IF NOT EXISTS trg_decisions_immutable_upd
BEFORE UPDATE ON decisions
BEGIN
    SELECT RAISE(ABORT, 'IMMUTABLE_VIOLATION: decisions cannot be updated');
END;

CREATE TRIGGER IF NOT EXISTS trg_decisions_immutable_del
BEFORE DELETE ON decisions
BEGIN
    SELECT RAISE(ABORT, 'IMMUTABLE_VIOLATION: decisions cannot be deleted');
END;

-- 3-4) human_overrides: strictly append-only (CHAP protocol)
CREATE TRIGGER IF NOT EXISTS trg_overrides_append_only_upd
BEFORE UPDATE ON human_overrides
BEGIN
    SELECT RAISE(ABORT, 'APPEND_ONLY_VIOLATION: human_overrides cannot be updated');
END;

CREATE TRIGGER IF NOT EXISTS trg_overrides_append_only_del
BEFORE DELETE ON human_overrides
BEGIN
    SELECT RAISE(ABORT, 'APPEND_ONLY_VIOLATION: human_overrides cannot be deleted');
END;

-- agent_traces: strictly immutable audit ledger
CREATE TRIGGER IF NOT EXISTS trg_agent_traces_immutable_upd
BEFORE UPDATE ON agent_traces
BEGIN
    SELECT RAISE(ABORT, 'IMMUTABLE_VIOLATION: agent_traces cannot be updated');
END;

CREATE TRIGGER IF NOT EXISTS trg_agent_traces_immutable_del
BEFORE DELETE ON agent_traces
BEGIN
    SELECT RAISE(ABORT, 'IMMUTABLE_VIOLATION: agent_traces cannot be deleted');
END;

-- 5-8) rule_candidates: Refusal Safety + approved immutability hard lock (F-03)
CREATE TRIGGER IF NOT EXISTS trg_rule_refusal_no_revive
BEFORE UPDATE ON rule_candidates
WHEN OLD.status = 'rejected'
BEGIN
    SELECT RAISE(ABORT, 'REFUSAL_SAFETY_VIOLATION: rejected rule is permanently locked');
END;

CREATE TRIGGER IF NOT EXISTS trg_rule_approved_immutable
BEFORE UPDATE ON rule_candidates
WHEN OLD.status = 'approved'
BEGIN
    SELECT RAISE(ABORT, 'RULE_IMMUTABLE_VIOLATION: approved rule is locked; create a new version instead');
END;

-- Governance & integration append-only event tables (F-03, F-04, enterprise outbox)
CREATE TABLE IF NOT EXISTS circuit_breaker_events (
    event_id           TEXT PRIMARY KEY,
    tier               TEXT NOT NULL CHECK (tier IN ('p0_realtime_15m', 'p1_daily_24h', 'p2_monthly_mature_labels')),
    metric_name        TEXT NOT NULL,
    metric_value       REAL,
    threshold_value    REAL,
    previous_mode      TEXT NOT NULL,
    new_mode           TEXT NOT NULL,
    action_taken       TEXT NOT NULL,
    reason             TEXT NOT NULL,
    created_at         TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS trg_cb_events_immutable_upd
BEFORE UPDATE ON circuit_breaker_events
BEGIN
    SELECT RAISE(ABORT, 'IMMUTABLE_VIOLATION: circuit_breaker_events cannot be updated');
END;

CREATE TRIGGER IF NOT EXISTS trg_cb_events_immutable_del
BEFORE DELETE ON circuit_breaker_events
BEGIN
    SELECT RAISE(ABORT, 'IMMUTABLE_VIOLATION: circuit_breaker_events cannot be deleted');
END;

CREATE TABLE IF NOT EXISTS outbox_events (
    event_id           TEXT PRIMARY KEY,
    event_type         TEXT NOT NULL,
    aggregate_id       TEXT NOT NULL,
    payload_json       TEXT NOT NULL CHECK (json_valid(payload_json)),
    delivery_status    TEXT NOT NULL DEFAULT 'pending' CHECK (delivery_status IN ('pending', 'in_progress', 'delivered', 'failed', 'dead_letter')),
    attempts           INTEGER NOT NULL DEFAULT 0,
    next_retry_at      TEXT,
    lease_expires_at   REAL,
    last_error         TEXT,
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS trg_rule_refusal_no_delete
BEFORE DELETE ON rule_candidates
BEGIN
    SELECT RAISE(ABORT, 'REFUSAL_SAFETY_VIOLATION: rule_candidates cannot be deleted');
END;

CREATE TRIGGER IF NOT EXISTS trg_rule_refusal_no_reinsert
BEFORE INSERT ON rule_candidates
WHEN EXISTS (
    SELECT 1 FROM rule_candidates
    WHERE expression_sha256 = NEW.expression_sha256 AND status = 'rejected'
)
BEGIN
    SELECT RAISE(ABORT, 'REFUSAL_SAFETY_VIOLATION: identical rejected rule expression blocked');
END;

-- v2.2 Hardening tables: revoked JWT jti blacklist, single-use approval nonces, async triage jobs with lease
CREATE TABLE IF NOT EXISTS revoked_jtis (
    jti                TEXT PRIMARY KEY,
    exp_ts             REAL NOT NULL,
    reason             TEXT NOT NULL,
    revoked_at         REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS approval_nonces (
    nonce              TEXT PRIMARY KEY,
    rule_id            TEXT NOT NULL,
    actor_sub          TEXT NOT NULL,
    used_at            TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS triage_jobs (
    job_id             TEXT PRIMARY KEY,
    idempotency_key    TEXT UNIQUE NOT NULL,
    decision_id        TEXT NOT NULL REFERENCES decisions(decision_id),
    policy_version     TEXT NOT NULL,
    input_hash         TEXT NOT NULL,
    status             TEXT NOT NULL CHECK (status IN ('PENDING', 'RUNNING', 'COMPLETED', 'FAILED', 'UNKNOWN', 'DEAD_LETTER')),
    lease_expires_at   REAL,
    attempts           INTEGER NOT NULL DEFAULT 0,
    last_error         TEXT,
    result_json        TEXT,
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_triage_jobs_status_lease ON triage_jobs(status, lease_expires_at);

-- Case review soft-lock table (keeps `decisions` strictly immutable!)
CREATE TABLE IF NOT EXISTS case_claims (
    decision_id        TEXT PRIMARY KEY REFERENCES decisions(decision_id),
    claimed_by         TEXT NOT NULL,
    lease_expires_at   REAL NOT NULL,
    claimed_at         TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_case_claims_lease ON case_claims(lease_expires_at);

-- v7.1 C-tier pilot loop: delayed outcome feedback (chargeback/default) + persisted kill-switch state
CREATE TABLE IF NOT EXISTS outcomes (
    outcome_id         TEXT PRIMARY KEY,
    decision_id        TEXT UNIQUE NOT NULL REFERENCES decisions(decision_id),
    true_label         INTEGER NOT NULL CHECK (true_label IN (0, 1)),
    loss_amount        REAL NOT NULL DEFAULT 0.0 CHECK (loss_amount >= 0.0),
    label_source       TEXT NOT NULL,
    observed_at        TEXT NOT NULL,
    matured_at         TEXT NOT NULL,
    created_at         TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_outcomes_matured ON outcomes(matured_at);

CREATE TRIGGER IF NOT EXISTS trg_outcomes_immutable_upd
BEFORE UPDATE ON outcomes
BEGIN
    SELECT RAISE(ABORT, 'IMMUTABLE_VIOLATION: outcomes cannot be updated');
END;

CREATE TRIGGER IF NOT EXISTS trg_outcomes_immutable_del
BEFORE DELETE ON outcomes
BEGIN
    SELECT RAISE(ABORT, 'IMMUTABLE_VIOLATION: outcomes cannot be deleted');
END;

CREATE TABLE IF NOT EXISTS gateway_runtime_state (
    state_key          TEXT PRIMARY KEY,
    state_value        TEXT NOT NULL,
    updated_at         TEXT NOT NULL
);

-- v7.2 Append-only event-sourced outcome ledger (supports chargebacks, representment wins, reversals & partial recoveries)
CREATE TABLE IF NOT EXISTS outcome_events (
    event_id              TEXT PRIMARY KEY,
    event_idempotency_key TEXT UNIQUE NOT NULL,
    decision_id           TEXT NOT NULL REFERENCES decisions(decision_id),
    event_type            TEXT NOT NULL CHECK (event_type IN (
        'chargeback_filed', 'representment_won', 'chargeback_reversed', 'partial_recovery', 'analyst_relabel', 'matured_clean'
    )),
    label_state           INTEGER NOT NULL CHECK (label_state IN (0, 1)),
    delta_loss_amount     REAL NOT NULL,
    effective_at          TEXT NOT NULL,
    label_source          TEXT NOT NULL,
    created_at            TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_outcome_events_decision_eff ON outcome_events(decision_id, effective_at);

CREATE TRIGGER IF NOT EXISTS trg_outcome_events_immutable_upd
BEFORE UPDATE ON outcome_events
BEGIN
    SELECT RAISE(ABORT, 'IMMUTABLE_VIOLATION: outcome_events cannot be updated');
END;

CREATE TRIGGER IF NOT EXISTS trg_outcome_events_immutable_del
BEFORE DELETE ON outcome_events
BEGIN
    SELECT RAISE(ABORT, 'IMMUTABLE_VIOLATION: outcome_events cannot be deleted');
END;
