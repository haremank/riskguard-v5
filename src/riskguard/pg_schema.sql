-- Production PostgreSQL 16+ Audit & Governance Schema for RiskGuard Enterprise Platform
-- Apply inside a dedicated database owned by the migration role; app runtime role should hold INSERT/SELECT only
-- on decisions, human_overrides, circuit_breaker_events, and limited UPDATE on outbox_events.

CREATE TABLE IF NOT EXISTS decisions (
    decision_id         TEXT PRIMARY KEY,
    idempotency_key     TEXT UNIQUE NOT NULL,
    request_month       INTEGER,
    features_json       JSONB NOT NULL,
    feature_sha256      TEXT NOT NULL,
    model_version       TEXT NOT NULL,
    rule_version        TEXT NOT NULL,
    policy_version      TEXT NOT NULL,
    prompt_version      TEXT,
    champion_score      DOUBLE PRECISION NOT NULL,
    champion_prob       DOUBLE PRECISION,
    challenger_prob     DOUBLE PRECISION,
    conformal_set       TEXT NOT NULL CHECK (conformal_set IN ('{0}', '{1}', '{0,1}', 'EMPTY')),
    action              TEXT NOT NULL CHECK (action IN ('approve', 'step_up_cap', 'manual_review', 'reject')),
    limit_multiplier    DOUBLE PRECISION NOT NULL CHECK (limit_multiplier BETWEEN 0.0 AND 1.0),
    effective_limit     DOUBLE PRECISION,
    appeal_eligibility  TEXT,
    priority_level      TEXT,
    hard_rule_hits_json JSONB,
    reason_codes_json   JSONB NOT NULL,
    kill_switch_mode    TEXT NOT NULL CHECK (kill_switch_mode IN ('normal', 'champion_only', 'rules_only')),
    latency_ms          DOUBLE PRECISION NOT NULL CHECK (latency_ms >= 0.0),
    trace_id            TEXT NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS agent_traces (
    span_id             TEXT PRIMARY KEY,
    trace_id            TEXT NOT NULL,
    decision_id         TEXT REFERENCES decisions(decision_id),
    agent_kind          TEXT NOT NULL CHECK (agent_kind IN ('case_triage', 'rule_proposer')),
    gen_ai_system       TEXT,
    gen_ai_model        TEXT,
    prompt_version      TEXT,
    execution_mode      TEXT NOT NULL DEFAULT 'live_llm' CHECK (execution_mode IN ('live_llm', 'deterministic_mock', 'kill_switch_disabled', 'fallback_deterministic', 'rule_miner')),
    prompt_tokens       INTEGER CHECK (prompt_tokens IS NULL OR prompt_tokens >= 0),
    completion_tokens   INTEGER CHECK (completion_tokens IS NULL OR completion_tokens >= 0),
    tool_calls_json     JSONB NOT NULL,
    aida_triggered      BOOLEAN NOT NULL DEFAULT FALSE,
    verifier_passed     BOOLEAN,
    verifier_errors     JSONB,
    output_json         JSONB NOT NULL CHECK ((output_json->>'needs_human_review')::boolean IS TRUE),
    fallback_used       BOOLEAN NOT NULL DEFAULT FALSE,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS rule_candidates (
    rule_id             TEXT PRIMARY KEY,
    rule_version        TEXT NOT NULL,
    expression_yaml     TEXT NOT NULL,
    expression_sha256   TEXT NOT NULL,
    source_month        INTEGER NOT NULL,
    sandbox_month       INTEGER NOT NULL,
    m6_delta_recall     DOUBLE PRECISION,
    m6_delta_fpr        DOUBLE PRECISION,
    m6_jaccard_max      DOUBLE PRECISION,
    status              TEXT NOT NULL CHECK (status IN ('pending_human_approval', 'approved', 'rejected')),
    decided_by          TEXT,
    decided_reason      TEXT,
    decided_at          TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS human_overrides (
    override_id         TEXT PRIMARY KEY,
    decision_id         TEXT NOT NULL REFERENCES decisions(decision_id),
    old_action          TEXT NOT NULL CHECK (old_action IN ('approve', 'step_up_cap', 'manual_review', 'reject')),
    new_action          TEXT NOT NULL CHECK (new_action IN ('approve', 'step_up_cap', 'manual_review', 'reject')),
    reviewer_id         TEXT NOT NULL,
    reason              TEXT NOT NULL,
    policy_rev          TEXT NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS circuit_breaker_events (
    event_id            TEXT PRIMARY KEY,
    tier                TEXT NOT NULL CHECK (tier IN ('p0_realtime_15m', 'p1_daily_24h', 'p2_monthly_mature_labels')),
    metric_name         TEXT NOT NULL,
    metric_value        DOUBLE PRECISION,
    threshold_value     DOUBLE PRECISION,
    previous_mode       TEXT NOT NULL,
    new_mode            TEXT NOT NULL,
    action_taken        TEXT NOT NULL,
    reason              TEXT NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS outbox_events (
    event_id            TEXT PRIMARY KEY,
    event_type          TEXT NOT NULL,
    aggregate_id        TEXT NOT NULL,
    payload_json        JSONB NOT NULL,
    delivery_status     TEXT NOT NULL DEFAULT 'pending' CHECK (delivery_status IN ('pending', 'delivered', 'failed')),
    attempts            INTEGER NOT NULL DEFAULT 0,
    last_error          TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_pg_decisions_created ON decisions(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_pg_traces_created ON agent_traces(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_pg_overrides_decision ON human_overrides(decision_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_pg_outbox_pending ON outbox_events(delivery_status, created_at ASC);

-- Immutability & Refusal Safety trigger function
CREATE OR REPLACE FUNCTION forbid_mutation() RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'IMMUTABLE_VIOLATION: % on % is forbidden', TG_OP, TG_TABLE_NAME;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_pg_decisions_immutable ON decisions;
CREATE TRIGGER trg_pg_decisions_immutable
BEFORE UPDATE OR DELETE ON decisions FOR EACH ROW EXECUTE FUNCTION forbid_mutation();

DROP TRIGGER IF EXISTS trg_pg_overrides_append_only ON human_overrides;
CREATE TRIGGER trg_pg_overrides_append_only
BEFORE UPDATE OR DELETE ON human_overrides FOR EACH ROW EXECUTE FUNCTION forbid_mutation();

CREATE OR REPLACE FUNCTION lock_decided_rule_candidate() RETURNS TRIGGER AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'REFUSAL_SAFETY_VIOLATION: rule_candidates cannot be deleted';
    END IF;
    IF OLD.status IN ('approved', 'rejected') THEN
        RAISE EXCEPTION 'RULE_IMMUTABLE_VIOLATION: decided rule (%) is permanently locked', OLD.status;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_pg_rule_decided_lock ON rule_candidates;
CREATE TRIGGER trg_pg_rule_decided_lock
BEFORE UPDATE OR DELETE ON rule_candidates FOR EACH ROW EXECUTE FUNCTION lock_decided_rule_candidate();
