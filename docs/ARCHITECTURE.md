# ARCHITECTURE.md — RiskGuard (`v7.1.1`)

标签：`[DET]` 确定性纯代码 ｜ `[ML]` 统计/树模型 ｜ `[LLM]` 有界受控模型 ｜ `[HITL]` 强制人工门

```mermaid
flowchart TB
    subgraph L1["层 1：数据契约与 5 段零泄露切分 [DET]"]
        D1["BAF Base.parquet (100万行)"] --> D2["verify_baf_schema.py + Pandera\n(3项哨兵变异自测 + 断言 M5 n1>=500)"]
        D2 --> D3["sql/baf_cohort_audit.sql\n(单文件 3-CTE DuckDB)"]
        D2 --> D4["M0-3 训 | M4 校 | M5 CP/归因 | M6 选规则 | M7 单次盲测"]
    end

    subgraph L2["层 2：双模建模、Mondrian 共形与漂移评估 [ML]+[DET]"]
        D4 --> M1["Champion: 无类权重 optbinning PDO LR\nChallenger: 实证单调 LGBM + M4 Platt + TreeSHAP"]
        M1 --> M2["M5 Mondrian CP (q0,q1) vs Marginal\n({0,1} 与 EMPTY 互斥 + 防御兜底)"]
        M1 --> M3["M6 统一三阈值 (τ_rej/τ_rev/τ_step)\n4档漏斗 · 3×3摩擦矩阵 · Label-Lag · CBPE · FPR_Ratio"]
        M1 --> M4["shared_features.py 唯一纯函数 + feature_sha256"]
    end

    subgraph L3["层 3：在线低延迟网关与 SQLite 硬锁审计 [DET]+[ML]"]
        REQ["请求 + idempotency_key"] --> G1["1. 硬规则快筛 + Kill Switch [DET]"]
        G1 --> G2["2. 共享特征内核 + Champion/Shadow [ML]"]
        G2 --> G3["3. 6 级唯一优先级决策核 decision_core.py [DET]"]
        G3 --> DB["SQLite WAL + FK=ON + 7 条硬锁触发器\ndecisions(含 features_json) · agent_traces(span_id) · human_overrides · rule_candidates"]
        G3 --> RP["replay_cli.py 幂等 replay/diff + Parity < 1e-6"]
    end

    subgraph L4["层 4：双环只读 Agent + 三边界授权 [LLM]+[DET]+[HITL]"]
        G3 -- "仅非 approve 入队\n(低危 0 成本快关)" --> A1["单案环 Within-Case\n4只读工具 + 静态条款 YAML\n+ 非对称 AIDA counter_evidence_check"]
        A1 --> V1["Harness 边界: verifier.py [DET]\nJSON Schema + 数值/引用 + Fail-Closed"]
        V1 --> H1["Workflow 边界: 工单草案 [HITL]\n(DB CHECK 强制 needs_human_review=1)"]
        H1 --> OVR["CHAP human_overrides (Append-Only 触发器)"]

        M2 -- "M5 FN 样本" --> A2["跨案环 Across-Case\n浅层树归因 → 候选规则草案"]
        A2 --> SBOX["M6 沙箱回测 [DET]"]
        SBOX --> H2["Workflow 边界: pending_human_approval\n(Refusal Safety: rejected 永久禁活/禁重插)"]
    end

    subgraph L5["层 5：治理交付 [DET]"]
        V1 --> E1["合并 20 案评测 (10×3 pass^3 + 20 E3 + 10 红队)"]
        DB & M3 & E1 --> MC["model_card.json (SR 26-2 / SR 11-7 + NIST AI RMF 1.0)"]
        MC --> MEMO["1 页 Risk Committee Launch Memo"]
    end
```

## 唯一 6 级决策优先级链（`decision_core.py`）
- **P0**：前置硬规则命中 → `reject`（`limit_multiplier=0.0`，`HARD_REJECT_NO_APPEAL`，禁人工越权覆写）；已启用软/复核升级规则（如 `RC_RULE_DEVICE_MULTI_EMAIL`）按 `DENY_OVERRIDES` 抬升至 `manual_review`（可申诉）
- **P1**：`conformal_set == 'EMPTY'` → `manual_review`（`RC_CONFORMAL_EMPTY_SET`，防御性兜底）
- **P2**：`p >= τ_rej`（`normal` 模式；`champion_only` 使用独立校准的 `champion_tau_*` / `champion_q*`）→ `reject`（`limit_multiplier=0.0`）
- **P3**：`τ_rev <= p < τ_rej` → `manual_review`（`policy-m6-v2` 已扣除软规则预留量，合并总队列严格 `<= K=2%`）
- **P4**：`τ_step <= p < τ_rev` → `step_up_cap`（`policy-m6-v2` 设为 `cp_gray_zone_triggers_step_up=false`，避免 `{0,1}` 遮蔽 `tau_step`；灰区集合仍作为 `RC_CONFORMAL_GRAY_ZONE` 标签留痕）
- **P5**：其余 → `approve`（`limit_multiplier=1.0`，0 LLM 调用）

## 企业级集成与开源底座（Core Engine vs Optional Reference Modules）
- **同步决策主链路（0-LLM）**：上游开户/支付网关 → `POST /v1/risk/evaluate`（及复用同一套 JWT 吊销/CSRF/审计管线的 `POST /v1/manifest/evaluate`）→ `Idempotency-Key` 幂等重放、`409` 冲突、`gorules/zen` MIT 引擎与 `decision_core.py` 语义对齐（`shadow`/`canary`/`expires_at`/拓扑 `depends_on`）。
- **异步副链路（Agent + 延迟标签回流 + 出站事件）**：`POST /v1/risk/outcomes`（不可变延迟拒付/违约标签）、`gateway_runtime_state`（持久化可复位 Kill Switch，`POST /v1/platform/kill-switch/reset`）、`POST /v1/platform/outbox/dispatch` Webhook、`riskguard demo` 零数据体验与 `riskguard shadow-pnl` 财务回放器。
- **可选参考扩展模块（零副作用、非核心主链路）**：`domains/{origination,collections,content_safety}/`、`agents/kairos_sandbox.py`、`modeling/online_state_and_graph.py`。
- **存储边界说明**：当前运行时网关基于 **SQLite WAL**；`pg_schema.sql` 为 **PostgreSQL 16 生产 Schema 蓝图**（`ci-pg16-concurrency.yml` 独立验证 `SKIP LOCKED`），尚未替换 `api.py` 的 SQLite 数据访问层。

## 三边界授权审计（Model / Harness / Workflow）
1. **Model**：只读工具集、无审批/改库/上线接口、强制 JSON Schema。
2. **Harness**：`verifier.py` Fail-Closed 校验 + `pass^3` 一致性 + OTel GenAI `gen_ai.*` 字段落盘。
3. **Workflow**：SQLite CHECK 强锁 `needs_human_review=1`；7 条触发器锁死 `decisions` 不可变、`human_overrides` 真 Append-Only、`rejected` 规则永久禁活与同 `expression_sha256` 禁重插。
