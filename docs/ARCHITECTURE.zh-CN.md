# ARCHITECTURE.zh-CN.md — RiskGuard（`v7.2.0` 中文架构说明）

[English Architecture](ARCHITECTURE.md)

标签：`[DET]` 确定性纯代码 ｜ `[ML]` 统计/树模型 ｜ `[LLM]` 有界受控模型 ｜ `[HITL]` 强制人工门

- **核心引擎（Core）**：`src/riskguard/{data,gateway,modeling,governance}/` —— 通用数据契约与哈希链盲测锁、`GoRules ZenEngine` 与 `decision_core.py` 语义完全对齐、`Dollar-CRC` / 右删失 `Delayed-ACI`、`raw_ess_ratio < 5%` 硬降级、`outcome_events` 事件溯源账本、`Shadow P&L`（含 95% Bootstrap CI 与现网策略对比）、`riskguard demo`（含 `demo_scored.csv` + `demo_report.html`）。
- **可选参考扩展模块（零副作用、非主核心）**：`domains/{origination,collections,content_safety}/`、`agents/kairos_sandbox.py`、`modeling/online_state_and_graph.py`。
- **存储边界声明**：当前运行时网关使用 **SQLite WAL**（物理触发器锁死 `decisions` / `human_overrides` / `outcomes` / `outcome_events` / `rule_candidates`）；`src/riskguard/pg_schema.sql` 为 **PostgreSQL 16 生产 Schema 蓝图**，尚未替换 `api.py` 的 SQLite 数据访问层。
