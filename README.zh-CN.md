# RiskGuard（`v7.2.1` 中文版）

**开源共形敞口控制与零泄露风控治理底座** —— 面向反欺诈、信用评分与持牌机构模型风险管理（`SR 26-2` / `NIST AI RMF 1.0`）。

[![RiskGuard CI](https://github.com/haremank/riskguard-v5/actions/workflows/ci.yml/badge.svg)](https://github.com/haremank/riskguard-v5/actions/workflows/ci.yml) [![PG16 Concurrency](https://github.com/haremank/riskguard-v5/actions/workflows/ci-pg16-concurrency.yml/badge.svg)](https://github.com/haremank/riskguard-v5/actions/workflows/ci-pg16-concurrency.yml)

[English README](README.md) · [在线可视化解读页](https://haremank.github.io/riskguard-v5/) · [静态合成 Demo](docs/demo_report.html) · [作品集速览](docs/PORTFOLIO_EXEC_SUMMARY.md) · [架构说明](docs/ARCHITECTURE.zh-CN.md) · [ECOA/LDA 备忘录](docs/ECOA_LDA_MEMO.md) · [案例长文](docs/CASE_STUDY_WHY_WE_CUT_LLMS.md) · [失败案例库](docs/FAILURE_GALLERY.md) · [25 行接入示例](examples/custom_model_wrap.py) · [CLI 手册](docs/USAGE_AND_CLI_GUIDE.md) · [MIT 协议](LICENSE)

---

## 60 秒零数据一键体验

```bash
git clone https://github.com/haremank/riskguard-v5.git
cd riskguard-v5
uv venv --python 3.12 .venv
.venv/bin/pip install -e ".[demo,dev]"   # Windows: .venv\Scripts\pip install -e ".[demo,dev]"

# 自动生成脱敏合成流 -> 零泄露切分 -> Mondrian CP -> Dollar-CRC/Delayed-ACI -> Zen 一致性 -> demo_scored.csv + demo_report.html
riskguard demo --out-dir ./demo_out

# 对 demo_scored.csv 输出带 95% Bootstrap CI 与现网策略对比的 Shadow P&L 财务回放报告
riskguard shadow-pnl --data ./demo_out/demo_scored.csv --baseline-action-col incumbent_action --amount-col amount --out-dir ./pnl_out
```

---

## 突出点与竞品定位（诚实对比）

- **GoRules Zen / Marble / Osprey**：强在规则可视化与实时流式速度聚合，但不自带零泄露盲测锁、校准概率或金额预算共形风险控制。
- **Stripe Radar / Sardine / Alloy**：强在跨商户联盟黑名单、设备指纹、KYC 连接器与托管 SLA，缺白盒可控与私有化审计灵活性。
- **MAPIE / NannyML / Evidently**：专注离线共形分位或事后漂移监测，不覆盖金融拒付的右删失延迟反馈和 `DENY_OVERRIDES` 决策网关。
- **RiskGuard (`v7.2.1`)**：补上模型和生产治理之间最关键的那一层——**哈希链防偷看锁 + 右删失金额预算控制（`Dollar-CRC` / `Delayed-ACI`）+ 0-LLM 亚毫秒确定性内核 + `outcome_events` 事件溯源账本 + 公开负结果纪律**。

> **何时不该选 RiskGuard**：小团队且急需开箱即用设备指纹、联防黑名单和拒付包赔时，直接采购 `Stripe Radar / Sardine / Alloy` 总成本更低。

---

## `v7.2.1` 架构与真实基准

```mermaid
flowchart LR
    REQ["请求 + Idempotency-Key"] --> GW["FastAPI 网关 (0-LLM, P99=24.8ms)"]
    GW --> RULES["GoRules ZenEngine == decision_core"]
    GW --> MOD["校准模型 / ManifestPredictor"]
    MOD --> CP["Mondrian CP / Dollar-CRC / Delayed-ACI"]
    CP --> DB["SQLite WAL (PG16 并发 CI 已绿)"]
    CP -->|"仅人审"| GZ["灰区调查 + Fail-Closed Verifier"]
    DB --> PNL["分层 Bootstrap Shadow P&L & SR 26-2"]
```

![M7 模型对比](docs/assets/fig1_m7_model_comparison.png)
![Mondrian vs Marginal 共形覆盖率](docs/assets/fig2_mondrian_vs_marginal.png)
![M7 开户漏斗与摩擦敏感性](docs/assets/fig3_m7_funnel_and_friction.png)
![M7 公平性与漂移监控](docs/assets/fig4_fairness_and_drift.png)

1. **规则引擎双路径彻底对齐**：[zen_rules.py](src/riskguard/gateway/zen_rules.py) 与 [decision_core.py](src/riskguard/gateway/decision_core.py) 共享拓扑排序、`expires_at` TTL（非法 TTL Fail-Closed）、`canary` 路由键缺失 Fail-Closed 与 `shadow` 隔离；差分测试逐笔校验 0 不一致。
2. **诚实口径防自嗨**：`Dollar-CRC` 默认 `min_positives=50`，自动标注 `UNDERPOWERED` / `DEGENERATE_ALL_REJECT`（杜绝 `0%` 放行还标 `budget_satisfied=true`）；`WeightedMondrianCP` 暴露 `raw_ess_warning`（`M7` 原始 `ESS=0.0148`）。
3. **企业试点闭环**：`riskguard serve --artifact-manifest` 真接线走 `decision_core.decide_single()`；`configs/rules_active.json` 指针统一生效；新增 `POST /v1/risk/outcomes` 不可变延迟标签回流表、`gateway_runtime_state` 持久化熔断态与 `riskguard shadow-pnl` 财务回放器。
4. **实盘结果（零偷看、含局限）**：
   - **BAF `M7`（`96,843`）**：Challenger `ROC=0.8897 / PR=0.2020`，进程内纯评分 `p50=0.31ms`，FastAPI+SQLite 端到端 `p50=12.88ms / p99=24.75ms`；Mondrian `Y=1` 覆盖 `87.40%` vs Marginal `0.00%`；`FPR_Ratio`: `2.325`（`@5% FPR oracle`）/ `2.5465`（`M4–M5 校准`）/ `2.7544`（`rev+rej`）。
   - **IEEE-CIS `OOT M5`（`590,540`）**：`v6.2` 三模 `PR=0.5145`，`v7.0` 单模 `ROC=0.8952 / PR=0.5076`；`Censored Delayed-ACI (α=0.15)` 自动放行 `68.05%` 且真实金额漏损 `11.98% <= 15%`（`OK`）。
   - **ULB（`284,807`）**：`competition_upgrades_v62.json` 取得 `ROC=0.9649 / PR=0.4965 / KS=0.8429`（修复 `platt_a: 3e-6 → 0.9839`）；`v7_upgrades_benchmarks.json` 单模 CRC 回测为 `ROC=0.9616 / PR=0.3797 / KS=0.8002` 且 `α=0.10` 小样本诚实标 `UNDERPOWERED` / `DEGENERATE_ALL_REJECT`。
   - **GMSC（`150,000`）**：无时间轴诚实降级 `cross_sectional_iid_only` / `Gini Stability=NOT_APPLICABLE`。
   - **CFPB 真实投诉文本（`31,293` 条 `CC0-1.0`）**：剔除事后字段 `timely_response` 并按严格无重叠日期切分盲测 OOT（`n=6,314`, 赔付正例 `24.28%`）— `Tabular-only ROC=0.6897`、`TF-IDF ROC=0.7890`（`<0.90`，无模板泄露）、`Fusion ROC=0.7923 / PR=0.5355 / ECE=0.0211`（较纯表格 **`ΔROC=+0.1026`**, `95% CI [0.0917, 0.1145]`, `p=0.001`；较纯文本 `+0.0032`, `95% CI [-0.0028, 0.0092]`, `p=0.15`，诚实结论：文本主导、表格边际增益不显著）；`Live-LLM` 因本地端点离线标 `SKIPPED_LOCAL_ENDPOINT_OFFLINE`。
   - **BAF `M6` 沙盒 Shadow P&L（`20,000` 行，假设单价，`M7` 未动）**：较全放行净省 **`$83,502.70 (26.46%)`**；较 `champion_only_no_rules` 增量净省 **`$12,559.30 (5.13%)`**（分层 Bootstrap `95% CI [$3,024.07, $22,724.79]`, `p=0.008`）；3×3 敏感性矩阵 9/9 角相对现网均正净省（仅在极端 `25%` 流失/`0%` 威慑角相对全放行转负 `-$4,206.50`）。
   - **GMSC BYOM HTTP 端到端（`10,000` 行训练 → 留出样本 `#10000`）**：`/v1/manifest/evaluate` 实测 `200 → Replay（字段完全一致）→ 409 → 401（吊销 jti）→ 503（传统路由保护）`；`outcome_events`（`+$800 / -$300 / -$500`）净损精确对账 **`$0.00`**。
   - **Live-LLM 双臂 A/B（`M7`, 45 次真实调用）**：原始 LLM Skeptic `TP=0, FP=33, Recall=0%, FPR=71.7%`、`p95=1.53s` → 决策热路径严守 `0-LLM`。

---

## 保留的参考扩展模块（非主核心、零副作用）

本着「有帮助、无副作用即可保留、不抢主叙事焦点」原则，以下模块保留在仓内并明确标注边界：

- `src/riskguard/domains/{origination,collections,content_safety}/`：授信瀑布流、催收 `FDCPA/Reg F` 保护与内容安全预筛参考模式（需接真实数据源/持久化账本；UGC 生产推荐 `Osprey` + Meta `Open Media Match`）。
- `src/riskguard/agents/kairos_sandbox.py`：进程级实验预算与 `BlindLockGuard` 账本校验封装（非容器级隔离）。
- `src/riskguard/modeling/online_state_and_graph.py`：已修复 LRU 淘汰与乱序时间戳的 `InMemoryVelocityStore`、原子事务 `SqliteVelocityStore` 与训练期有界 `1-hop` 图特征。

## 验证命令与协议

```bash
ruff check src tests scripts examples
python scripts/check_doc_script_sync.py
python scripts/publish_audit.py .
pytest -q
```

采用 [MIT 协议](LICENSE)；公开导出仓不含原始数据集、`.db` 或任何凭据。
