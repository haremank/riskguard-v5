# RiskGuard v5.0-Final

面向 **银行线上开户反欺诈（Application Fraud）** 的确定性优先决策网关、可审计人工复核闭环与有界灰区调查系统。

> **诚实边界声明（必读）**：
> - 一期唯一真实数据基准：**Feedzai Bank Account Fraud (BAF) `Base.parquet`**（NeurIPS 2022，100 万行 × 32 列，离散 `month 0–7`，总欺诈率 `1.10%`，`M7` 欺诈率 `1.4746%`）。公开导出仓不包含原始数据集、`.db`、`.parquet` 或任何凭据/密钥。
> - **A/B 基准诚实披露**：`reports/v22_m7_ab_benchmark.json` 当前在确定性 `llm_mode="mock"` 下运行（`armA=0.80` vs `armB=0.80`，精确 McNemar `p=1.0`，`relaxation_vetoes_triggered=6`，**`fraud_cases_held_by_veto=0`**，p50 延迟 `0.289ms → 9.877ms`）。因 `M7` 欺诈率仅 `1.47%`（全放行 baseline 亦有 `98.53%`），`ipw_weighted_accuracy=0.9959` 属不平衡虚荣指标，请以 **`10:1 / 20:1 / 50:1` 成本比、PR-AUC、Recall@FPR≤5% 与延迟** 评估。当前 `Skeptic` 严格收敛定位为 **「防违规放宽护栏 + 冲突证据归因助手」**。
> - 本项目**不包含**交易级反洗钱拆分流水、夜间异常转账、关联图挖掘、贷后账龄迁徙率或虚构利率利润 ROI；治理框架参考 **SR 26-2（2026-04-17 修订自 SR 11-7）** 与 **NIST AI RMF 1.0**。

## 系统架构（5 层）

```mermaid
flowchart LR
    REQ["申请请求 + Idempotency-Key"] --> GW["FastAPI 确定性热路径 (0 LLM, p50=0.29ms)"]
    GW --> RULES["GoRules ZenEngine (MIT)\n硬规则 DENY_OVERRIDES"]
    GW --> MOD["Champion PDO LR vs\nChallenger Mono LGBM+Platt"]
    MOD --> CP["Mondrian CP 共形灰区\n{0} / {1} / {0,1} / EMPTY"]
    CP --> DB["SQLite WAL + 硬触发器\ndecisions / human_overrides / case_claims"]
    CP -->|"仅 manual_review\n(1.7% 人工队列)"| GZ["有界灰区循环 + 单向 Skeptic 否决\n(llm_mode=mock 显式徽章)"]
    GZ --> DASH["/dashboard 原生语义 SVG 工作台\n(零 React / 零 ECharts / CSP self)"]
```

## 业务驱动 × 开源优先设计取舍

| 真实业务痛点（先于技术） | 参考前沿 / 开源方案 | 本项目落地 | 为什么这样取舍（含拒绝理由） | 可验证结果 |
| --- | --- | --- | --- | --- |
| 灰区人工覆写若因重试重放/双人抢单会重复放款 | Temporal / Restate / DBOS | SQLite `UNIQUE(idempotency_key)` + `case_claims` 租约软锁 + `human_overrides` `reason_code` 必选 + 高危 `pending_second_approval` + `triage_jobs` (`BEGIN IMMEDIATE` + `RUNNING→UNKNOWN`) | 同步决策 `p50=0.289ms`，无须引入重型分布式引擎（见 [ADR-004](docs/adr/ADR-004-ui-svg-vs-echarts-and-no-dbos.md)） | 并发重复覆写 `=0`；`409` 冲突拦截；高危放宽必标二次复核 |
| `1.47%` 欺诈率下只看 accuracy 或混轴静态图易误导业务 | Grafana / Stripe 风控看板 + Okabe-Ito 色板 | 重绘 4 张 Okabe-Ito 拆轴静态图（PR-AUC 独立放大、PSI vs Domain AUROC 上下双轨）+ `/dashboard` 纯语义 SVG `10:1/20:1/50:1` 成本比帕累托滑块 | 主仓零前端构建链，为 4–5 张 `<500` 点确定性图引 React/ECharts 维护税过重；纯 SVG 零新依赖、CSP 严守 `script-src 'self'` | 分离 `step_up_cap`（`25.3%` 自动）与 `manual_review`（`1.7%` 人工） |
| 灰区模型/规则冲突时 LLM 幻觉违规放宽 | Multi-Agent Critic / Skeptic 否决 | 无自由文本单向 `Skeptic`（仅允许 `VETO_RELAXATION`）+ 单案冲突摘要条（Top-3 SHAP vs 命中/未命中规则） | 在 `mock` 基准下 `fraud_cases_held_by_veto=0`，显式渲染 `LLM: MOCK` 徽章不虚报收益 | `LIVE/MOCK` 透明可见；`Verifier` Fail-Closed 拦截越界输出 |
| 线上规则校验需防注入与环依赖 | `gorules/zen` (MIT) | 字段白名单、引号转义、非有限数拒绝、`depends_on` 深度 `<=16` | 复用成熟 MIT Rust 引擎适配器替代手搓 `eval` | 安全单测全覆盖 |

## 实测结果摘要（`M7` 单次盲测，`n=96,843`，`fraud=1,428`）

| 维度 | 实测结果 | 诚实边界说明 |
| --- | --- | --- |
| Champion (`no_age` PDO LR) | `ROC-AUC 0.8865` / `PR-AUC 0.1809` / `KS 0.6186` / `R@5%FPR 53.15%` | 23 特征全 `beta < 0`，`class_weight=None` |
| Challenger (`no_age` 单调 LGBM+Platt) | **`ROC-AUC 0.8897` / `PR-AUC 0.2020` / `KS 0.6235` / `R@5%FPR 55.60%`** | `M4 ECE`: `0.2448 → 0.000534`；`M6 ECE=0.003285` |
| Mondrian CP vs Marginal CP | 少数类覆盖率 **`87.40%`** vs `0.00%`（`EMPTY=0.0%`） | `M5=90.08% / M6=90.90%`；`M7` 因先验漂移（`1.475%`）降 `2.6pp` |
| 公平性 `FPR_Ratio` (`50+/<50`) | `no_age` **`2.3250`** vs `with_age` `3.1991`（`-27.3%`） | 仍 `>1.25`（`50+` 基线欺诈率高 `3.04×`），触发 P2 预警 |
| 漂移监控（独立量纲） | `Score PSI=0.0543`（绿区 `<0.10`） / `Domain AUROC=0.9818`（红区 `>0.65`） | 禁在无标签 `M7` 报 ECE 门禁；双轨拆图避免混轴误导 |
| 离线-在线 Parity（1,000 条 `M7`） | 最大概率差 **`4.99e-11`** / 评分差 **`5.00e-9`** / `P95=19.65 ms` | 幂等 `200`/`409` 与 CLI 回放 `0` 不一致 |
| `M4–M5` 成本比网格 | `10:1` (`R=39.6%, FPR=2.37%`) · `20:1` (`R=50.5%, FPR=4.06%`) · `50:1` (`R=77.1%, FPR=14.21%`) | `NP FPR≤5%`: `R=53.37%, FPR=4.86%` |
| 双臂 A/B（`--llm-mode mock`, `n=100`） | `armA=0.80` vs `armB=0.80`, Wilson CI `[0.7112, 0.8666]`, McNemar `p=1.0`, `vetoes=6`, `held_fraud=0` | `mock` 基准不夸大 Recall 增益；仅作护栏与延时权衡基线 |

## 可视化报告（Okabe-Ito 色盲安全 · 拆轴重绘）

运行 `python -m riskguard.governance.plot_reports` 生成以下 4 张静态图（主仓输出至 `reports/`）：
1. `fig1_m7_model_comparison.png`：3 子面板——`1a` 中心对称排名指标、`1b` 独立放大 `PR-AUC`（`0–0.30` + `1.47%` 先验线）、`1c` 离线 `ECE`（`≤0.015` 安全带）。
2. `fig2_mondrian_vs_marginal.png`：线型+标记双通道对比 `Mondrian Y=1 / Y=0` 与 `Marginal Y=1` 塌陷（含 `≥90%` 目标带与先验漂移注记）。
3. `fig3_m7_funnel_and_friction.png`：水平双联漏斗（左申请量占比、右欺诈捕获占比 & Lift，显式分离 `step_up_cap ≠ manual_review`）+ 动态黑白字色 WCAG `3×3` 摩擦矩阵。
4. `fig4_fairness_and_drift.png`：公平性成对哑铃图（`with_age` vs `no_age`，含 `[0.80, 1.25]` 公平区间带）+ **上下独立双轨 Y 轴**（`Score PSI 0–0.30` vs `Domain AUROC 0.50–1.00`）。

## 快速启动与 CI 防呆

```bash
# 1. 创建独立 Python 3.12 环境并安装依赖
uv venv --python 3.12 .venv
.venv/bin/pip install -e ".[dev]"   # Windows: .venv\Scripts\pip install -e ".[dev]"

# 2. 运行 CI 同款 4 项轻量防呆检查
ruff check --select F821,F401,E9 src tests scripts
python scripts/check_doc_script_sync.py
python scripts/publish_audit.py .
pytest -q

# 3. 隔离目录生成 4 张重绘静态图（存在完整 BAF stage reports 时）
python -m riskguard.governance.plot_reports --out-dir /tmp/rg_charts

# 4. 启动本地交互式工作台（/dashboard 纯语义 SVG 帕累托滑块 + 人工抢单覆写队列）
uvicorn riskguard.gateway.api:app --host 127.0.0.1 --port 8000
```

## 架构决策与文档索引

- [ADR-001](docs/adr/ADR-001-no-llm-on-realtime-gateway.md) — 实时热路径 0-LLM
- [ADR-002](docs/adr/ADR-002-cost-ratio-grid-and-delayed-labels.md) — 成本比网格与延迟标签隔离
- [ADR-003](docs/adr/ADR-003-sqlite-wal-lease-and-single-writer.md) — SQLite WAL 短事务与租约回收
- [ADR-004](docs/adr/ADR-004-ui-svg-vs-echarts-and-no-dbos.md) — 纯语义 SVG 拒绝 ECharts/React，以及拒绝嵌入式 DBOS
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/FAILURE_GALLERY.md](docs/FAILURE_GALLERY.md) · [docs/METRICS_SPEC.md](docs/METRICS_SPEC.md) · [docs/RISK_COMMITTEE_MEMO.md](docs/RISK_COMMITTEE_MEMO.md)
- [scripts/publish_audit.py](scripts/publish_audit.py) · [scripts/check_doc_script_sync.py](scripts/check_doc_script_sync.py)

## 图表预览（真实 M7 / M4–M6 报告生成）

![M7 模型对比与 Platt 校准](docs/assets/fig1_m7_model_comparison.png)
![Mondrian vs Marginal 共形覆盖](docs/assets/fig2_mondrian_vs_marginal.png)
![M7 四层漏斗与摩擦矩阵](docs/assets/fig3_m7_funnel_and_friction.png)
![公平性与独立双轨漂移监控](docs/assets/fig4_fairness_and_drift.png)
