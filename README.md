# RiskGuard v5.0-Final

面向 **银行线上开户反欺诈（Application Fraud）** 的确定性优先决策网关、可审计人工复核闭环与有界灰区调查系统。

> **诚实边界声明（必读）**：
> - 一期唯一真实数据基准：**Feedzai Bank Account Fraud (BAF) `Base.parquet`**（NeurIPS 2022，100 万行 × 32 列，离散 `month 0–7`，总欺诈率 `1.10%`，`M7` 欺诈率 `1.4746%`）。公开导出仓不包含原始数据集、`.db`、`.parquet` 或任何凭据/密钥。
> - **双臂 A/B 实测披露（Mock + Live 双基线诚实对比）**：
  - `reports/v22_m7_ab_benchmark.json`（`--llm-mode mock`, `n=100`）：`armA=0.80` vs `armB=0.80`，精确 McNemar `p=1.0`，`vetoes=6`，`held_fraud=0`，`p50: 0.289ms → 9.877ms`。
  - **`reports/v22_m7_ab_benchmark_live.json`（`live_openai_compatible:wb/deepseek-v4.1-flash`, `45` 次真实调用, `0` 报错, `15,242` tokens, `p50=1,054.91ms / p95=1,858.98ms`）**：`armA=0.80` (`[0.7112, 0.8666]`, `p50=0.306ms`) vs `armB=0.79` (`[0.7002, 0.8583]`, `p95=1,532.60ms`, `vetoes=35`, **`held_fraud=0`**, McNemar `b=1, c=0, p=1.0`)。在 50 条边界放宽提案（`4` 欺诈 / `46` 好客）上，原始 LLM Skeptic 取得 **`TP=0, FP=33, FN=4, TN=13`（`Recall=0.0%, FPR=71.7%`）**，在 `10:1 / 20:1 / 50:1` 成本比下归一化成本（`1.46 / 2.26 / 4.66`）**全面差于** `always_hold`（`0.92 / 0.92 / 0.92`）与 `always_approve`（`0.80 / 1.60 / 4.00`）。
  - **关键工程裁决**：**纯表格数值特征上果断砍掉 LLM 参与放宽/拒件裁决**——仅保留确定性数学层（LightGBM+Platt + Mondrian CP + 贝叶斯成本比阈值）做决策，LLM 严格限定于非结构化证据解读与人工研判说明生成。
  - 因 `M7` 欺诈率仅 `1.47%`（全放行 baseline 亦有 `98.53%`），`ipw_weighted_accuracy=0.9959` 属不平衡虚荣指标，请以 **`10:1 / 20:1 / 50:1` 成本比、PR-AUC、Recall@FPR≤5% 与延迟** 评估。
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
| 双臂 A/B（`--llm-mode mock`, `n=100`） | `armA=0.80` vs `armB=0.80`, Wilson CI `[0.7112, 0.8666]`, McNemar `p=1.0`, `vetoes=6`, `held_fraud=0` | 确定性护栏基线 |
| **双臂 A/B（`LIVE`, `wb/deepseek-v4.1-flash`, `45` 调用）** | `armA=0.80` (`p50=0.31ms`) vs `armB=0.79` (`p95=1,532.60ms`), McNemar `b=1,c=0,p=1.0`, `raw_skeptic TP=0,FP=33,FN=4,TN=13`（超几何 **`p=0.0103`**） | 实证证伪纯表格 LLM 否决收益（显著差于随机猜），决策层坚持 0-LLM |

## v6.0 独立审核升级实测（`2027-01-01` · `ruff 0/0` · `55 passed`）

| 升级项 | 核心实测结果 | 诚实边界与决策 |
| --- | --- | --- |
| **漂移感知共形预测** (`v23_adaptive_cp_m7.json`) | `WeightedMondrianCP` (`clip=[0.2,5.0]`, `ESS=0.2325 >= 0.20`) 少数类覆盖 **`87.40% → 89.99%`**（`EMPTY=0%`）；阻尼 `Delayed-ACI` `87.89%` | 灰区率 `22.50% → 28.03%`；仅用于漂移监控叠加层 |
| **标签偏移修正 CBPE 证伪** (`v23_mlls_cbpe_audit.json`) | Saerens `MLLS EM` 与 Lipton `BBSE` 双双塌向 `1e-6`（`-99.99%`） | 因 `M7` 强协变量漂移（`Domain AUROC=0.9815`，`p_mean/y_mean` 从 `0.998` 跌至 `0.533`）破坏纯标签偏移假设（[ADR-005](docs/adr/ADR-005-label-shift-vs-covariate-cp-and-ecoa-lda.md)） |
| **Fairness-Risk Pareto & ECOA LDA** (`v23_fairness_pareto_m7.json`) | Hardt EO 理论前沿压至 `FPR_Ratio=1.1691` 仅损失 `-0.70 pp` 召回（`698→688`）；单阈值 LDA 裁剪前 2/4 个年龄代理损失 `-0.57~-0.95 pp` ROC 且 `FPR_Ratio` 仍 `2.36–2.46` | 严禁生产按 `age>=50` 分群设阈值（违 US ECOA / Reg B）；靠低摩擦 `step_up_cap` 缓解 |
| **因果摩擦 DR-OPE** (`v23_dr_ope_semisynthetic.json`) | 20 次 MC（分析员 `TPR=0.82/FPR=0.06`）：`DR-OPE` 平均绝对偏差 `0.00724`（**`0.924% < 1%`**）优于 `IPS 0.01312` | 显式标注 `semi_synthetic_logged_propensity`，不宣称真实 BAF 因果 uplift |
| **2×2 信息不对称多模态基准** (`v23_multimodal_2x2_m7.json`, `n=200: 50/150`, `400` 实时调用) | `Arm 0` 纯表格 `ROC=0.7303 / PR=0.4791 / cost@20:1=2.775`；`Arm 1` 纯表格+LLM `ROC=0.7109 (-0.0194)`；`Arm 2` 多模态+有界 `log_odds_delta∈[-1.5,1.5]` LLM **`ROC=0.8475 (+0.1172) / PR=0.7089 (+0.2298) / cost@20:1=2.360 (-15.0%)`**（`2/200` schema 拦截回落 `delta=0`）；`Arm 3` 监督 `TF-IDF+LR` `ROC=1.0` | **诚实警示**：文本系受控半合成（SHA-256 冻结），`Arm 3` 拿 `1.0` 暴露模板词表可分性；仅证零样本多模态显著胜纯表格负对照，真实收益须靠脱敏真实申诉语料复验 |
| **工程防呆** | `ci-pg16-concurrency.yml`（8 并发 `FOR UPDATE SKIP LOCKED` 40 任务零重复认领）、轻量 OTel `gen_ai.*` JSONL 脱敏追踪、全仓 `ruff check src tests scripts` 0 错误 | PG16 用例本地无 DSN 时优雅 skip |

## v6.1 独立审核整改、统一 `riskguard` CLI 与多 Kaggle 真题实测（`2027-01-01` · `69 passed, 1 skipped`）

- **10 路独立审核整改（Phase 0–3）**：修复 `otel_genai.py` `"name"` 子串误杀 `gen_ai.operation.name`、`decision_core.py` `NaN/Inf` Fail-Closed 与 `P0` 硬拒关 `needs_llm_triage`、`rules_only_fallback_action`、`fairness_pareto.py` 权重方向（`0.6→1.6` 仅作离线诊断）、`verifier.py` 双模式（`adverse_action`/`internal_evidence`）、`auth.py` 未知 `kid` 返 `401` 与 RS256 `kid` 轮换、`pg_schema.sql` 补齐 4 表/3 列/`trg_pg_rule_refusal_no_reinsert`、`platform_runtime.py` `immediate_tx` 事务 Outbox + 退避重试 + `dead_letter`、以及 `ZenRuleEngineAdapter` 按 `mtime` 缓存。
- **通用数据契约与统一 CLI**：`src/riskguard/data/{manifest,splitter,pit_join,blind_lock,adapter}.py`、`configs/datasets/*.yaml`（6 份清单）及 `[project.scripts] riskguard`（`datasets list` / `ingest` / `validate` / `split` / `train` / `eval-report` / `replay` / `serve` / `audit-export`）。
- **Phase 4 模块化分域包**（零反向依赖 `gateway/`）：`src/riskguard/domains/origination/`（低成本瀑布流 + `ECOA/FCRA/CCD2` 不利行动通知）、`collections/`（`DPD` 分桶 + `FDCPA/Reg F` 7 天 7 次/静默时段硬锁）、`content_safety/`（`HMA 2.0` 感知哈希端口 + `NFKC`/同形字规范化 + 跨模态最大危害覆盖 + `EU DSA Art. 17` 理由声明）。
- **真实 Kaggle 数据集实盘结果**（`reports/universal_kaggle_benchmarks_v6.json`，`blind_access_ledger.jsonl` 哈希链校验 `OK`）：

| 数据集 | 切分契约 | 规模 | Blind Holdout `ROC / PR / KS` | `ECE` | Mondrian `Y=1` 覆盖 / 灰区率 | `Gini Stability` / 诚实备注 |
| --- | --- | ---: | --- | ---: | --- | --- |
| **IEEE-CIS Fraud** | `event_time_with_embargo` (`86400s`) | `590,540` | `0.8915 / 0.4890 / 0.6262` | `0.004763` | `91.04%` / `29.57%` | `+0.1135`；检出 `3,188` 个 `card1` 跨窗重叠 |
| **Give Me Some Credit** | `cross_sectional_iid_only`（剔除 `age`） | `150,000` | `0.8613 / 0.3806 / 0.5781` | `0.005716` | `89.63%` / `35.13%` | **`NOT_APPLICABLE`**（无时间轴诚实降级） |
| **ULB Credit Card Fraud** | `event_time_with_embargo` (`3600s`) | `284,807` | `0.8509 / 0.3826 / 0.6431` | `0.000147` | `83.33%` / `46.57%` | `-2.3310`；**诚实警示**：`Time` 列含 `1e+05`（已靠 `dtype_overrides` 修复），`scale_pos_weight=446.55` + `n_pos_val=28` 致 `platt_a=3e-6` 坍缩 |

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
- [ADR-005](docs/adr/ADR-005-label-shift-vs-covariate-cp-and-ecoa-lda.md) — 协变量漂移加权 CP 与 ECOA 合规公平性缓解
- [ADR-006](docs/adr/ADR-006-universal-dataset-contracts-and-domain-separation.md) — 通用数据契约、统一 CLI 与模块化分域隔离
- [docs/USAGE_AND_CLI_GUIDE.md](docs/USAGE_AND_CLI_GUIDE.md) — `riskguard` CLI 使用手册、多数据集接入与 Kaggle 优化指南
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/FAILURE_GALLERY.md](docs/FAILURE_GALLERY.md) · [docs/METRICS_SPEC.md](docs/METRICS_SPEC.md) · [docs/RISK_COMMITTEE_MEMO.md](docs/RISK_COMMITTEE_MEMO.md)
- [scripts/publish_audit.py](scripts/publish_audit.py) · [scripts/check_doc_script_sync.py](scripts/check_doc_script_sync.py)
