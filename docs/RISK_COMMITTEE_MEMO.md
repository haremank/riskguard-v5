# Risk Committee 上线评审备忘录（`RiskGuard v7.1` · 锁定基线 `M7` 历史原件）

- **项目**：`RiskGuard v7.1.0`（共形敞口控制与零泄露风控治理底座；本表 `M7` 数据保持历史单次盲测冻结原件不变）
- **治理参考框架**：美联储/OCC/FDIC **`SR 26-2`（2026-04-17 发布，修订自 `SR 11-7`）** & **NIST AI RMF 1.0**
- **评审日期 / `M7` 单次盲测时间戳**：`2026-12-31T16:03:33.505651+00:00`（单次运行锁已生效，无二次回看调参）
- **版本指纹**：`model=riskguard-v5-no_age` ｜ `policy=policy-m6-v1` ｜ `rules=rules-v1.1` ｜ `prompt_at_m7_lock=prompt-triage-v1` ｜ `active_prompt=prompt-triage-v2`
- **关键制品 SHA-256（前 16 位）**：
  - `data/Base.parquet`：`c5538f8818de6c83`（`1,000,000` 行 × `32` 列，总欺诈 `11,029`，`1.1029%`）
  - `champion_no_age.json`：`0933dcfe3d0ed6c6`
  - `challenger_no_age/lgbm_booster.txt`：`4df10507082bd2a4`
  - `frozen_policy_m6.json`：`005a33377c754a4d`
  - `configs/hard_rules_v1.yaml`：`867fe9f607747ada`

## 1. 变更摘要
- **Champion**：无类权重 `optbinning` PDO 逻辑回归评分卡（`Base=600, PDO=50, BaseOdds=50:1`，`class_weight=None`，Jeffreys `+0.5` 平滑，共线性剔除 3 项后 23 特征全部 `beta < 0`）。
- **Challenger**：`M0–M3` Spearman 与跨月一致性双确认的 9 特征单调约束 LightGBM（`scale_pos_weight=102.63`，无 SMOTE，`best_iteration=330`）+ `M4` 2 参数 Platt 校准（`a=1.1136, b=-4.5078`）+ `M5` Mondrian 共形灰区弃权（`q0=0.038213, q1=0.996358`, `overlapping`）。
- **策略与规则**：`M6` 沙箱自动淘汰 2 条 0 欺诈命中规则（`RC_RULE_FOREIGN_VEL`、`RC_RULE_DOB_EMAIL_BURST`），仅启用 `RC_RULE_DEVICE_MULTI_EMAIL`（`M6` lift **`5.54×`**）；`policy-m6-v1`（`M7` 盲测历史封存口径）锁定统一三阈值 `τ_rej=0.166667` / `τ_rev=0.080740`（模型审队列 `1.9997%`，叠加 `RC_RULE_DEVICE_MULTI_EMAIL` 后总 `manual_review=2.4508%`，超出 `K=2%` +22.5%） / `τ_step=0.019608`（且受 `{0,1}` 下界 `0.003642` 拉低）；`Step-Up KYC + 50% Limit-Cap` 受真实最小档位 `190.0` 截断。**注**：后续独立修订的 `policy-m6-v2`（仅 `M0–M6`，未碰 `M7`）已将总 `manual_review` 压至 `1.9997% <= K=2%` 并将 `step_up_cap` 降至 `9.60%`（详见 `reports/policy_v2_m6_audit.json`）。

## 2. `M7` 零污染单次盲测对比矩阵（`n=96,843`, `fraud=1,428`, `1.4746%`）
| 指标 | Champion (`no_age` LR 评分卡) | Challenger (`no_age` LGBM+Platt) | Challenger + `M6` 规则（运行点） | 备注 |
| --- | :---: | :---: | :---: | --- |
| ROC-AUC | `0.886485` | **`0.889724`** | — | `with_age` 分别为 `0.886782` / `0.893024` |
| PR-AUC | `0.180872` | **`0.202007`** | — | 较 Champion 相对提升 **`+11.7%`** |
| KS | `0.618616` | **`0.623526`** | — | — |
| Recall @ 1% / 5% FPR | `23.60%` / `53.15%` | **`25.98%` / `55.60%`** | 运行点 `32.63%` @ `1.76% FPR` | 运行点 TP=`466`, FP=`1,684`, FN=`962` |
| 离线 ECE (`M4` / `M6`) | `0.002210` / `0.001156` | **`0.000534` / `0.003285`** | — | Raw `M4` ECE=`0.244754`；禁在无标签 `M7` 声称 ECE 门禁 |
| Alerts per Fraud Caught (`1/P@K`) | `4.39`（Top 2%） | **`4.18`**（Top 2%） | `4.61`（`flag=2.22%`） | `M7` Top 2% = `1,936` 笔 |
| Mondrian 少数类覆盖率（vs Marginal） | — | **`87.40%`** vs `0.00%` | — | `α_1=0.10`；`M5/M6` 为 `90.08%/90.90%`，`M7` 因先验漂移降 `2.6pp` |
| 2 月 Label-Lag 与 CBPE 对账 | — | `Recall |err|=4.43pp` / `FPR |err|=0.18pp` | `Precision |err|=8.54pp` | Label Shift：`π_M7/π_M4 = 1.2967`（`γ=1.3012`） |
| 线上漂移监控（`M7` vs `M0–M3`） | — | `PSI=0.0543` / `Domain AUROC=0.9818` | — | `Domain AUROC > 0.65` 已触发 P1 协变量漂移预警 |
| 离线-在线 Parity（1,000 条 `M7`） | 最大分差 `5.00e-9` | 最大概率差 `4.99e-11` | `P95=19.65 ms` / `P99=24.75 ms` | 幂等 `200`/`409` 与 CLI 回放 `0` 不一致 |

## 3. 开户转化漏斗与 3×3 二维摩擦灵敏度矩阵（`M7` 实测）
- **4 档占比**：`Auto-Approve 72.44%`（`70,157` 笔，欺诈率 `0.257%`，0 LLM 调用）/ `Step-Up+LimitCap 25.34%`（`24,536` 笔，欺诈率 `3.187%`）/ `Manual Review 1.70%`（`1,650` 笔，欺诈率 `17.333%`）/ `Auto-Reject 0.52%`（`500` 笔，欺诈率 `36.000%`）。
- **最小档位约束**：`haircut_limit = max(190.0, 0.5 * proposed_credit_limit)`。
- **假设说明**：仅用于敏感性基线（假设 `manual_review` 放行好客并拦截欺诈），不含任何虚构利率或真实坏账金额。

| 好客流失率 \ 骗子 KYC 威慑率 | `0%`（最保守） | `30%` | `60%` |
| --- | --- | --- | --- |
| **`10%`** | 好客留存 `97.18%` / 敞口留存 `83.77%` / 欺诈拦截 `32.63%` / 敞口省 `66.25%` / 净漏入欺诈率 `1.027%` | 好客留存 `97.18%` / 欺诈拦截 `49.06%` / 敞口省 `73.99%` / 净漏入 `0.778%` | 好客留存 `97.18%` / 欺诈拦截 `65.49%` / 敞口省 `81.73%` / 净漏入 `0.529%` |
| **`20%`** | 好客留存 `94.69%` / 敞口留存 `81.92%` / 欺诈拦截 `32.63%` / 敞口省 `66.25%` / 净漏入 `1.054%` | 好客留存 `94.69%` / 欺诈拦截 `49.06%` / 敞口省 `73.99%` / 净漏入 `0.799%` | 好客留存 `94.69%` / 欺诈拦截 `65.49%` / 敞口省 `81.73%` / 净漏入 `0.543%` |
| **`30%`** | 好客留存 `92.20%` / 敞口留存 `80.07%` / 欺诈拦截 `32.63%` / 敞口省 `66.25%` / 净漏入 `1.082%` | 好客留存 `92.20%` / 欺诈拦截 `49.06%` / 敞口省 `73.99%` / 净漏入 `0.820%` | 好客留存 `92.20%` / 欺诈拦截 `65.49%` / 敞口省 `81.73%` / 净漏入 `0.557%` |

## 4. 公平性、合规与双环 Agent 治理审查
- **法定受保护属性 `customer_age`（`50+` vs `<50`）**：
  - 剔除 `customer_age` 后，`M7` 5% FPR 下 `FPR_Ratio` 由 **`3.1991`（Challenger `with_age`）降至 `2.3250`（`no_age`，降幅 `-27.3%`）**；Champion 由 `3.0864` 降至 `2.4209`；实际运行策略（`rev+rej`）为 **`2.7544`**。
  - **关键合规结论（ECOA / Reg B 勘误）**：仅剔除显式 `customer_age` 列**未能压到 `≤ 1.25` 门限**（主因 BAF 中 `50+` 基线欺诈率为 `<50` 的 `3.04×` 及代理特征相关）。当前状态触发 **P2 公平性预警**。依据 US `ECOA / Regulation B`（`12 CFR 1002`，详见 [ADR-005](adr/ADR-005-label-shift-vs-covariate-cp-and-ecoa-lda.md) 与 [ECOA_LDA_MEMO.md](ECOA_LDA_MEMO.md)），**严禁生产按 `customer_age>=50` 分群设阈值**；合规缓解仅限单一全局阈值 LDA（代理特征裁剪/评估）、低摩擦 `step_up_cap` 替代硬拒与法务签核的人工复核流程。
- **敏感社会经济特征**：`income`、`employment_status`（及派生 `limit_to_income_proxy`）已从全部 Adverse Action Notice / TreeSHAP Top-3 拒因中硬剔除。
- **双环 Agent 治理实测（本地 `OpenAI-compatible 端点` → `wb/deepseek-v4.1-flash`，`temperature=0`）**：
  - `prompt-triage-v1`（基线）：40 次真实调用实测 `pass@1=0.80 / pass^3=0.80 / E3=0.80`（`tokens=26,332/15,563, P50=2.29s, P95=3.52s`），`verifier.py` 真实拦下 5 次违规（4 次自造枚举 + 1 次 `income` 泄露）并安全降级 `fallback=1`。
  - **`prompt-triage-v2`（闭环收紧：显式闭环枚举 + 特征/条款白名单 + 禁词清单 + 1-shot 结构示例）**：40 次真实复测 **`pass@1=1.00 / pass^3=1.00 / E3=1.00`（`20/20`）**（`tokens=44,225/9,282`, `P50=1.69s / P95=2.67s`, 红队 `10/10`, AIDA 逆高危放行拦截 `True`），**已恢复 `≥95%` 门限**。
  - `M5→M6` 产出候选规则（`expression_sha256: 566d9bc0...`；`v1` ID `CAND_2737EA47` / `v2` 最新 ID `CAND_ACFD9A9C`，`M5 FN=501`, `M6 ΔRecall=+33.38%`, `M6 ΔFPR=+26.52%`, 强制留置 `pending_human_approval`）。

## 5. 三级时间窗数值熔断与回滚 SOP（Kill Switch）
- **P0 实时（15 分钟滚动窗，自动切 `champion_only`/`rules_only`）**：P99 > 200ms 持续 5m（当前实测 `24.75 ms`）；5xx > 0.5%；Auto-Reject 率暴涨 > 2.0×（n≥1,000）；`EMPTY` 占比 > 0.5%（当前 `0.0%`）；Agent `verifier_passed < 95%`（`v1=80.0%` 已触发告警，**`v2` 复测 `100.0%` 已恢复绿灯**）或降级 > 20%。
- **P1 日级（24h）**：人审连续 2 日 > 120% 容量 → 上收 `τ_rev`；PSI > 0.20 预警 / > 0.25 切 `champion_only`（当前 `0.0543`）；**`Domain AUROC > 0.65`（当前 `0.9818`，已亮黄灯）** 或 CBPE 预估 FPR 超限 +50% → 标记 `CBPE_UNRELIABLE`。
- **P2 月级（成熟标签）**：**`FPR_Ratio > 1.25`（当前 `2.3250`，已亮红灯）** 强制重标定/委员会复核；Challenger `Recall@1%FPR` 低于 Champion > 5pp 降级为 Shadow-Only（当前领先 `+2.38pp`）。

## 6. 上线建议、已知局限与签批栏
- **当前建议**：**条件性灰度（Shadow / 仅 `approve`+`step_up_cap` 监控观察）**，暂不建议无人工豁免直接全量开闸——原因：① `Domain AUROC=0.9818` 表明存在显著协变量/缺失率漂移（`M7` 欺诈率 `1.475%` 较训练期 `0.965%` 升 `1.53×`，致 Mondrian 覆盖率从 `90.90%` 滑至 `87.40%`）；② `no_age` `FPR_Ratio=2.3250 > 1.25`。（注：Agent `prompt-triage-v2` 真实评测已从 `80.0%` 修复至 `100.0%`，解除 P0 护栏红灯。）
- **数据/架构局限**：BAF 无真实时间戳、设备/账户关联图谱、贷后还款或资金成本利率；单机 SQLite WAL/FastAPI 原型。
- **签批**：`Model Owner: ______` ｜ `Risk Officer: ______` ｜ `Tech Lead: ______` ｜ `决议: [ ] 准予灰度  [x] 驳回/带条件修订观察`

---

## 7. `v7.2.1` 增补摘要（`M7` 历史原件冻结不变）
- **极端协变量漂移强守卫（`reports/v23_adaptive_cp_m7.json`）**：`v7.2+` 新增截断前 `raw_ess_ratio < 0.05` 强守卫，在 `M7` `raw_ess_ratio=0.0148` 下自动触发 **`CONSERVATIVE_SAFE_MODE`**（拒绝用 `[0.2, 5.0]` 截断伪装覆盖率 `89.99%`），回退至无加权 `87.32%`（Delayed-ACI `87.89%`）。
- **BAF `M6` 沙盒 Shadow P&L 与 3×3 敏感性（`reports/v72_real_data_benchmarks.json`, `M7` 零接触）**：`20,000` 行假设单价回放较全放行净省 `$83,502.70 (26.46%)`，较 `champion_only_no_rules` 增量净省 **`+$12,559.30 (5.13%)`**（分层 `95% CI [$3,024.07, $22,724.79]`, `p=0.008`）；3×3 `dropout × deterrence` 矩阵 **9/9 角相对现网均正净省**（极端 `25%` 流失 / `0%` 威慑角相对全放行 `-$4,206.50`）。
- **真实公开文本与事件溯源账本**：`CFPB CC0-1.0`（`31,293` 条，剔除事后 `timely_response`、严格无重叠日期切分）`TF-IDF ROC=0.7890` / `Fusion=0.7923`（`ΔROC=+0.1026 p=0.001` vs 表格；`+0.0032 p=0.15` vs 纯文本；`Live-LLM` 端点离线诚实跳过）。`outcome_events` 已通过 100 笔批量延迟拒付/部分追偿/未来生效过滤/超额冲正计数与并发幂等验证；`agent_traces` 与 `circuit_breaker_events` 已在 SQLite/PG16 补齐不可变触发器。
- **试点决议建议**：**受控灰度/Shadow `GO`**；全量自动拒件仍须等待外部 **Fair Lending Counsel 书面 `ECOA/Reg B` LDA 签核**、试点期 `50+ vs <50` `step_up_cap` 分群流失报表与目标生产环境 `PG16` 多 worker 压测。
