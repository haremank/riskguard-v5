# RiskGuard 业务逻辑与规则机制深度讲解

> **本文回答两个最核心的问题**：
> 1. 系统的真实**业务逻辑**到底是什么（一笔申请/交易/贷款/帖子是怎么一步步被判定的）？
> 2. 规则到底是**代码内置的**，还是**手动导入 / 机器学习挖出来的**？

---

## 一、一句话结论：规则分为「4 层来源」，不是铁板一块

| 层级 | 来源 | 存放位置 | 能不能改 / 怎么生效 | 举例 |
| --- | --- | --- | --- | --- |
| **L1 · 代码内置「硬不变量」** | 工程师写死在代码里的**安全与数学底线** | `decision_core.py`、`rule_guards.py`、`auth.py`、`schema.sql`、`collections/dpd_guard.py`、`content_safety/prefilter.py` | **不能靠改配置绕过**；改代码 + 过单测才能动 | `DENY_OVERRIDES`（只准更严不准放宽）、`NaN/Inf` 概率 Fail-Closed 转人审、`P0` 硬拒不调 LLM、SQLite/PG16 触发器锁死不可变、催收 `7天7次` / 静默时段硬锁 |
| **L2 · 外部 YAML「业务规则」** | 风控策略人员**手动维护或审批导入**的配置文件 | `configs/hard_rules_v1.yaml`、`configs/ieee_hard_rules_v1.yaml`、`configs/kill_switch.yaml`、`configs/policy_clauses.yaml` | **无需改代码，改 YAML 热加载**（按 `mtime/size` 缓存，编译进 `GoRules ZenEngine`） | `RC_RULE_DEVICE_MULTI_EMAIL`（多邮箱 + 低姓名邮箱相似度 → 人审）、`RC_IEEE_BURST_HIGH_AMT`（1h≥4 笔且 >\$250 → 人审） |
| **L3 · 数据标定「模型阈值」** | 离线在 `M4/M5/M6`（绝不碰 `M7`）**算出来的冻结参数** | `reports/frozen_policy_m6_v2.json` | 每轮发版冻结并带 `policy_version` / `rule_version_sha`，**禁止线上手拍乱改** | `tau_rej=0.1667`（成本比 `5:1`）、`tau_rev=0.0914`（锁人审队列 `<=2%`）、`tau_step=0.0196`（`50:1`）、`q0=0.0382 / q1=0.9964` |
| **L4 · 离线挖掘「候选规则」** | `rule_proposer.py` 在 `M5` 漏报（FN）上用浅层决策树**自动提议的草案** | SQLite `rule_candidates` 表（初始状态 **`pending_human_approval`**） | **绝对不自动上线！** 必须先过 `M6` 沙箱（`ΔFPR<=1.5%`, `lift>=1.5`）再由 `risk_officer` 人工 `approved`；若 `rejected`，触发器按 `expression_sha256` **永久禁重插** | `CAND_ACFD9A9C`（曾因 `ΔFPR=+26.52%` 被拦截并拉黑） |

> **关键认知**：**规则和模型不是二选一，而是「规则兜底 + 模型排序 + 共形标不确定 + 人工锁边界」**。真正决定“怎么判”的，是下面这套固定优先级漏斗。

---

## 二、核心业务逻辑：一笔开户申请怎么走完 6 级决策链？

以主基准 **Feedzai BAF 银行线上开户反欺诈**（`policy-m6-v2` + `rules-v1.1`）为例，参数全部来自真实的 [`reports/frozen_policy_m6_v2.json`](../reports/frozen_policy_m6_v2.json) 与 [`configs/hard_rules_v1.yaml`](../configs/hard_rules_v1.yaml)：

- 成本比与阈值：`tau_rej = 0.1667`（`5:1`）、`tau_rev = 0.0914`（预留软规则预算后锁死总人审队列 `<=2%`）、`tau_step = 0.0196`（`50:1`）
- Mondrian 共形分位：`q0 = 0.038213`、`q1 = 0.996358`（`1 - q1 = 0.003642`）→ 当 **`0.003642 <= p <= 0.038213`** 时共形集为 **`{0,1}`（不确定灰区）**；因为 `q0 + q1 = 1.0346 >= 1.0`，`EMPTY` 集合在本策略下不会出现
- 限额折减：`step_up_limit_multiplier = 0.5`，产品最小额度兜底 `min_product_limit = 190.0`
- 当前真实启用的 YAML 规则（`rules-v1.1`）：
  - **`RC_RULE_DEVICE_MULTI_EMAIL`**（`enabled: true`, `manual_review`）：`device_distinct_emails_8w >= 2 AND name_email_similarity < 0.2413`
  - `RC_RULE_FOREIGN_VEL`（`enabled: false`, `reject`）与 `RC_RULE_DOB_EMAIL_BURST`（`enabled: false`, `step_up_cap`）为历史保留但当前关闭状态

```mermaid
flowchart TD
    IN["进件请求 + Idempotency-Key"] --> IDEM{"幂等校验\n同Key异特征?"}
    IDEM -- 是 --> R409["返回 409 Conflict"]
    IDEM -- 否 --> P0{"P0: 命中 enabled 硬拒规则?"}
    P0 -- 是 --> REJ0["reject · 额度 0 · 不调 LLM\n(HARD_REJECT_NO_APPEAL)"]
    P0 -- 否 --> KS{"Kill Switch = rules_only?"}
    KS -- 是 --> RO["按 rules_only_fallback_action\n并与软规则 floor_action 取更严"]
    KS -- 否 --> SCORE["算出概率 p (Normal 用 Challenger)\n与共形集合 cset"]
    SCORE --> P1{"P1: p 非有限/越界\n或 cset == EMPTY?"}
    P1 -- 是 --> REV1["Fail-Closed -> manual_review\n(RC_INVALID_MODEL_SCORE / EMPTY)"]
    P1 -- 否 --> P2{"P2: p >= 0.1667?"}
    P2 -- 是 --> REJ2["reject · 额度 0"]
    P2 -- 否 --> P3{"P3: 0.0914 <= p < 0.1667?"}
    P3 -- 是 --> REV3["manual_review · 额度 0"]
    P3 -- 否 --> P4{"P4: 0.0196 <= p < 0.0914?"}
    P4 -- 是 --> STEP4["step_up_cap · 50%限额\n(不低于 190.0)"]
    P4 -- 否 --> APP5["approve · 100% 额度\n(0 LLM 成本)"]
    REJ2 & REV3 & STEP4 & APP5 --> SOFT{"DENY_OVERRIDES:\n是否命中 enabled 软规则?"}
    SOFT -- "更严 (如 manual_review)" --> UP["抬升至更严动作"]
    SOFT -- 否 --> OUT["落盘不可变 decisions + Outbox"]
    UP --> OUT
```

> **为什么 `policy-m6-v2` 把 `cp_gray_zone_triggers_step_up` 设为 `false`？**  
> 因为在旧版 `v1` 里，`{0,1}` 覆盖 `[0.00364, 0.03821]`，会直接**盖住** `tau_step=0.01961`——把大量 `0.005~0.019` 的低风险客户无谓踢进增信流程。新版改为：`tau_step` 决定**动作**，而 `{0,1}` 作为 `RC_CONFORMAL_GRAY_ZONE` **标签留痕**供监控和复核参考。

---

## 三、6 个真实端到端案例走查（全部基于仓库真实规则与阈值）

### 案例 1：正常优质新客开户 → 秒批全额（`approve`，`0` LLM）
- **输入特征**：`proposed_credit_limit = 500.0`，`device_distinct_emails_8w = 1`，`name_email_similarity = 0.78`，`foreign_request = 0`；Challenger 预测 **`p = 0.008`**（在 `{0,1}` 下界之上，故 `cset = "{0,1}"`）。
- **逐级判断**：
  - `P0`：未命中硬拒；软规则 `RC_RULE_DEVICE_MULTI_EMAIL` 要求 `>=2` 邮箱，未命中。
  - `P1`：`p=0.008` 有限且 `cset != EMPTY`。
  - `P2/P3/P4`：`0.008 < 0.019608`（`tau_step`），且 `cp_gray_zone_triggers_step_up=false`。
  - **`P5`**：**`action = "approve"`，`effective_limit = 500.0`，`needs_llm_triage = false`**；`reason_codes` 仅记 `"RC_CONFORMAL_GRAY_ZONE"` 留痕。
- **业务意义**：绝大多数正常客户（BAF `M7` 约 `72.44%`）在 `~0.3ms` 内无感通过，**零人工成本、零 LLM 成本**。

### 案例 2：模型看低分，但设备多邮箱撞了 YAML 软规则 → 强制抬升人审（`DENY_OVERRIDES`）
- **输入特征**：`proposed_credit_limit = 1000.0`，`device_distinct_emails_8w = 3`，`name_email_similarity = 0.12`；Challenger 预测 **`p = 0.009`**（模型单看没觉得危险！）。
- **逐级判断**：
  - `evaluate_hard_rules()` 命中 `configs/hard_rules_v1.yaml` 中**手动启用**的 **`RC_RULE_DEVICE_MULTI_EMAIL`**（`3 >= 2` 且 `0.12 < 0.2413`），记录软规则地板 `floor_action = "manual_review"`。
  - 模型自身判 `P5_AUTO_APPROVE`；但进入 `DENY_OVERRIDES` 聚合时，`severity("manual_review")=2 > severity("approve")=0`。
  - **最终输出**：**`action = "manual_review"`，`effective_limit = 0.0`，`priority_level = "SOFT_RULE_FLOOR_MANUAL_REVIEW"`，`appeal_eligibility = "SOFT_REVIEW_APPEALABLE"`**。
- **业务意义**：**「模型漏掉的典型欺诈模式，靠风控人员手动配置的一条规则兜住」**（这条规则在 `M6` 沙箱上的真实 lift 达 `5.54×`）。若后续确认是误杀，复核员可通过 `/v1/risk/overrides`（必选 `reason_code`）追加覆写留痕。

### 案例 3：轻度灰区客户申请最小额度 → 折减后被产品地板兜底（`step_up_cap`）
- **输入特征**：`proposed_credit_limit = 200.0`，未命中规则；Challenger 预测 **`p = 0.052`**。
- **逐级判断**：`0.019608 <= 0.052 < 0.091421` → 命中 **`P4_STEP_UP_CAP`**。
- **额度计算**：名义折减 `0.5 × 200.0 = 100.0`，但被真实产品最小档 **`min_product_limit = 190.0`** 截断 → **`effective_limit = 190.0`**（不是无意义的 `100.0`！）。
- **业务意义**：既不粗暴一刀切拒掉可能的好客户，也不给高于风险承受力的额度，通过增信（如额外验证）换取低摩擦转化。

### 案例 4：数据异常 / 上游传了坏值或模型吐出 `NaN` → Fail-Closed 保命（不准静默放行！）
- **输入场景 A**：上游调用 `/v1/risk/evaluate` 传 `credit_risk_score: "abc"` → `transform_single_row(strict=True)` 直接抛 `ValueError`，网关返回 **`HTTP 422`**（脏包进不了模型）。
- **输入场景 B**：模型服务异常吐出 **`challenger_prob = NaN`** → `v6.1` 修复后，**`P1_INVALID_MODEL_SCORE`** 立即拦截 → **`action = "manual_review"`、`reason_codes = ["RC_INVALID_MODEL_SCORE"]`、`needs_llm_triage = false`**（绝不会因为 `NaN >= 0.1667` 为 `False` 而滑进自动放行！）。
- **业务意义**：极端故障下宁可多进人审，也绝不制造“坏分数全自动放款”的重大资损事故。

### 案例 5：跨案规则挖掘抓住“失控候选规则” → 沙箱拦截 + 永久禁重插（`CAND_ACFD9A9C`）
- **真实发生**：离线 `rule_proposer.py` 在 `M5` 漏报样本上挖出一条看似抓坏人很猛的规则（`CAND_ACFD9A9C`，`expression_sha256: 566d9bc0...`），确实提升了召回率（`ΔRecall = +33.38%`），但回测 `M6` 沙箱发现**误杀率暴涨 `ΔFPR = +26.52%`**！
- **拦截机制**：
  1. 现在 `rule_proposer.py` 前置硬卡 `max_delta_fpr = 0.015`、`min_lift = 1.5`，此类失控规则直接剪枝；
  2. 被 `risk_officer` 驳回（`status = 'rejected'`）后，`schema.sql` / `pg_schema.sql` 的触发器 **`trg_rule_refusal_no_reinsert`** 会按 `expression_sha256` 物理拒绝「换个新 `rule_id` 再插一遍」。
- **业务意义**：**算法提议 ≠ 自动上线**，真正守住“人审权限 + 不可逆拒绝安全”。

### 案例 6：新业务域走查（授信瀑布流 / 催收硬锁 / 内容风控 `HMA 2.0`）
1. **IEEE-CIS 交易反欺诈**（`configs/ieee_hard_rules_v1.yaml`）：同张匿名卡 `1h` 内交易 `4` 笔且金额 `\$320` → 命中 **`RC_IEEE_BURST_HIGH_AMT`** → `manual_review`；平时均价 `\$40` 突然刷 `\$260`（`6.5× >= 5.0` 且 `> \$100`）→ 命中 **`RC_IEEE_AMT_SPIKE`** → `step_up_cap`。
2. **信贷授信瀑布流**（`domains/origination/waterfall.py`）：
   - 申请人欺诈分 `0.40 >= 0.25` → 在 **`S2_FRAUD_FAST_REJECT`** 直接拒件，**外部征信 Soft/Hard Pull 调用次数 = `0`**（省下查询费且不伤客户信用报告！）；
   - 信用良好（`PD=0.05`）但月供使 `DTI > 43%` → 不是瞎砍半额，而是反解出最高可承受额度返回 **`counteroffer`**，并按辖区生成 `ECOA ≤4` 条合规主因（`EU` 强制 `human_review_requestable = true`）。
3. **贷后催收合规锁**（`domains/collections/dpd_guard.py`）：`DPD=20` 逾期账户在 **22:00**（非 8–21 点）、或近 7 天已拨满 **7 次**、或存在 **Cease & Desist** → 确定性直接阻断外呼，不靠人工记规则。
4. **内容风控前置漏斗**（`domains/content_safety/prefilter.py`）：
   - 上传图片哈希撞上本地 `HMA 2.0` 黑库 → **立即 `takedown` 且 `send_to_external_vlm = false`**（绝不把疑似违法图像外发给第三方大模型 API！）；
   - 文本用西里尔字母 + 零宽字符伪装成 `"ver\u200bify yоur sеed phrаse"` → `NFKC` + 同形字折叠后直接被正则拦截 `takedown`；
   - “正常文案 + 高危二维码图片” → 走跨模态**最大危害覆盖**直接下架，而不是被 `±1.5 log_odds` 拉平。

---

## 四、给想改规则的人：实操怎么导入 / 修改规则？

1. **想改现有 YAML 业务规则（L2）**：
   - 编辑 `configs/hard_rules_v1.yaml`（或新增领域专属 YAML），确保：
     - `id` 唯一、`priority` 为唯一整数、`depends_on` 无环（最多 16 层）；
     - `action` 仅限 `approve | step_up_cap | manual_review | reject`；
     - `status: approved` 且 `enabled: true` 才会真实生效（`enabled: false` 或任意条件值为 `null` 则保持休眠）。
   - 保存后网关会按文件 `(mtime_ns, size)` **自动热重载并重新编译 `GoRules ZenEngine`**，无需重启。
2. **想评估/审批挖出的候选规则（L4）**：
   - 通过 `POST /v1/risk/rule-candidates/import-archive` 显式导入 `eval_harness.db` 中处于 `pending_human_approval` 的草案；
   - 经 `risk_officer` 身份调 `POST /v1/risk/rule-candidates/{rule_id}/decide` 做 `approved` 或 `rejected`——一旦决定，触发器永久锁死不可篡改（要改就升新版本）。
3. **想接新数据集**：
   - 绝不要改 `decision_core.py` 的硬不变量；在 `configs/datasets/<id>.yaml` 新建一份 `DatasetManifest`，用 `riskguard ingest / validate / split / train` 跑通即可。

> **诚实补充（当前 `frozen_policy_m6_v2.json` 备注）**：这份冻结文件自己如实记录了 `policy_constraint_violated: true`、`rej_precision_target_met: false`——意思是 `M6` 上按 `5:1` 成本比切出的自动拒件点未能同时满足 `min_precision_reject >= 50%` 的约束，系统选择**诚实打标而不是偷偷改门限放水**。
