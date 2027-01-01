# METRICS_SPEC.md — 指标定义自证契约（已由 `M4/M6/M7` 真实 JSON 完整回填）

> 目的：杜绝面试被追问「这个指标分子分母是什么、有没有泄露测试集、基线是谁」时答不上来。全部数字均可由 `reports/*.json` 一一溯源。

| 指标名 | 精确公式（分子 / 分母） | 评估分片 | 基线对比 | 实测值 |
| --- | --- | :---: | --- | :---: |
| `PR-AUC` | Average Precision（精确率-召回率曲线下面积） | `M7` 单次盲测 | Champion PDO LR (`0.180872`) | **`0.202007`**（Challenger `no_age`, `+11.7%`） |
| `KS` | $\max_{\tau} \|\text{TPR}(\tau) - \text{FPR}(\tau)\|$ | `M7` 单次盲测 | Champion PDO LR (`0.618616`) | **`0.623526`** |
| `Recall@1%FPR / 5%FPR` | 固定 $\text{FPR}\le 1\% \text{ 或 } 5\%$ 下的 $\text{TP}/(\text{TP}+\text{FN})$ | `M7` 单次盲测 | Champion (`23.60% / 53.15%`) | **`25.98% / 55.60%`**（E1 随机 `M0–M6` vs OOT `M6` 5%FPR：`53.26%` vs `51.03%`） |
| `Alerts per Fraud Caught` | $1 / \text{Precision@K} = (\text{TP}_K + \text{FP}_K) / \text{TP}_K$（`K=2%`） | `M6` 锁定 / `M7` 盲测 | Champion Top-2% (`4.39`) | **`4.18`**（`M7` Top-2%）；运行点 `rev+rej` **`4.61`**（`flag=2.22%`） |
| `离线 ECE` | 等宽 15 箱 $\sum_b \frac{n_b}{N}\|\text{acc}_b - \text{conf}_b\|$ | **仅限已标注 `M4/M6`** | 校准前 raw logit (`0.244754`) | **`M4: 0.000534` / `M6: 0.003285`**（均 `<< 0.015`） |
| `CBPE 预估偏差` | $\|\widehat{\text{Metric}}_{\text{CBPE}} - \text{Metric}_{M7}\|$（含 $\pi_{M7}/\pi_{M4}$） | `M7` 解封对账 | 无标签期预估 | `Recall |err|=0.0443` / `FPR |err|=0.0018` / `Prec |err|=0.0854`（`π_M7/π_M4=1.2967`） |
| `Mondrian 少数类覆盖率` | $P(1 \in \mathcal{C}(X) \mid Y=1)$（目标 $\ge 1-\alpha_1=0.90$） | `M7` 单次盲测 | Marginal Split CP (`0.00%`) | **`87.40%`**（`M5=90.08%`, `M6=90.90%`；`M7` 因先验漂移降 `2.6pp`，未回看调参） |
| `公平性 FPR_Ratio` | $\text{FPR}(\text{age}\ge 50) / \text{FPR}(\text{age}<50)$（门限 `≤ 1.25`） | `M7` 单次盲测 | `with_age` (`3.1991`) | **`2.3250`**（`no_age` 5%FPR，降 `27.3%`，但仍 `>1.25` 触发 P2 预警） |
| `Offline-Online Parity` | $\max_i \|\hat{p}_{\text{offline}}(x_i) - \hat{p}_{\text{online}}(x_i)\|$（1,000 条回放） | `M7` 子集回放 | 目标 `< 1e-6` | **`4.99e-11`**（概率）/ **`5.00e-9`**（评分卡分），`0` 不一致 |
| `Agent pass@1 / pass^3` | 连续 3 次满足 `verifier` 通过 + 动作一致 + 条款集合一致 | 10 案 × 3 次（合并 20 案，实跑 `openai-compatible-endpoint`） | `prompt-triage-v1` (`0.80 / 0.80`, `P95=3.52s`) | **`prompt-triage-v2: 1.00 / 1.00`**（`E3=20/20=1.00`, `44,225/9,282 tok`, **`P50=1.69s / P95=2.67s`**，红队 `10/10`） |
| `Agent verifier 拦截率` | 被 Fail-Closed 拦截的篡改/越权用例数 / 总红队用例数 | 10 题红队集 | 无护栏基线 | **`10/10`（`100.0%`）** |
