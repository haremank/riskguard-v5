# ECOA / Regulation B Less Discriminatory Alternative (LDA) Memo (`v7.2.0`)

> **Status**: Technical evidence brief for Legal / Fair-Lending Counsel review (NOT legal advice). All metrics trace directly to `reports/v23_fairness_pareto_m7.json` and `reports/m7_blind_test_result.json`.

## 1. Hard Compliance Boundary

- **Prohibited in production**: Group-specific thresholds conditioned on `customer_age >= 50` (disparate treatment prohibition under US **ECOA / Regulation B, `12 CFR 1002`**). Hardt Equalized Odds thresholds are retained **strictly as an offline theoretical Pareto bound** (`FPR_Ratio=1.1691`, `-0.70 pp` recall).
- **Errata**: Supersedes earlier wording in `docs/RISK_COMMITTEE_MEMO.md` that mentioned potential committee sign-off on group-specific post-processing.

## 2. Measured Single-Threshold LDA Diagnostics (BAF `M7`, `n=96,843`)

| Variant (Single Unified Threshold) | ROC-AUC | PR-AUC | `FPR_Ratio (50+/<50)` | `<=1.25` Band? | Deployable? |
| --- | :---: | :---: | :---: | :---: | :---: |
| `unified_baseline_m7` (`M4–M5` cal `τ=0.0461`) | `0.889724` | `0.202007` | `2.5465` | `False` | Reference |
| `baseline_no_age` (retrained without `customer_age`) | `0.892619` | `0.207842` | `2.5054` | `False` | Yes |
| `prune_top2_proxies` (drop top-2 age proxies) | `0.884035` | `0.179169` | `2.3610` | `False` | Yes |
| `prune_top4_proxies` (drop top-4 age proxies) | `0.880238` | `0.174890` | `2.4627` | `False` | Yes |
| `prune_top2_plus_reweight_old_good_1.6_diag` | `0.882655` | `0.179377` | `2.1638` | `False` | **Diagnostic only** (requires legal review) |

*(Note: `m7_blind_test_result.json` oracle `@5% FPR` reports `no_age FPR_Ratio=2.3250` vs `with_age=3.1991`; policy operating point `rev+rej` is `2.7544`.)*

## 3. Why Single-Threshold Parity Fails Here (Impossibility Context)

In BAF `M0–M3`, `customer_age >= 50` carries a **`3.04×` higher baseline fraud rate** (`2.110%` vs `0.695%`). By Chouldechova (2017), unequal base rates make simultaneous calibration and FPR parity mathematically infeasible under a single threshold.

## 4. Operational Mitigation & Legal Counsel Sign-Off Checklist

1. Replace harsh auto-rejects in borderline bands with **low-friction `step_up_cap`** verification (tracking disparate dropout separately).
2. Expand formal LDA search strictly on `M0–M6` (never tuning on locked `M7`) prior to full production deployment.
3. Verify **Adverse Action Notice** reason codes strip `customer_age`, `income`, `employment_status`, and sensitive socioeconomic proxies (`verifier.py` enforces this fail-closed).
4. Obtain written **Fair Lending Counsel sign-off** documenting business necessity and legitimate nondiscriminatory basis before enabling automated declines.
