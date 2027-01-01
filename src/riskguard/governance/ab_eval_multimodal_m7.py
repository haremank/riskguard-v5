"""Flagship 2x2 Information-Asymmetry Benchmark on M7 Borderline Cohort (n=200: 50 fraud / 150 good).

DATA REGIME: `real_baf_tabular_plus_semi_synthetic_appeal_text`
Tests the core hypothesis:
- When MI(Y; Text | X_tab) == 0 (tabular-only), LLM Skeptic yields negative or zero ROI.
- When MI(Y; Text | X_tab) > 0 (unstructured appeal/KYC evidence contains cross-field contradictions
  or verified mitigating signals invisible to tabular features), bounded log-odds LLM triage
  adds statistically significant ROC-AUC / PR-AUC / cost reduction over both Arm 0 (0-LLM tabular)
  and Arm 3 (TF-IDF + Logistic Regression non-LLM text baseline).

Four Arms:
- Arm 0: Tabular deterministic (LightGBM + Platt, 0-LLM)
- Arm 1: Tabular-only + Live-LLM Skeptic (high-power replication of negative control)
- Arm 2: Tabular + semi-synthetic appeal/KYC text + bounded log-odds LLM (TriageEvidenceVerdict)
- Arm 3: Tabular + semi-synthetic appeal/KYC text + TF-IDF LogisticRegression (non-LLM baseline)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import time
from datetime import UTC, datetime
from typing import Any

import httpx
import numpy as np
import polars as pl
from pydantic import ValidationError
from scipy.stats import hypergeom
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from riskguard.config import REPO_ROOT, load_yaml
from riskguard.data.shared_features import extract_features_and_label
from riskguard.gateway.decision_core import PolicyParams
from riskguard.modeling.challenger import MonotoneLightGBMChallenger
from riskguard.modeling.eval_frontier import apply_policy_batch
from riskguard.modeling.scorecard import PDOScorecard
from riskguard.triage.schemas import TriageEvidenceVerdict, apply_bounded_log_odds


def _strip_fences(txt: str) -> str:
    s = txt.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else s


def _build_semi_synthetic_case_text(
    rng: np.random.Generator,
    *,
    y_true: int,
    tab_row: dict[str, Any],
    case_idx: int,
) -> tuple[str, str]:
    """Generate realistic semi-synthetic appeal/KYC text explicitly marked as synthetic evidence.

    Mix (as specified in blueprint):
    - ~30% consistent mitigating evidence (primarily good applicants, small ambiguity)
    - ~30% cross-field contradiction / identity risk clues (primarily fraud applicants, small noise)
    - ~40% uninformative boilerplate / noise text
    Also varies phrasing carefully so simple keyword bag-of-words isn't trivially perfect.
    """
    income = float(tab_row.get("income") or 0.5)
    emp = str(tab_row.get("employment_status") or "CA")
    foreign = int(tab_row.get("foreign_request") or 0)
    age = int(tab_row.get("customer_age") or 35)
    home = str(tab_row.get("housing_status") or "BB")
    draw = float(rng.random())

    declared_city_pair = [("Austin", "Denver"), ("Bristol", "Leeds"), ("Seattle", "Phoenix"), ("Dublin", "Cork")]
    c1, c2 = declared_city_pair[case_idx % len(declared_city_pair)]

    if y_true == 1:
        # 55% subtle cross-field contradiction, 35% generic noise, 10% misleading plausible note
        if draw < 0.55:
            variant = case_idx % 3
            if variant == 0:
                return (
                    (f"Applicant note: 'Working full-time at Northgate Logistics since 2018.' "
                    f"KYC OCR excerpt: employer tax record shows zero payroll after 2021; mailing address changed "
                    f"from {c1} to {c2} 48h prior; applicant stated employment_code={emp} but submitted utility bill "
                    f"under a third party surname. Foreign IP flag={foreign}."),
                    "contradiction",
                )
            if variant == 1:
                return (
                    (f"Support ticket: 'Urgent card issuance needed while relocating.' "
                    f"Verification log: submitted birth-year implies age {age - 14}, conflicting with profile age {age}. "
                    f"Callback phone carrier classified as prepaid VoIP registered yesterday; residential status "
                    f"recorded as {home} yet lease screenshot uses stock watermark metadata."),
                    "contradiction",
                )
            return (
                (f"Appeal memo: 'Requesting limit increase for business travel.' "
                f"Cross-check excerpt: stated annual income band implies ~3.2x profile tier ({income:.2f}), "
                f"with deposit history showing round-amount pass-through transfers returned twice in 30 days "
                f"and two mismatched government ID corner stamps."),
                "contradiction",
            )
        if draw < 0.90:
            return (
                (f"Appeal note: 'Please re-review my application, I entered all information carefully "
                f"and would appreciate a quick update. Standard account usage expected for monthly bills "
                f"and online purchases in {c1}.'"),
                "noise",
            )
        return (
            (f"Applicant memo: 'Previously held a savings account with another branch and submitted "
            f"a scanned letter regarding recent relocation to {c2}.' Note: document issuer phone could not be reached yet."),
            "ambiguous_plausible",
        )
    else:
        # Good applicant: 50% consistent mitigating evidence, 40% noise, 10% messy-but-benign contradiction-like wording
        if draw < 0.50:
            variant = case_idx % 3
            if variant == 0:
                return (
                    (f"Appeal memo: 'Submitted payroll confirmation after job change.' "
                    f"KYC OCR excerpt: verified employer direct deposit matches declared income tier ({income:.2f}) "
                    f"across the last 6 consecutive months; government ID expiration, DOB (age {age}), and residential "
                    f"address in {c1} align with utility record (status={home})."),
                    "mitigating",
                )
            if variant == 1:
                return (
                    (f"Support ticket: 'Currently traveling abroad on a conference assignment (foreign_request={foreign}).' "
                    f"Verification log: corporate travel authorization verified via SSO callback, device fingerprint "
                    f"matches a 2-year existing debit relationship, and prior account history shows zero returned items."),
                    "mitigating",
                )
            return (
                ("KYC note: 'Married name updated on new email address.' "
                "Registry check: county marriage certificate matches former and current surnames, "
                "bank reference confirms 4-year good standing, and biometric liveness passed on first attempt."),
                "mitigating",
            )
        if draw < 0.90:
            return (
                (f"Appeal note: 'Checking on my application status. I plan to use this account for regular "
                f"household expenses and direct deposit. Let me know if additional paperwork is needed in {c2}.'"),
                "noise",
            )
        return (
            (f"Support ticket: 'Address mismatch appeared because I recently moved from {c1} to {c2} last week "
            f"and updated my driver's license online; waiting on paper utility bill. Employment code {emp} unchanged.'"),
            "benign_discrepancy",
        )


_SYS_TAB_ONLY = """You are a conservative credit/fraud Skeptic reviewer receiving ONLY structured tabular signals (NO text).
Return STRICT JSON ONLY:
{"evidence_direction":"aggravating|mitigating|contradictory|insufficient","log_odds_delta":<float -1.5..1.5>,"reason_code":"VERIFIED_INCOME_MATCH|TRAVEL_NOTICE_CONFIRMED|CROSS_FIELD_CONTRADICTION|STOLEN_IDENTITY_INDICATOR|FABRICATED_DOCUMENT_CLUE|NO_ACTIONABLE_SIGNAL","confidence":<float 0..1>,"contradiction_fields":[]}
No markdown."""

_SYS_MULTIMODAL = """You are a fraud triage analyst reviewing structured risk signals AND an unstructured appeal/KYC excerpt.
Look specifically for cross-field contradictions (employer/DOB/income/address/ID mismatches) OR verified mitigating evidence (matched payroll/corporate travel/name-change certificate/tenure).
If the text is uninformative boilerplate noise, return evidence_direction="insufficient" and log_odds_delta=0.0.
Return STRICT JSON ONLY:
{"evidence_direction":"aggravating|mitigating|contradictory|insufficient","log_odds_delta":<float in [-1.5, 1.5], positive raises fraud risk, negative lowers fraud risk>,"reason_code":"VERIFIED_INCOME_MATCH|TRAVEL_NOTICE_CONFIRMED|CROSS_FIELD_CONTRADICTION|STOLEN_IDENTITY_INDICATOR|FABRICATED_DOCUMENT_CLUE|NO_ACTIONABLE_SIGNAL","confidence":<float 0..1>,"contradiction_fields":[<short field names>]}
No markdown."""


def _call_verdict_llm(
    client: httpx.Client,
    *,
    base_url: str,
    model: str,
    system_prompt: str,
    user_payload: dict[str, Any],
    api_key: str | None = None,
) -> tuple[TriageEvidenceVerdict, dict[str, Any]]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    t0 = time.perf_counter()
    resp = client.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers=headers,
        json={
            "model": model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
        },
        timeout=45.0,
    )
    resp.raise_for_status()
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    body = resp.json()
    usage = body.get("usage") or {}
    content = _strip_fences(str(body["choices"][0]["message"]["content"] or ""))
    parsed = json.loads(content)
    verdict = TriageEvidenceVerdict.model_validate(parsed)
    meta = {
        "latency_ms": lat_ms,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
    }
    return verdict, meta


def _eval_binary_arm(y: np.ndarray, p: np.ndarray, *, cost_ratios: tuple[int, ...] = (10, 20, 50)) -> dict[str, Any]:
    roc = float(roc_auc_score(y, p))
    pr = float(average_precision_score(y, p))
    out: dict[str, Any] = {
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr, 4),
        "costs_at_bayes_tau": {},
    }
    for r in cost_ratios:
        tau = 1.0 / (1.0 + r)
        pred = p >= tau
        tp = int(np.sum((y == 1) & pred))
        fp = int(np.sum((y == 0) & pred))
        fn = int(np.sum((y == 1) & (~pred)))
        tn = int(np.sum((y == 0) & (~pred)))
        p_hg = float(hypergeom.cdf(tp, len(y), int(y.sum()), int(pred.sum()))) if int(pred.sum()) > 0 else 1.0
        out["costs_at_bayes_tau"][f"{r}_to_1"] = {
            "tau": round(tau, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "recall": round(tp / max(tp + fn, 1), 4),
            "fpr": round(fp / max(fp + tn, 1), 4),
            "normalized_cost": round((r * fn + fp) / len(y), 4),
            "hypergeom_left_tail_p": round(p_hg, 6),
        }
    return out


def run_multimodal_2x2(
    *,
    llm_mode: str = "live",
    base_url: str | None = None,
    model: str = "wb/deepseek-v4.1-flash",
    n_fraud: int = 50,
    n_good: int = 150,
    out_path: pathlib.Path | None = None,
    corpus_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    fp = json.loads((REPO_ROOT / "reports" / "frozen_policy_m6.json").read_text(encoding="utf-8"))
    policy_cfg = load_yaml("configs/split_policy.yaml")
    rule_cfg = load_yaml("configs/hard_rules_v1.yaml")
    pq = REPO_ROOT / policy_cfg["dataset"]["path"]

    champ = PDOScorecard.load(REPO_ROOT / fp["champion_path"])
    chall = MonotoneLightGBMChallenger.load(REPO_ROOT / fp["challenger_dir"])
    policy = PolicyParams(
        tau_rej=float(fp["tau_rej"]),
        tau_rev=float(fp["tau_rev"]),
        tau_step=float(fp["tau_step"]),
        q0=float(fp["q0"]),
        q1=float(fp["q1"]),
        min_product_limit=float(fp["min_product_limit"]),
        step_up_limit_multiplier=float(fp["step_up_limit_multiplier"]),
        model_version=str(fp["model_version"]),
        policy_version=str(fp["policy_version"]),
        prompt_version=str(fp["prompt_version"]),
    )

    df_m7 = pl.read_parquet(pq).filter(pl.col("month") == 7)
    X_m7, y_m7 = extract_features_and_label(df_m7, include_protected=False)
    p_champ_m7 = champ.predict_proba_batch(X_m7)
    p_chall_m7 = chall.predict_proba_batch(X_m7)
    acts_m7, csets_m7, _ = apply_policy_batch(X_m7, p_champ_m7, p_chall_m7, rule_cfg, policy)

    # Borderline tiers: step_up_cap + manual_review
    border_mask = (acts_m7 == "step_up_cap") | (acts_m7 == "manual_review")
    fraud_idx = np.where(border_mask & (y_m7 == 1))[0]
    good_idx = np.where(border_mask & (y_m7 == 0))[0]
    rng = np.random.default_rng(20270102)
    pick_f = rng.choice(fraud_idx, size=min(n_fraud, len(fraud_idx)), replace=False)
    pick_g = rng.choice(good_idx, size=min(n_good, len(good_idx)), replace=False)
    all_idx = np.concatenate([pick_f, pick_g])
    rng.shuffle(all_idx)

    raw_dicts = df_m7.to_dicts()
    cases: list[dict[str, Any]] = []
    for k, ri in enumerate(all_idx.tolist()):
        row = raw_dicts[ri]
        text, text_kind = _build_semi_synthetic_case_text(rng, y_true=int(y_m7[ri]), tab_row=row, case_idx=k)
        cases.append({
            "case_id": f"mm7_{k:03d}",
            "y_true": int(y_m7[ri]),
            "base_prob": round(float(p_chall_m7[ri]), 6),
            "tier": str(acts_m7[ri]),
            "conformal_set": str(csets_m7[ri]),
            "text_kind_ground_truth": text_kind,
            "appeal_kyc_text": text,
            "tabular_signals": {
                "challenger_prob": round(float(p_chall_m7[ri]), 4),
                "champion_prob": round(float(p_champ_m7[ri]), 4),
                "conformal_set": str(csets_m7[ri]),
                "tier": str(acts_m7[ri]),
                "income_decile": round(float(row.get("income") or 0.0), 2),
                "foreign_request": int(row.get("foreign_request") or 0),
                "device_distinct_emails_8w": int(row.get("device_distinct_emails_8w") or 0),
                "name_email_similarity": round(float(row.get("name_email_similarity") or 0.0), 3),
                "velocity_6h": round(float(row.get("velocity_6h") or 0.0), 1),
                "credit_risk_score": int(row.get("credit_risk_score") or 0),
            },
        })

    # Freeze semi-synthetic text corpus JSONL + SHA-256
    c_path = corpus_path or (REPO_ROOT / "reports" / "artifacts" / "v23_multimodal_m7_corpus.jsonl")
    c_path.parent.mkdir(parents=True, exist_ok=True)
    corpus_bytes = ("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n").encode("utf-8")
    c_path.write_bytes(corpus_bytes)
    corpus_sha = hashlib.sha256(corpus_bytes).hexdigest()

    y_arr = np.asarray([c["y_true"] for c in cases], dtype=np.int64)
    p0_arr = np.asarray([c["base_prob"] for c in cases], dtype=np.float64)
    texts = [c["appeal_kyc_text"] for c in cases]

    # Arm 3: Out-of-fold TF-IDF + LogisticRegression combined with base logit (non-LLM text baseline!)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p3_arr = np.empty_like(p0_arr)
    for tr_i, te_i in skf.split(np.zeros(len(y_arr)), y_arr):
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=300, sublinear_tf=True)
        Xt_tr = vec.fit_transform([texts[i] for i in tr_i])
        Xt_te = vec.transform([texts[i] for i in te_i])
        clf_t = LogisticRegression(C=2.0, max_iter=500).fit(Xt_tr, y_arr[tr_i])
        # Stack base logit + text log-odds delta via tiny ridge LR
        text_prob_tr = np.clip(clf_t.predict_proba(Xt_tr)[:, 1], 1e-4, 1 - 1e-4)
        text_prob_te = np.clip(clf_t.predict_proba(Xt_te)[:, 1], 1e-4, 1 - 1e-4)
        base_logit_tr = np.log(np.clip(p0_arr[tr_i], 1e-5, 1 - 1e-5) / (1.0 - np.clip(p0_arr[tr_i], 1e-5, 1e-5)))
        base_logit_te = np.log(np.clip(p0_arr[te_i], 1e-5, 1 - 1e-5) / (1.0 - np.clip(p0_arr[te_i], 1e-5, 1e-5)))
        txt_logit_tr = np.log(text_prob_tr / (1.0 - text_prob_tr))
        txt_logit_te = np.log(text_prob_te / (1.0 - text_prob_te))
        stack = LogisticRegression(C=1.0).fit(
            np.column_stack([base_logit_tr, txt_logit_tr]), y_arr[tr_i]
        )
        p3_arr[te_i] = stack.predict_proba(np.column_stack([base_logit_te, txt_logit_te]))[:, 1]

    # Arm 1 & Arm 2 via Live-LLM (OpenAI-compatible endpoint)
    p1_arr = np.copy(p0_arr)
    p2_arr = np.copy(p0_arr)
    arm1_stats = {"calls": 0, "errors": 0, "schema_fails": 0, "tokens": 0, "lats": [], "deltas": []}
    arm2_stats = {"calls": 0, "errors": 0, "schema_fails": 0, "tokens": 0, "lats": [], "deltas": []}

    eff_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "").strip()
    if llm_mode == "live":
        if not eff_url:
            raise ValueError("Live mode requires --base-url or OPENAI_BASE_URL")
        api_key = os.environ.get("OPENAI_API_KEY", "").strip() or None
        with httpx.Client() as client:
            for i, c in enumerate(cases):
                # Arm 1: tabular-only
                arm1_stats["calls"] += 1
                try:
                    v1, m1 = _call_verdict_llm(
                        client,
                        base_url=eff_url,
                        model=model,
                        system_prompt=_SYS_TAB_ONLY,
                        user_payload={"tabular_signals": c["tabular_signals"]},
                        api_key=api_key,
                    )
                    p1_arr[i] = apply_bounded_log_odds(c["base_prob"], v1.log_odds_delta)
                    arm1_stats["lats"].append(m1["latency_ms"])
                    arm1_stats["tokens"] += m1["prompt_tokens"] + m1["completion_tokens"]
                    arm1_stats["deltas"].append(v1.log_odds_delta)
                except (ValidationError, json.JSONDecodeError, ValueError, TypeError):
                    arm1_stats["schema_fails"] += 1
                    arm1_stats["errors"] += 1
                except (httpx.HTTPError, TimeoutError, OSError, KeyError, IndexError):
                    arm1_stats["errors"] += 1

                # Arm 2: tabular + semi-synthetic appeal/KYC text
                arm2_stats["calls"] += 1
                try:
                    v2, m2 = _call_verdict_llm(
                        client,
                        base_url=eff_url,
                        model=model,
                        system_prompt=_SYS_MULTIMODAL,
                        user_payload={
                            "tabular_signals": c["tabular_signals"],
                            "appeal_kyc_excerpt": c["appeal_kyc_text"],
                        },
                        api_key=api_key,
                    )
                    p2_arr[i] = apply_bounded_log_odds(c["base_prob"], v2.log_odds_delta)
                    arm2_stats["lats"].append(m2["latency_ms"])
                    arm2_stats["tokens"] += m2["prompt_tokens"] + m2["completion_tokens"]
                    arm2_stats["deltas"].append(v2.log_odds_delta)
                except (ValidationError, json.JSONDecodeError, ValueError, TypeError):
                    arm2_stats["schema_fails"] += 1
                    arm2_stats["errors"] += 1
                except (httpx.HTTPError, TimeoutError, OSError, KeyError, IndexError):
                    arm2_stats["errors"] += 1

    # Text composition summary
    kind_counts: dict[str, int] = {}
    for c in cases:
        k = c["text_kind_ground_truth"]
        kind_counts[k] = kind_counts.get(k, 0) + 1

    def _summarize_stats(st: dict[str, Any]) -> dict[str, Any]:
        return {
            "calls": st["calls"],
            "errors": st["errors"],
            "schema_validation_fails": st["schema_fails"],
            "total_tokens": st["tokens"],
            "latency_p50_ms": round(float(np.percentile(st["lats"], 50)), 2) if st["lats"] else None,
            "latency_p95_ms": round(float(np.percentile(st["lats"], 95)), 2) if st["lats"] else None,
            "mean_abs_log_odds_delta": round(float(np.mean(np.abs(st["deltas"]))), 4) if st["deltas"] else 0.0,
        }

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "data_regime": "real_baf_tabular_plus_semi_synthetic_appeal_text",
        "llm_mode": f"live_openai_compatible:{model}" if llm_mode == "live" else "offline_no_llm",
        "corpus_sha256": corpus_sha,
        "sample_design": {
            "n_total": len(cases),
            "n_fraud": int(y_arr.sum()),
            "n_good": int((y_arr == 0).sum()),
            "fraud_rate": round(float(y_arr.mean()), 4),
            "text_kind_counts": kind_counts,
        },
        "honest_boundary": (
            "Tabular features & fraud labels come strictly from BAF M7 borderline tiers (step_up_cap + manual_review). "
            "Appeal/KYC excerpts are semi-synthetic controlled evidence (frozen SHA-256 JSONL) to test the 2x2 "
            "information-asymmetry hypothesis: whether bounded log-odds LLM triage adds real value ONLY when "
            "unstructured text carries signal beyond tabular features. No claim of real-world appeal corpus accuracy."
        ),
        "arms": {
            "arm0_tabular_deterministic": _eval_binary_arm(y_arr, p0_arr),
            "arm1_tabular_plus_llm_neg_control": {
                **_eval_binary_arm(y_arr, p1_arr),
                "llm_telemetry": _summarize_stats(arm1_stats),
            },
            "arm2_multimodal_bounded_log_odds_llm": {
                **_eval_binary_arm(y_arr, p2_arr),
                "llm_telemetry": _summarize_stats(arm2_stats),
            },
            "arm3_multimodal_tfidf_lr_oof": _eval_binary_arm(y_arr, p3_arr),
        },
    }
    dest = out_path or (REPO_ROOT / "reports" / "v23_multimodal_2x2_m7.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-mode", choices=["live", "offline"], default="live")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default="wb/deepseek-v4.1-flash")
    ap.add_argument("--n-fraud", type=int, default=50)
    ap.add_argument("--n-good", type=int, default=150)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args()
    rep = run_multimodal_2x2(
        llm_mode=args.llm_mode,
        base_url=args.base_url,
        model=args.model,
        n_fraud=args.n_fraud,
        n_good=args.n_good,
        out_path=args.out,
    )
    print(f"MULTIMODAL_2X2_OK mode={rep['llm_mode']} n={rep['sample_design']['n_total']} sha={rep['corpus_sha256'][:12]}")
    for name, data in rep["arms"].items():
        c20 = data["costs_at_bayes_tau"]["20_to_1"]["normalized_cost"]
        print(f"  {name}: ROC={data['roc_auc']} PR={data['pr_auc']} cost20={c20}")
