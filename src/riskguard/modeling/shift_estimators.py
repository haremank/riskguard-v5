"""Label-shift prior estimation (MLLS EM) & clipped covariate density-ratio weights with ESS guard.

References:
- Saerens, Latinne, Decaestecker (2002): EM algorithm for prior probability shift.
- Alexandari, Kundaje, Shrikumar (ICML 2020): Maximum Likelihood with Bias-Corrected Calibration (MLLS).
- Tibshirani et al. (NeurIPS 2019): Conformal Prediction under Covariate Shift (importance weights + ESS).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MLLSResult:
    source_prior: float
    target_prior: float
    iterations: int
    converged: bool
    prior_ratio: float
    odds_ratio_gamma: float


def estimate_target_prior_mlls(
    p_source_cal: np.ndarray,
    p_target_unlabeled: np.ndarray,
    *,
    pi_source: float | None = None,
    max_iter: int = 500,
    tol: float = 1e-8,
    eps: float = 1e-6,
) -> MLLSResult:
    """Estimate unlabeled target fraud prior pi_t via Saerens-Latinne-Decaestecker / MLLS EM.

    Assumes calibrated source posteriors p_s(y=1 | x) and pure label shift P_t(x|y) = P_s(x|y).
    Never reads target labels y_t.
    """
    p_t = np.asarray(p_target_unlabeled, dtype=np.float64)
    if p_t.size == 0 or not np.all(np.isfinite(p_t)):
        raise ValueError("p_target_unlabeled must be non-empty and finite")
    p_t = np.clip(p_t, eps, 1.0 - eps)
    if pi_source is None:
        p_s = np.asarray(p_source_cal, dtype=np.float64)
        if p_s.size == 0 or not np.all(np.isfinite(p_s)):
            raise ValueError("p_source_cal must be non-empty and finite when pi_source is omitted")
        pi_s = float(np.mean(np.clip(p_s, eps, 1.0 - eps)))
    else:
        pi_s = float(pi_source)
        if not math.isfinite(pi_s):
            raise ValueError("pi_source must be finite")
    pi_s = min(max(pi_s, eps), 1.0 - eps)

    pi_hat = pi_s
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        num = (pi_hat / pi_s) * p_t
        den = num + ((1.0 - pi_hat) / (1.0 - pi_s)) * (1.0 - p_t)
        q_t = num / np.maximum(den, eps)
        pi_next = float(np.clip(np.mean(q_t), eps, 1.0 - eps))
        if abs(pi_next - pi_hat) < tol:
            pi_hat = pi_next
            converged = True
            break
        pi_hat = pi_next

    src_odds = pi_s / max(1.0 - pi_s, eps)
    tgt_odds = pi_hat / max(1.0 - pi_hat, eps)
    return MLLSResult(
        source_prior=round(pi_s, 6),
        target_prior=round(pi_hat, 6),
        iterations=it,
        converged=converged,
        prior_ratio=round(pi_hat / max(pi_s, eps), 4),
        odds_ratio_gamma=round(tgt_odds / max(src_odds, eps), 4),
    )


def reweight_posteriors_mlls(
    p_source_model: np.ndarray,
    *,
    pi_source: float,
    pi_target: float,
    eps: float = 1e-6,
) -> np.ndarray:
    """Apply exact Bayes prior-odds shift correction to calibrated probabilities."""
    p = np.clip(np.asarray(p_source_model, dtype=np.float64), eps, 1.0 - eps)
    pi_s = min(max(float(pi_source), eps), 1.0 - eps)
    pi_t = min(max(float(pi_target), eps), 1.0 - eps)
    num = (pi_t / pi_s) * p
    den = num + ((1.0 - pi_t) / (1.0 - pi_s)) * (1.0 - p)
    return np.clip(num / np.maximum(den, eps), 0.0, 1.0)


def compute_effective_sample_size(weights: np.ndarray) -> tuple[float, float]:
    """Return Kish's Effective Sample Size (ESS, ESS ratio in [0, 1])."""
    w = np.asarray(weights, dtype=np.float64)
    w = w[np.isfinite(w) & (w > 0)]
    if w.size == 0:
        return 0.0, 0.0
    s1 = float(np.sum(w))
    s2 = float(np.sum(w * w))
    ess = (s1 * s1) / max(s2, 1e-12)
    return ess, ess / float(w.size)


def density_ratio_weights_from_domain_prob(
    p_domain_is_target: np.ndarray,
    *,
    clip_low: float = 0.2,
    clip_high: float = 5.0,
    min_ess_ratio: float = 0.20,
    min_raw_ess_ratio: float = 0.05,
    eps: float = 1e-4,
) -> dict[str, Any]:
    """Convert adversarial domain classifier probabilities P(T=1|x) to clipped w(x)=P(T|x)/P(S|x).

    Checks BOTH unclipped `raw_ess_ratio < min_raw_ess_ratio` AND clipped `clipped_ess_ratio < min_ess_ratio`
    so clipping `[0.2, 5.0]` can never silently mask extreme covariate shift.
    """
    pd_raw = np.asarray(p_domain_is_target, dtype=np.float64)
    if pd_raw.size == 0 or not np.all(np.isfinite(pd_raw)):
        raise ValueError("p_domain_is_target must be non-empty and finite")
    pd_ = np.clip(pd_raw, eps, 1.0 - eps)
    raw_w = pd_ / (1.0 - pd_)
    raw_w = raw_w / max(float(np.mean(raw_w)), eps)
    raw_ess, raw_ess_ratio = compute_effective_sample_size(raw_w)

    clipped = np.clip(raw_w, clip_low, clip_high)
    clipped = clipped / max(float(np.mean(clipped)), eps)
    clip_ess, clip_ess_ratio = compute_effective_sample_size(clipped)

    raw_guard_triggered = bool(raw_ess_ratio < min_raw_ess_ratio or not math.isfinite(raw_ess_ratio))
    clip_guard_triggered = bool(clip_ess_ratio < min_ess_ratio or not math.isfinite(clip_ess_ratio))
    guard_triggered = raw_guard_triggered or clip_guard_triggered
    effective_w = np.ones_like(clipped) if guard_triggered else clipped
    return {
        "weights": effective_w,
        "raw_ess": round(raw_ess, 2),
        "raw_ess_ratio": round(raw_ess_ratio, 4),
        "clipped_ess": round(clip_ess, 2),
        "clipped_ess_ratio": round(clip_ess_ratio, 4),
        "clip_bounds": [clip_low, clip_high],
        "min_ess_ratio_guard": min_ess_ratio,
        "min_raw_ess_ratio_guard": min_raw_ess_ratio,
        "raw_ess_guard_triggered": raw_guard_triggered,
        "ess_guard_triggered_fallback": guard_triggered,
        "fallback_mode": "CONSERVATIVE_SAFE_MODE" if guard_triggered else "WEIGHTED_OK",
        "recommended_action": (
            "DISABLE_WEIGHTING_FALLBACK_CONSERVATIVE_ACI" if raw_guard_triggered else ("FALLBACK_UNWEIGHTED" if clip_guard_triggered else "KEEP_WEIGHTED_OVERLAY")
        ),
    }
