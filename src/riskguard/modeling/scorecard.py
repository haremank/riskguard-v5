"""Champion Model: Unweighted optbinning PDO Logistic Regression Scorecard (Good/Bad WOE)."""
from __future__ import annotations

import inspect
import json
import math
import pathlib
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from optbinning import OptimalBinning
from sklearn.linear_model import LogisticRegression


def _make_logreg(*, c_reg: float, **kwargs: Any) -> LogisticRegression:
    """Version-compatible LogisticRegression factory (alpha= on sklearn>=1.10, C= on 1.5-1.9)."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=1.0 / c_reg, **kwargs)
    return LogisticRegression(C=c_reg, **kwargs)

from riskguard.data.shared_features import CATEGORICAL_COLS, SENSITIVE_REASON_CODE_COLS

MISSING_KEY = "__MISSING__"


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    z_arr = np.clip(np.asarray(z, dtype=np.float64), -35.0, 35.0)
    out = 1.0 / (1.0 + np.exp(-z_arr))
    return float(out) if np.ndim(z) == 0 else out


@dataclass(frozen=True)
class FeatureBinSpec:
    """Serialized WOE binning specification supporting exact O(1) single-row & batch scoring."""

    feature: str
    dtype: str  # "numerical" | "categorical"
    splits: list[float] | list[list[str]]  # numerical cutpoints or categorical bin groups
    woe_by_bin: dict[str, float]  # bin key ("0", "1", ..., MISSING_KEY) -> Jeffreys smoothed WOE
    iv: float
    good_counts: dict[str, int]
    bad_counts: dict[str, int]
    missing_woe: float
    optbin_status: str

    def map_single_bin_key(self, value: Any) -> str:
        if self.dtype == "numerical":
            if value is None:
                return MISSING_KEY
            fval = float(value)
            if math.isnan(fval):
                return MISSING_KEY
            idx = int(np.searchsorted(np.asarray(self.splits, dtype=np.float64), fval, side="right"))
            return str(idx)
        sval = MISSING_KEY if value is None else str(value)
        if sval == MISSING_KEY:
            return MISSING_KEY
        for idx, group in enumerate(self.splits):
            if sval in group:  # type: ignore[operator]
                return str(idx)
        return MISSING_KEY

    def map_single_woe(self, value: Any) -> float:
        key = self.map_single_bin_key(value)
        return float(self.woe_by_bin.get(key, self.missing_woe))

    def map_batch_woe(self, series: pd.Series) -> np.ndarray:
        if self.dtype == "numerical":
            arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
            is_miss = np.isnan(arr)
            if len(self.splits) == 0:
                idx_arr = np.zeros(len(arr), dtype=np.int64)
            else:
                idx_arr = np.searchsorted(np.asarray(self.splits, dtype=np.float64), arr, side="right")
            out = np.full(len(arr), self.missing_woe, dtype=np.float64)
            valid_pos = np.where(~is_miss)[0]
            for pos in valid_pos:
                out[pos] = float(self.woe_by_bin.get(str(int(idx_arr[pos])), self.missing_woe))
            return out
        vals = series.where(series.notna(), MISSING_KEY).astype(str).to_numpy()
        cat_lookup: dict[str, float] = {}
        for idx, group in enumerate(self.splits):
            w = float(self.woe_by_bin.get(str(idx), self.missing_woe))
            for cat in group:  # type: ignore[union-attr]
                cat_lookup[str(cat)] = w
        return np.array([cat_lookup.get(v, self.missing_woe) for v in vals], dtype=np.float64)


def _compute_jeffreys_woe(
    bin_keys: list[str], y: np.ndarray, smoothing: float = 0.5
) -> tuple[dict[str, float], float, dict[str, int], dict[str, int], float]:
    """Compute Good/Bad WOE = ln(Good%/Bad%) with Jeffreys +0.5 smoothing."""
    good_counts: dict[str, int] = {}
    bad_counts: dict[str, int] = {}
    for k, target in zip(bin_keys, y):
        if target == 0:
            good_counts[k] = good_counts.get(k, 0) + 1
            bad_counts.setdefault(k, 0)
        else:
            bad_counts[k] = bad_counts.get(k, 0) + 1
            good_counts.setdefault(k, 0)

    all_keys = sorted(good_counts.keys())
    n_bins = max(len(all_keys), 1)
    good_tot = float(sum(good_counts.values()))
    bad_tot = float(sum(bad_counts.values()))

    woe_by_bin: dict[str, float] = {}
    iv = 0.0
    for k in all_keys:
        g = good_counts[k]
        b = bad_counts[k]
        good_pct = (g + smoothing) / (good_tot + smoothing * n_bins)
        bad_pct = (b + smoothing) / (bad_tot + smoothing * n_bins)
        woe = math.log(good_pct / bad_pct)
        woe_by_bin[k] = float(woe)
        iv += (good_pct - bad_pct) * woe

    missing_woe = float(woe_by_bin.get(MISSING_KEY, 0.0))
    return woe_by_bin, float(iv), good_counts, bad_counts, missing_woe


def _fit_single_feature_bin(
    col: str,
    series: pd.Series,
    y: np.ndarray,
    *,
    is_categorical: bool,
    smoothing: float,
    max_n_bins: int = 6,
    min_bin_size: float = 0.02,
) -> FeatureBinSpec:
    """Fit OptimalBinning on M0-M3 and recompute exact Jeffreys Good/Bad WOE."""
    if is_categorical:
        x = series.where(series.notna(), MISSING_KEY).astype(str).to_numpy()
        uniq = np.unique(x)
        if len(uniq) <= 1:
            return FeatureBinSpec(
                feature=col, dtype="categorical", splits=[], woe_by_bin={"0": 0.0},
                iv=0.0, good_counts={}, bad_counts={}, missing_woe=0.0, optbin_status="CONSTANT",
            )
        ob = OptimalBinning(
            name=col,
            dtype="categorical",
            solver="mip",
            max_n_bins=min(max_n_bins, len(uniq)),
            min_bin_size=min_bin_size,
            cat_cutoff=0.01,
        )
        ob.fit(x, y)
        splits: list[list[str]] = [[str(c) for c in grp] for grp in ob.splits]
        cat_to_idx = {str(c): str(i) for i, grp in enumerate(splits) for c in grp}
        bin_keys = [MISSING_KEY if v == MISSING_KEY else cat_to_idx.get(v, MISSING_KEY) for v in x]
        woe_by_bin, iv, gc, bc, miss_woe = _compute_jeffreys_woe(bin_keys, y, smoothing=smoothing)
        return FeatureBinSpec(
            feature=col, dtype="categorical", splits=splits, woe_by_bin=woe_by_bin,
            iv=iv, good_counts=gc, bad_counts=bc, missing_woe=miss_woe, optbin_status=str(ob.status),
        )

    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    non_miss = arr[~np.isnan(arr)]
    if non_miss.size == 0 or np.unique(non_miss).size <= 1:
        return FeatureBinSpec(
            feature=col, dtype="numerical", splits=[], woe_by_bin={"0": 0.0},
            iv=0.0, good_counts={}, bad_counts={}, missing_woe=0.0, optbin_status="CONSTANT",
        )
    # Binary flags (0/1) have 2 unique values: split directly at 0.5 for exact interpretable bins.
    if np.unique(non_miss).size == 2:
        vals_sorted = np.sort(np.unique(non_miss))
        num_splits = [float(0.5 * (vals_sorted[0] + vals_sorted[1]))]
        status = "BINARY_EXACT"
    else:
        ob = OptimalBinning(
            name=col,
            dtype="numerical",
            solver="cp",
            max_n_bins=max_n_bins,
            min_bin_size=min_bin_size,
            monotonic_trend="auto_asc_desc",
        )
        ob.fit(arr, y)
        num_splits = [float(s) for s in ob.splits]
        status = str(ob.status)

    is_miss = np.isnan(arr)
    idx_arr = np.searchsorted(np.asarray(num_splits, dtype=np.float64), arr, side="right")
    bin_keys = [MISSING_KEY if m else str(int(i)) for m, i in zip(is_miss, idx_arr)]
    woe_by_bin, iv, gc, bc, miss_woe = _compute_jeffreys_woe(bin_keys, y, smoothing=smoothing)
    return FeatureBinSpec(
        feature=col, dtype="numerical", splits=num_splits, woe_by_bin=woe_by_bin,
        iv=iv, good_counts=gc, bad_counts=bc, missing_woe=miss_woe, optbin_status=status,
    )


class PDOScorecard:
    """Unweighted PDO Logistic Regression Scorecard with strict Good/Bad sign invariants."""

    def __init__(
        self,
        *,
        bin_specs: dict[str, FeatureBinSpec],
        selected_features: list[str],
        intercept: float,
        coefs: dict[str, float],
        base_score: float = 600.0,
        pdo: float = 50.0,
        base_odds_good_to_bad: float = 50.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.bin_specs = bin_specs
        self.selected_features = list(selected_features)
        self.intercept = float(intercept)
        self.coefs = {f: float(coefs[f]) for f in self.selected_features}
        self.base_score = float(base_score)
        self.pdo = float(pdo)
        self.base_odds_good_to_bad = float(base_odds_good_to_bad)
        self.factor = self.pdo / math.log(2.0)
        self.offset = self.base_score - self.factor * math.log(self.base_odds_good_to_bad)
        self.intercept_points = self.offset - self.factor * self.intercept
        self.metadata = metadata or {}

        # Hard invariant: higher Good/Bad WOE MUST lower bad probability => every beta_i < 0!
        bad_betas = {f: b for f, b in self.coefs.items() if not (b < 0.0)}
        if bad_betas:
            raise AssertionError(f"SCORECARD_SIGN_VIOLATION: expected all beta < 0, got {bad_betas}")

    @classmethod
    def fit(
        cls,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        *,
        base_score: float = 600.0,
        pdo: float = 50.0,
        base_odds_good_to_bad: float = 50.0,
        min_iv: float = 0.02,
        jeffreys_smoothing: float = 0.5,
        c_reg: float = 1.0,
        categorical_cols: tuple[str, ...] = CATEGORICAL_COLS,
    ) -> PDOScorecard:
        y = np.asarray(y_train, dtype=np.int64)
        all_specs: dict[str, FeatureBinSpec] = {}
        iv_summary: dict[str, float] = {}
        woe_cols: dict[str, np.ndarray] = {}

        for col in X_train.columns:
            spec = _fit_single_feature_bin(
                col,
                X_train[col],
                y,
                is_categorical=(col in categorical_cols),
                smoothing=jeffreys_smoothing,
            )
            all_specs[col] = spec
            iv_summary[col] = round(spec.iv, 6)
            if spec.iv >= min_iv:
                woe_cols[col] = spec.map_batch_woe(X_train[col])

        if not woe_cols:
            raise ValueError(f"No features met min_iv={min_iv}")

        # Sort candidates by IV descending for deterministic ordering.
        active = sorted(woe_cols.keys(), key=lambda c: (-all_specs[c].iv, c))
        collinearity_dropped: list[dict[str, Any]] = []

        while True:
            if not active:
                raise RuntimeError("All candidate features dropped while enforcing beta < 0")
            W = np.column_stack([woe_cols[c] for c in active])
            # HARD RULE: NEVER use class_weight='balanced'!
            lr = _make_logreg(
                c_reg=c_reg,
                solver="lbfgs",
                max_iter=1000,
                class_weight=None,
            )
            lr.fit(W, y)
            assert lr.class_weight is None, "class_weight must remain None for Champion PDO LR"
            betas = lr.coef_[0]
            if np.all(betas < 0.0):
                coefs = {c: float(b) for c, b in zip(active, betas)}
                intercept = float(lr.intercept_[0])
                break
            # Drop the single most positive/non-negative beta feature (collinear sign inversion).
            worst_idx = int(np.argmax(betas))
            worst_col = active.pop(worst_idx)
            collinearity_dropped.append(
                {
                    "feature": worst_col,
                    "beta": round(float(betas[worst_idx]), 6),
                    "iv": round(all_specs[worst_col].iv, 6),
                }
            )

        selected_specs = {c: all_specs[c] for c in active}
        meta = {
            "library": "optbinning",
            "woe_convention": "ln(Good% / Bad%) with Jeffreys +0.5 smoothing",
            "class_weight": None,
            "c_reg": c_reg,
            "min_iv": min_iv,
            "jeffreys_smoothing": jeffreys_smoothing,
            "n_train": len(y),
            "n_fraud_train": int(y.sum()),
            "base_rate_train": round(float(y.mean()), 6),
            "n_features_total": len(X_train.columns),
            "n_features_selected": len(active),
            "collinearity_dropped": collinearity_dropped,
            "iv_summary": dict(sorted(iv_summary.items(), key=lambda kv: (-kv[1], kv[0]))),
        }
        return cls(
            bin_specs=selected_specs,
            selected_features=active,
            intercept=intercept,
            coefs=coefs,
            base_score=base_score,
            pdo=pdo,
            base_odds_good_to_bad=base_odds_good_to_bad,
            metadata=meta,
        )

    def _transform_woe_matrix(self, X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([self.bin_specs[c].map_batch_woe(X[c]) for c in self.selected_features])

    def predict_proba_batch(self, X: pd.DataFrame) -> np.ndarray:
        W = self._transform_woe_matrix(X)
        betas = np.array([self.coefs[c] for c in self.selected_features], dtype=np.float64)
        logits = self.intercept + W @ betas
        return np.asarray(_sigmoid(logits), dtype=np.float64)

    def predict_score_batch(self, X: pd.DataFrame) -> np.ndarray:
        W = self._transform_woe_matrix(X)
        betas = np.array([self.coefs[c] for c in self.selected_features], dtype=np.float64)
        points = -self.factor * (W * betas[None, :])
        return self.intercept_points + points.sum(axis=1)

    def score_to_prob(self, score: float) -> float:
        logit_bad = -(float(score) - self.offset) / self.factor
        return float(_sigmoid(logit_bad))

    def predict_single(
        self, features: dict[str, Any], *, top_k_reasons: int = 3
    ) -> dict[str, Any]:
        """Score a single transformed feature dict and emit adverse action Reason Codes."""
        score = self.intercept_points
        logit = self.intercept
        contributions: dict[str, float] = {}
        for col in self.selected_features:
            woe = self.bin_specs[col].map_single_woe(features.get(col))
            beta = self.coefs[col]
            logit += beta * woe
            pts = -self.factor * beta * woe
            contributions[col] = float(pts)
            score += pts

        prob = float(_sigmoid(logit))
        # Adverse action: Points_ij = -Factor * beta_i * WOE_ij < 0, sorted ascending (most negative first).
        neg_factors = [
            {"feature": col, "points": round(pts, 4)}
            for col, pts in contributions.items()
            if pts < 0.0 and col not in SENSITIVE_REASON_CODE_COLS
        ]
        neg_factors.sort(key=lambda item: (item["points"], item["feature"]))
        return {
            "score": float(score),
            "prob": prob,
            "reason_factors": neg_factors[:top_k_reasons],
            "contributions": contributions,
        }

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        out = pathlib.Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "selected_features": self.selected_features,
            "intercept": self.intercept,
            "coefs": self.coefs,
            "base_score": self.base_score,
            "pdo": self.pdo,
            "base_odds_good_to_bad": self.base_odds_good_to_bad,
            "bin_specs": {k: asdict(v) for k, v in self.bin_specs.items()},
            "metadata": self.metadata,
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | pathlib.Path) -> PDOScorecard:
        data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        specs = {k: FeatureBinSpec(**v) for k, v in data["bin_specs"].items()}
        return cls(
            bin_specs=specs,
            selected_features=data["selected_features"],
            intercept=data["intercept"],
            coefs=data["coefs"],
            base_score=data["base_score"],
            pdo=data["pdo"],
            base_odds_good_to_bad=data["base_odds_good_to_bad"],
            metadata=data.get("metadata", {}),
        )
