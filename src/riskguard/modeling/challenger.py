"""Challenger Model: Empirically Monotone LightGBM + M4 2-param Platt Calibration + TreeSHAP."""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import pathlib
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression


def _make_platt_logreg() -> LogisticRegression:
    """Version-compatible LogisticRegression factory (alpha= on sklearn>=1.10, C= on 1.5-1.9)."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=1e-6, solver="lbfgs", max_iter=1000)
    return LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)

from riskguard.data.shared_features import CATEGORICAL_COLS, SENSITIVE_REASON_CODE_COLS

# Domain risk priors strictly vetted before viewing M4-M7 (+1: higher feature => higher fraud risk; -1: lower).
DOMAIN_MONOTONE_PRIORS: dict[str, int] = {
    "proposed_credit_limit": 1,
    "foreign_request": 1,
    "email_is_free": 1,
    "device_distinct_emails_8w": 1,
    "date_of_birth_distinct_emails_4w": 1,
    "name_email_similarity": -1,
    "phone_home_valid": -1,
    "has_other_cards": -1,
    "keep_alive_session": -1,
    "current_address_months_count": -1,
    "credit_risk_score": 1,
    "zip_count_4w": 1,
    "vel_spike_6h_4w": 1,
}


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    z_arr = np.clip(np.asarray(z, dtype=np.float64), -35.0, 35.0)
    out = 1.0 / (1.0 + np.exp(-z_arr))
    return float(out) if np.ndim(z) == 0 else out


def compute_m0_m3_monotonicity_eda(
    X_m0_m3: pd.DataFrame,
    y_m0_m3: np.ndarray,
    months_m0_m3: np.ndarray,
    *,
    categorical_cols: tuple[str, ...] = CATEGORICAL_COLS,
    min_abs_rho: float = 0.01,
    max_pvalue: float = 0.001,
) -> tuple[dict[str, int], dict[str, Any]]:
    """Compute M0-M3 Spearman correlation & cross-month sign consistency before setting constraints."""
    y = np.asarray(y_m0_m3, dtype=np.int64)
    months = np.asarray(months_m0_m3, dtype=np.int64)
    uniq_months = sorted(int(m) for m in np.unique(months))
    constraints: dict[str, int] = {}
    eda_table: dict[str, Any] = {}

    for col in X_m0_m3.columns:
        if col in categorical_cols:
            constraints[col] = 0
            continue
        vals = pd.to_numeric(X_m0_m3[col], errors="coerce").to_numpy(dtype=np.float64)
        valid = ~np.isnan(vals)
        if int(valid.sum()) < 100 or np.unique(vals[valid]).size < 2:
            constraints[col] = 0
            eda_table[col] = {"rho": 0.0, "pvalue": 1.0, "direction": 0, "confirmed": False, "reason": "low_support"}
            continue
        res = spearmanr(vals[valid], y[valid])
        rho = float(res.statistic) if not math.isnan(float(res.statistic)) else 0.0
        pval = float(res.pvalue) if not math.isnan(float(res.pvalue)) else 1.0
        emp_sign = 1 if rho > 0 else (-1 if rho < 0 else 0)

        month_signs: list[int] = []
        for m in uniq_months:
            mask = valid & (months == m)
            if int(mask.sum()) >= 50 and np.unique(vals[mask]).size >= 2 and np.unique(y[mask]).size == 2:
                mr = spearmanr(vals[mask], y[mask]).statistic
                if mr is not None and not math.isnan(float(mr)) and float(mr) != 0.0:
                    month_signs.append(1 if float(mr) > 0 else -1)
        all_months_consistent = len(month_signs) == len(uniq_months) and len(set(month_signs)) == 1
        domain_prior = DOMAIN_MONOTONE_PRIORS.get(col, 0)
        confirmed = (
            domain_prior != 0
            and emp_sign == domain_prior
            and abs(rho) >= min_abs_rho
            and pval < max_pvalue
            and all_months_consistent
        )
        constraints[col] = domain_prior if confirmed else 0
        eda_table[col] = {
            "rho": round(rho, 6),
            "pvalue": float(f"{pval:.3e}"),
            "domain_prior": domain_prior,
            "month_signs": month_signs,
            "all_months_consistent": all_months_consistent,
            "confirmed": confirmed,
            "constraint": constraints[col],
        }
    return constraints, eda_table


def _encode_lgbm_matrix(
    X: pd.DataFrame, feature_names: list[str], cat_vocab: dict[str, list[str]]
) -> np.ndarray:
    """Encode features identically for batch offline & single-row online scoring (unseen cat -> -1)."""
    cols: list[np.ndarray] = []
    for col in feature_names:
        if col in cat_vocab:
            mapping = {v: float(i) for i, v in enumerate(cat_vocab[col])}
            vals = X[col].where(X[col].notna(), "__MISSING__").astype(str).to_numpy()
            cols.append(np.array([mapping.get(v, -1.0) for v in vals], dtype=np.float64))
        else:
            cols.append(pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=np.float64))
    return np.column_stack(cols)


def _encode_lgbm_single(
    features: dict[str, Any], feature_names: list[str], cat_vocab: dict[str, list[str]]
) -> np.ndarray:
    row = np.empty((1, len(feature_names)), dtype=np.float64)
    for j, col in enumerate(feature_names):
        val = features.get(col)
        if col in cat_vocab:
            sval = "__MISSING__" if val is None else str(val)
            try:
                row[0, j] = float(cat_vocab[col].index(sval))
            except ValueError:
                row[0, j] = -1.0
        else:
            row[0, j] = float("nan") if val is None else float(val)
    return row


class MonotoneLightGBMChallenger:
    """LightGBM trained on M0-M3 with scale_pos_weight (no SMOTE), M4 early stopping + Platt scaling."""

    def __init__(
        self,
        *,
        booster: lgb.Booster,
        feature_names: list[str],
        cat_vocab: dict[str, list[str]],
        platt_a: float,
        platt_b: float,
        monotone_constraints: list[int],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.booster = booster
        self.feature_names = list(feature_names)
        self.cat_vocab = cat_vocab
        self.platt_a = float(platt_a)
        self.platt_b = float(platt_b)
        self.monotone_constraints = list(monotone_constraints)
        self.metadata = metadata or {}
        if not (self.platt_a > 0.0):
            raise AssertionError(f"PLATT_SIGN_VIOLATION: expected platt_a > 0, got {self.platt_a}")

    @classmethod
    def fit(
        cls,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        months_train: np.ndarray,
        X_val_m4: pd.DataFrame,
        y_val_m4: np.ndarray,
        *,
        categorical_cols: tuple[str, ...] = CATEGORICAL_COLS,
        use_monotone: bool = True,
        random_state: int = 42,
        n_estimators: int = 1200,
    ) -> MonotoneLightGBMChallenger:
        y_tr = np.asarray(y_train, dtype=np.int64)
        y_va = np.asarray(y_val_m4, dtype=np.int64)
        feature_names = list(X_train.columns)
        cat_cols_present = [c for c in feature_names if c in categorical_cols]
        cat_vocab: dict[str, list[str]] = {}
        for col in cat_cols_present:
            uniq = sorted(set(X_train[col].where(X_train[col].notna(), "__MISSING__").astype(str).tolist()))
            cat_vocab[col] = uniq

        constraint_map, eda_table = compute_m0_m3_monotonicity_eda(
            X_train, y_tr, months_train, categorical_cols=categorical_cols
        )
        monotone_vec = [constraint_map[c] if use_monotone else 0 for c in feature_names]

        X_tr_mat = _encode_lgbm_matrix(X_train, feature_names, cat_vocab)
        X_va_mat = _encode_lgbm_matrix(X_val_m4, feature_names, cat_vocab)

        n_pos = int(y_tr.sum())
        n_neg = int(len(y_tr) - n_pos)
        spw = float(n_neg / max(n_pos, 1))

        dtrain = lgb.Dataset(
            X_tr_mat,
            label=y_tr,
            feature_name=feature_names,
            free_raw_data=False,
        )
        dval = lgb.Dataset(
            X_va_mat,
            label=y_va,
            feature_name=feature_names,
            reference=dtrain,
            free_raw_data=False,
        )
        params: dict[str, Any] = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 120,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "scale_pos_weight": spw,
            "monotone_constraints": monotone_vec,
            "seed": random_state,
            "deterministic": True,
            "force_row_wise": True,
            "verbose": -1,
            "n_jobs": 4,
        }
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=n_estimators,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )

        # 2-parameter Platt scaling strictly on M4 raw margins.
        z_m4 = booster.predict(X_va_mat, raw_score=True, num_iteration=booster.best_iteration)
        platt = _make_platt_logreg()
        platt.fit(z_m4.reshape(-1, 1), y_va)
        platt_a = float(platt.coef_[0][0])
        platt_b = float(platt.intercept_[0])
        assert platt_a > 0.0, f"Platt slope must be positive, got {platt_a}"

        meta = {
            "use_monotone": use_monotone,
            "scale_pos_weight": round(spw, 6),
            "best_iteration": int(booster.best_iteration),
            "platt_a": round(platt_a, 8),
            "platt_b": round(platt_b, 8),
            "n_train": len(y_tr),
            "n_fraud_train": n_pos,
            "n_val_m4": len(y_va),
            "n_fraud_val_m4": int(y_va.sum()),
            "confirmed_monotone_features": {
                c: v for c, v in constraint_map.items() if v != 0
            },
            "spearman_eda_m0_m3": eda_table,
            "cat_vocab_sizes": {k: len(v) for k, v in cat_vocab.items()},
        }
        return cls(
            booster=booster,
            feature_names=feature_names,
            cat_vocab=cat_vocab,
            platt_a=platt_a,
            platt_b=platt_b,
            monotone_constraints=monotone_vec,
            metadata=meta,
        )

    def predict_raw_margin_batch(self, X: pd.DataFrame) -> np.ndarray:
        mat = _encode_lgbm_matrix(X, self.feature_names, self.cat_vocab)
        return np.asarray(
            self.booster.predict(mat, raw_score=True, num_iteration=self.booster.best_iteration or None),
            dtype=np.float64,
        )

    def predict_raw_prob_batch(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(_sigmoid(self.predict_raw_margin_batch(X)), dtype=np.float64)

    def predict_proba_batch(self, X: pd.DataFrame) -> np.ndarray:
        z = self.predict_raw_margin_batch(X)
        return np.asarray(_sigmoid(self.platt_a * z + self.platt_b), dtype=np.float64)

    def predict_single(
        self, features: dict[str, Any], *, include_shap: bool = True, top_k_reasons: int = 3
    ) -> dict[str, Any]:
        """Exact single-row calibrated probability + optional native TreeSHAP Top-3 non-sensitive factors."""
        row = _encode_lgbm_single(features, self.feature_names, self.cat_vocab)
        best_it = self.booster.best_iteration or None
        raw_margin = float(self.booster.predict(row, raw_score=True, num_iteration=best_it)[0])
        raw_prob = float(_sigmoid(raw_margin))
        prob = float(_sigmoid(self.platt_a * raw_margin + self.platt_b))
        result: dict[str, Any] = {
            "raw_margin": raw_margin,
            "raw_prob": raw_prob,
            "prob": prob,
            "shap_top_factors": [],
        }
        if include_shap:
            contrib = self.booster.predict(row, pred_contrib=True, num_iteration=best_it)[0]
            # Last entry is expected base value; first len(feature_names) are exact TreeSHAP values.
            shap_vals = contrib[: len(self.feature_names)]
            factors = [
                {"feature": feat, "shap_value": round(float(sv), 6)}
                for feat, sv in zip(self.feature_names, shap_vals)
                if float(sv) > 0.0 and feat not in SENSITIVE_REASON_CODE_COLS
            ]
            factors.sort(key=lambda item: (-item["shap_value"], item["feature"]))
            result["shap_top_factors"] = factors[:top_k_reasons]
        return result

    def compute_batch_shap(self, X: pd.DataFrame) -> np.ndarray:
        """Return exact TreeSHAP matrix (n_rows, n_features) excluding bias column."""
        mat = _encode_lgbm_matrix(X, self.feature_names, self.cat_vocab)
        best_it = self.booster.best_iteration or None
        contrib = np.asarray(self.booster.predict(mat, pred_contrib=True, num_iteration=best_it), dtype=np.float64)
        return contrib[:, :-1]

    def save(self, out_dir: str | pathlib.Path) -> pathlib.Path:
        d = pathlib.Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        model_path = d / "lgbm_booster.txt"
        # Use Python UTF-8 write via model_to_string to avoid LightGBM C++ fopen failure on Unicode Windows paths.
        model_text = self.booster.model_to_string(num_iteration=self.booster.best_iteration or None)
        model_path.write_text(model_text, encoding="utf-8")
        sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
        meta_path = d / "metadata.json"
        payload = {
            "feature_names": self.feature_names,
            "cat_vocab": self.cat_vocab,
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
            "monotone_constraints": self.monotone_constraints,
            "booster_sha256": sha,
            "metadata": self.metadata,
        }
        meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return d

    @classmethod
    def load(cls, model_dir: str | pathlib.Path) -> MonotoneLightGBMChallenger:
        d = pathlib.Path(model_dir)
        payload = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
        model_text = (d / "lgbm_booster.txt").read_text(encoding="utf-8")
        booster = lgb.Booster(model_str=model_text)
        return cls(
            booster=booster,
            feature_names=payload["feature_names"],
            cat_vocab=payload["cat_vocab"],
            platt_a=payload["platt_a"],
            platt_b=payload["platt_b"],
            monotone_constraints=payload["monotone_constraints"],
            metadata=payload.get("metadata", {}),
        )
