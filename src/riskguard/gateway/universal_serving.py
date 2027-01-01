"""Generic ArtifactManifest serving adapter (serves BAF/GMSC/ULB/IEEE-CIS without BAF hardcoding)."""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any

import lightgbm as lgb
import numpy as np

from riskguard.data.adapter import sha256_file_hex, verify_artifact_manifest
from riskguard.data.manifest import DatasetManifest
from riskguard.modeling.mondrian_cp import mondrian_predict_set


def _sigmoid(z: float) -> float:
    zc = max(-35.0, min(35.0, z))
    return 1.0 / (1.0 + math.exp(-zc))


class GenericManifestPredictor:
    """Fail-Closed predictor bound cryptographically to ArtifactManifest + model/state SHA-256."""

    def __init__(
        self,
        *,
        dataset_id: str,
        model_version: str,
        policy_version: str,
        booster: lgb.Booster,
        feature_cols: list[str],
        cat_vocab: dict[str, list[str]],
        platt_a: float,
        platt_b: float,
        q0: float,
        q1: float,
        tau_review: float = 0.05,
        tau_reject: float = 0.20,
    ) -> None:
        self.dataset_id = dataset_id
        self.model_version = model_version
        self.policy_version = policy_version
        self.booster = booster
        self.feature_cols = feature_cols
        self.cat_vocab = cat_vocab
        self.cat_maps = {c: {v: float(i) for i, v in enumerate(vs)} for c, vs in cat_vocab.items()}
        self.platt_a = platt_a
        self.platt_b = platt_b
        self.q0 = q0
        self.q1 = q1
        self.tau_review = tau_review
        self.tau_reject = tau_reject

    @classmethod
    def load_from_dir(
        cls,
        artifact_dir: pathlib.Path,
        *,
        expected_dataset_manifest: DatasetManifest,
    ) -> GenericManifestPredictor:
        art_dir = pathlib.Path(artifact_dir)
        manifest_path = art_dir / "artifact_manifest.json"
        booster_path = art_dir / "lgbm_booster.txt"
        state_path = art_dir / "feature_state.json"

        # Cryptographically verify dataset ID, schema SHA-256, AND model file SHA-256!
        art = verify_artifact_manifest(
            manifest_path,
            expected_dataset_manifest=expected_dataset_manifest,
            model_file_path=booster_path,
        )
        got_state_sha = sha256_file_hex(state_path)
        raw_state = state_path.read_text(encoding="utf-8")
        import hashlib

        if got_state_sha != art.state_sha256 and hashlib.sha256(raw_state.strip().encode("utf-8")).hexdigest() != art.state_sha256:
            raise ValueError("ARTIFACT_STATE_SHA_MISMATCH")
        state = json.loads(raw_state)
        booster = lgb.Booster(model_str=booster_path.read_text(encoding="utf-8"))
        return cls(
            dataset_id=art.dataset_id,
            model_version=art.model_version,
            policy_version=art.policy_version,
            booster=booster,
            feature_cols=list(state["feature_cols"]),
            cat_vocab=dict(state.get("cat_vocab") or {}),
            platt_a=float(state["platt_a"]),
            platt_b=float(state["platt_b"]),
            q0=float(state["q0"]),
            q1=float(state["q1"]),
        )

    def predict_one(self, features: dict[str, Any]) -> dict[str, Any]:
        row = np.full((1, len(self.feature_cols)), np.nan, dtype=np.float64)
        for j, col in enumerate(self.feature_cols):
            val = features.get(col)
            if val is None:
                continue
            if col in self.cat_maps:
                row[0, j] = self.cat_maps[col].get(str(val), -1.0)
                continue
            try:
                fv = float(val)
                row[0, j] = fv if math.isfinite(fv) else np.nan
            except (TypeError, ValueError):
                row[0, j] = np.nan

        z = float(self.booster.predict(row, raw_score=True)[0])
        if not math.isfinite(z):
            return {
                "dataset_id": self.dataset_id,
                "model_version": self.model_version,
                "prob": None,
                "conformal_set": "EMPTY",
                "action": "manual_review",
                "reason": "NON_FINITE_RAW_SCORE",
            }
        prob = _sigmoid(self.platt_a * z + self.platt_b)
        cset = mondrian_predict_set(prob, self.q0, self.q1)
        if cset == "EMPTY":
            action = "manual_review"
        elif prob >= self.tau_reject:
            action = "reject"
        elif prob >= self.tau_review:
            action = "manual_review"
        else:
            action = "approve"
        return {
            "dataset_id": self.dataset_id,
            "model_version": self.model_version,
            "policy_version": self.policy_version,
            "prob": round(prob, 8),
            "conformal_set": cset,
            "action": action,
        }
