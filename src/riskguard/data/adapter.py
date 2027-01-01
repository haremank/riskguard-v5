"""DatasetAdapter protocol, FeatureState metadata & fail-closed ArtifactManifest SHA-256 verification."""
from __future__ import annotations

import hashlib
import json
import pathlib
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd
import polars as pl
from pydantic import BaseModel, ConfigDict

from riskguard.data.manifest import DatasetManifest
from riskguard.data.splitter import TemporalSplits


@dataclass(frozen=True)
class FeatureBundle:
    X: pd.DataFrame
    y: np.ndarray | None
    feature_names: list[str]
    state_sha256: str


class DatasetAdapter(Protocol):
    """Domain-agnostic adapter separating fit_feature_state from batch & single-row transform."""

    manifest: DatasetManifest

    def load_raw(self) -> pl.DataFrame: ...

    def validate_contract(self, df: pl.DataFrame) -> dict[str, Any]: ...

    def split_temporal(self, df: pl.DataFrame, *, unlock_blind: bool = False) -> TemporalSplits: ...

    def fit_feature_state(self, df_train: pl.DataFrame) -> Any: ...

    def transform_batch(self, df: pl.DataFrame, state: Any) -> FeatureBundle: ...

    def transform_single(self, raw: dict[str, Any], state: Any) -> dict[str, Any]: ...


class ArtifactManifest(BaseModel):
    """Immutable provenance manifest binding dataset schema, feature state, model & policy versions."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    dataset_id: str
    schema_sha256: str
    state_sha256: str
    feature_names: list[str]
    model_version: str
    model_sha256: str
    policy_version: str
    created_at: str


def sha256_file_hex(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_artifact_manifest(
    manifest_path: pathlib.Path,
    *,
    expected_dataset_manifest: DatasetManifest,
    model_file_path: pathlib.Path | None = None,
) -> ArtifactManifest:
    """Fail-closed check ensuring serving artifact matches dataset schema & model checksum."""
    art = ArtifactManifest.model_validate(json.loads(manifest_path.read_text(encoding="utf-8")))
    if art.dataset_id != expected_dataset_manifest.dataset_id:
        raise ValueError(
            f"ARTIFACT_DATASET_MISMATCH: artifact={art.dataset_id!r} expected={expected_dataset_manifest.dataset_id!r}"
        )
    exp_sha = expected_dataset_manifest.schema_sha256()
    if art.schema_sha256 != exp_sha:
        raise ValueError(
            f"ARTIFACT_SCHEMA_SHA_MISMATCH: artifact={art.schema_sha256[:12]} expected={exp_sha[:12]}"
        )
    if model_file_path is not None:
        actual_model_sha = sha256_file_hex(model_file_path)
        if actual_model_sha != art.model_sha256:
            raise ValueError(
                f"ARTIFACT_MODEL_SHA_MISMATCH: artifact={art.model_sha256[:12]} actual={actual_model_sha[:12]}"
            )
    return art
