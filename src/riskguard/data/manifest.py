"""Universal DatasetManifest (Pydantic v2) & SchemaRegistry — single source of truth for multi-dataset RiskGuard."""
from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from riskguard.config import REPO_ROOT

DomainType = Literal[
    "account_fraud",
    "tx_fraud",
    "credit_underwriting",
    "credit_collections",
    "content_moderation",
]
SourceKind = Literal["parquet", "csv", "zip_csv", "multi_table_join", "hf_local"]
SplitStrategy = Literal[
    "explicit_period",
    "event_time_with_embargo",
    "rolling_time_window",
    "cross_sectional_iid_only",
]


class JoinSpec(BaseModel):
    """Point-in-time ASOF multi-table join specification (prevents 1:N fan-out & future leakage)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    path: str
    join_keys: list[str]
    asof_time_col: str | None = None
    lookback_days: int | None = Field(default=None, ge=0)
    cardinality: Literal["many_to_one", "one_to_one"] = "many_to_one"


class SourceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: SourceKind
    paths: list[str] = Field(min_length=1)
    cached_parquet: str | None = None
    join_keys: list[str] = Field(default_factory=list)
    joins: list[JoinSpec] = Field(default_factory=list)
    dtype_overrides: dict[str, str] = Field(default_factory=dict)


class RolesSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_col: str
    entity_id_col: str | None = None
    event_time_col: str | None = None
    label_available_time_col: str | None = None
    period_col: str | None = None
    amount_col: str | None = None
    text_cols: list[str] = Field(default_factory=list)
    media_uri_cols: list[str] = Field(default_factory=list)
    protected_attrs: list[str] = Field(default_factory=list)
    sensitive_reason_exclude_cols: list[str] = Field(default_factory=list)
    required_cols: list[str] = Field(default_factory=list)
    categorical_cols: list[str] = Field(default_factory=list)
    constant_drop_cols: list[str] = Field(default_factory=list)


class MissingSentinelsSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    neg_one_cols: list[str] = Field(default_factory=list)
    neg_as_missing_cols: list[str] = Field(default_factory=list)
    dp_clamp_zero_cols: list[str] = Field(default_factory=list)
    custom_sentinels: dict[str, list[float | int | str]] = Field(default_factory=dict)


class LabelMaturitySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    maturity_window_days: int = Field(default=0, ge=0)
    embargo_days: int = Field(default=0, ge=0)
    censor_incomplete_tail: bool = True


class SplitSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: SplitStrategy
    has_temporal_axis: bool = True
    time_unit: Literal["seconds", "days", "weeks", "months", "none"] = "months"
    train_periods: list[int] = Field(default_factory=list)
    val_period: int | None = None
    cal_period: int | None = None
    sandbox_period: int | None = None
    blind_period: int | None = None
    fractions: list[float] = Field(default_factory=lambda: [0.55, 0.15, 0.10, 0.10, 0.10])
    min_positives_cal: int = Field(default=100, ge=1)
    embargo_seconds: float = Field(default=0.0, ge=0.0)
    locked_blind_report: str | None = None

    @model_validator(mode="after")
    def _validate_temporal_honesty(self) -> SplitSpec:
        if not self.has_temporal_axis and self.strategy != "cross_sectional_iid_only":
            raise ValueError(
                "TEMPORAL_HONESTY_VIOLATION: datasets with has_temporal_axis=false must use "
                "strategy='cross_sectional_iid_only'"
            )
        if self.strategy == "cross_sectional_iid_only" and self.has_temporal_axis:
            raise ValueError(
                "TEMPORAL_HONESTY_VIOLATION: cross_sectional_iid_only requires has_temporal_axis=false"
            )
        if self.strategy == "explicit_period":
            if not self.train_periods:
                raise ValueError("explicit_period requires non-empty train_periods")
            ordered = [self.val_period, self.cal_period, self.sandbox_period, self.blind_period]
            if any(v is None for v in ordered):
                raise ValueError("explicit_period requires val_period, cal_period, sandbox_period, blind_period")
            nums = [int(v) for v in ordered if v is not None]
            if max(self.train_periods) >= nums[0] or any(nums[i] >= nums[i + 1] for i in range(len(nums) - 1)):
                raise ValueError("MONTH_ORDER_VIOLATION: train < val < cal < sandbox < blind must hold strictly")
        return self


class DatasetManifest(BaseModel):
    """Canonical dataset specification decoupling RiskGuard core from Feedzai BAF hardcoding."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    dataset_id: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9_]+$")
    display_name: str
    domain: DomainType
    description: str = ""
    source: SourceSpec
    roles: RolesSpec
    missing_sentinels: MissingSentinelsSpec = Field(default_factory=MissingSentinelsSpec)
    label_maturity: LabelMaturitySpec = Field(default_factory=LabelMaturitySpec)
    split: SplitSpec
    reference_reports: list[str] = Field(default_factory=list)

    def schema_sha256(self) -> str:
        payload = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def resolved_data_path(self, repo_root: pathlib.Path = REPO_ROOT) -> pathlib.Path | None:
        if self.source.cached_parquet:
            p = repo_root / self.source.cached_parquet
            if p.exists():
                return p
        for rel in self.source.paths:
            p = repo_root / rel
            if p.exists():
                return p
        return None


def load_dataset_manifest(path: pathlib.Path) -> DatasetManifest:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Invalid dataset manifest YAML: {path}")
    return DatasetManifest.model_validate(raw)


class SchemaRegistry:
    """Loads and validates all registered DatasetManifest YAML files under configs/datasets/."""

    def __init__(self, manifests_dir: pathlib.Path | None = None, repo_root: pathlib.Path = REPO_ROOT) -> None:
        self.repo_root = repo_root
        self.manifests_dir = manifests_dir or (repo_root / "configs" / "datasets")
        self._manifests: dict[str, DatasetManifest] = {}
        self.reload()

    def reload(self) -> None:
        self._manifests.clear()
        if not self.manifests_dir.exists():
            return
        for ypath in sorted(self.manifests_dir.glob("*.yaml")):
            m = load_dataset_manifest(ypath)
            if m.dataset_id in self._manifests:
                raise ValueError(f"DUPLICATE_DATASET_ID: {m.dataset_id}")
            self._manifests[m.dataset_id] = m

    def list_ids(self) -> list[str]:
        return sorted(self._manifests.keys())

    def get(self, dataset_id: str) -> DatasetManifest:
        if dataset_id not in self._manifests:
            raise KeyError(f"UNKNOWN_DATASET_ID: {dataset_id!r} (available: {self.list_ids()})")
        return self._manifests[dataset_id]

    def summary(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for did in self.list_ids():
            m = self._manifests[did]
            rp = m.resolved_data_path(self.repo_root)
            rows.append({
                "dataset_id": did,
                "display_name": m.display_name,
                "domain": m.domain,
                "split_strategy": m.split.strategy,
                "has_temporal_axis": m.split.has_temporal_axis,
                "schema_sha256": m.schema_sha256()[:16],
                "local_available": rp is not None,
                "local_path": str(rp.relative_to(self.repo_root)).replace("\\", "/") if rp is not None else None,
                "local_bytes": rp.stat().st_size if rp is not None else None,
                "locked_blind_report": m.split.locked_blind_report,
            })
        return rows
