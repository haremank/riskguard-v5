"""Configuration loader for RiskGuard YAML policies."""
from __future__ import annotations

import pathlib
from typing import Any

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def load_yaml(rel_or_abs: str | pathlib.Path) -> dict[str, Any]:
    path = pathlib.Path(rel_or_abs)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return yaml.safe_load(path.read_text(encoding="utf-8"))
