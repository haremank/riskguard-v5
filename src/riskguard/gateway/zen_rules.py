"""Open-source GoRules ZEN Engine (MIT, Rust core) adapter compiling hard_rules YAML to JDM JSON."""
from __future__ import annotations

import json
import math
import re
from typing import Any

import zen

from riskguard.gateway.rule_guards import validate_rule_config

_FIELD_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_MAX_DEP_DEPTH = 16


def _validate_field_name(col: str) -> str:
    if not _FIELD_NAME_RE.match(col):
        raise ValueError(f"INVALID_RULE_FIELD: {col!r}")
    return col


def _validate_finite_number(val: Any, key: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"NON_NUMERIC_RULE_VALUE: key={key!r} val={val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"NON_FINITE_RULE_VALUE: key={key!r} val={val!r}")
    return f


def _validate_no_nested_nonfinite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"NON_FINITE_VALUE_AT:{path}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _validate_no_nested_nonfinite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _validate_no_nested_nonfinite(v, f"{path}[{i}]")


def _zen_expr_for_condition(key: str, expected: Any) -> str:
    """Compile a single YAML rule condition into a safe ZEN unary/boolean expression."""
    if _CONTROL_CHAR_RE.search(str(key)):
        raise ValueError(f"CONTROL_CHAR_IN_RULE_KEY: {key!r}")
    if expected is None:
        return "false"
    for suffix, op in (("_gt", ">"), ("_ge", ">="), ("_lt", "<"), ("_le", "<=")):
        if key.endswith(suffix):
            col = _validate_field_name(key[: -len(suffix)])
            num = _validate_finite_number(expected, key)
            return f"{col} != null and {col} {op} {num}"
    col = _validate_field_name(key)
    if isinstance(expected, bool):
        return f"{col} != null and {col} == {'true' if expected else 'false'}"
    if isinstance(expected, (int, float)):
        num = _validate_finite_number(expected, key)
        return f"{col} != null and {col} == {num}"
    sval = str(expected)
    if _CONTROL_CHAR_RE.search(sval):
        raise ValueError(f"CONTROL_CHAR_IN_RULE_VALUE: key={key!r}")
    # Escape backslash BEFORE single quote to prevent quote-escape bypasses.
    escaped = sval.replace("\\", "\\\\").replace("'", "\\'")
    return f"{col} != null and string({col}) == '{escaped}'"


def _topo_order_and_check_deps(rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Topologically order rules by depends_on, enforce max depth <=16, and verify enabled deps."""
    by_id = {str(r["id"]): r for r in rules}
    depth_memo: dict[str, int] = {}

    def calc_depth(rid: str, stack: set[str]) -> int:
        if rid in depth_memo:
            return depth_memo[rid]
        if rid in stack:
            raise ValueError(f"RULE_DEPENDENCY_CYCLE: {rid}")
        stack.add(rid)
        deps = [str(d) for d in (by_id[rid].get("depends_on") or [])]
        d = 0 if not deps else 1 + max(calc_depth(dep, stack) for dep in deps)
        stack.remove(rid)
        if d > _MAX_DEP_DEPTH:
            raise ValueError(f"RULE_DEPENDENCY_DEPTH_EXCEEDED: {rid} depth={d} > {_MAX_DEP_DEPTH}")
        depth_memo[rid] = d
        return d

    for rid, r in by_id.items():
        calc_depth(rid, set())
        if r.get("enabled", False) and r.get("status") == "approved":
            for dep in (r.get("depends_on") or []):
                dep_r = by_id.get(str(dep))
                if dep_r is None or not dep_r.get("enabled", False) or dep_r.get("status") != "approved":
                    raise ValueError(f"RULE_DEPENDENCY_NOT_ENABLED: {rid} depends on inactive rule {dep}")

    return sorted(rules, key=lambda r: (depth_memo[str(r["id"])], int(r["priority"])))


def compile_rules_to_jdm(rule_config: dict[str, Any]) -> dict[str, Any]:
    """Convert validated RiskGuard YAML rules into a GoRules JDM decision graph."""
    _validate_no_nested_nonfinite(rule_config)
    ordered = validate_rule_config(rule_config)
    ordered = _topo_order_and_check_deps(ordered)
    dt_rules: list[dict[str, Any]] = []
    for r in ordered:
        if not r.get("enabled", False) or r.get("status") != "approved":
            continue
        conds = r.get("conditions") or {}
        if not conds or any(v is None for v in conds.values()):
            continue
        expr = " and ".join(_zen_expr_for_condition(k, v) for k, v in conds.items())
        dt_rules.append({
            "_id": f"rule_{r['id']}",
            "i_match": expr,
            "o_hit": "true",
            "o_rule_id": json.dumps(str(r["id"])),
            "o_action": json.dumps(str(r.get("action", "manual_review"))),
            "o_reason_code": json.dumps(str(r.get("reason_code") or r["id"])),
        })

    return {
        "contentType": "application/vnd.gorules.decision",
        "nodes": [
            {"id": "input", "type": "inputNode", "position": {"x": 0, "y": 0}, "name": "request"},
            {
                "id": "rules_table",
                "type": "decisionTableNode",
                "position": {"x": 280, "y": 0},
                "name": "riskguard_hard_rules",
                "content": {
                    "hitPolicy": "collect",
                    "executionMode": "single",
                    "inputs": [{"id": "i_match", "name": "match", "field": ""}],
                    "outputs": [
                        {"id": "o_hit", "name": "hit", "field": "hit"},
                        {"id": "o_rule_id", "name": "rule_id", "field": "rule_id"},
                        {"id": "o_action", "name": "action", "field": "action"},
                        {"id": "o_reason_code", "name": "reason_code", "field": "reason_code"},
                    ],
                    "rules": dt_rules,
                },
            },
            {"id": "output", "type": "outputNode", "position": {"x": 560, "y": 0}, "name": "response"},
        ],
        "edges": [
            {"id": "e1", "sourceId": "input", "targetId": "rules_table"},
            {"id": "e2", "sourceId": "rules_table", "targetId": "output"},
        ],
    }


def _sanitize_context(features: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for k, v in features.items():
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            clean[k] = None
        else:
            clean[k] = v
    return clean


class ZenRuleEngineAdapter:
    """Evaluate compiled JDM rules via Rust-backed GoRules ZenEngine (MIT)."""

    def __init__(self, rule_config: dict[str, Any]) -> None:
        self.rule_config = rule_config
        self.jdm = compile_rules_to_jdm(rule_config)
        self._engine = zen.ZenEngine()
        self._decision = self._engine.create_decision(json.dumps(self.jdm))

    def evaluate(self, features: dict[str, Any]) -> list[dict[str, Any]]:
        res = self._decision.evaluate(_sanitize_context(features))
        raw = res.get("result")
        if isinstance(raw, list):
            return [item for item in raw if isinstance(item, dict) and item.get("hit") is True]
        return []
