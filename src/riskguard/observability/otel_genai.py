"""Lightweight OpenTelemetry GenAI semantic-convention (`gen_ai.*`) JSONL span emitter.

No external collector, OLAP store, Grafana, or Jaeger daemon required on single-host deployments.
Writes strictly redacted metadata (never raw PII, secrets, or prompts) to an append-only JSONL sink.
"""
from __future__ import annotations

import json
import pathlib
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

_WRITE_LOCK = threading.Lock()
_ALLOWED_GENAI_KEYS: frozenset[str] = frozenset({
    "gen_ai.operation.name",
    "gen_ai.system",
    "gen_ai.request.model",
    "gen_ai.response.model",
    "gen_ai.request.temperature",
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens",
    "service.name",
})
_FORBIDDEN_KEY_TOKENS: frozenset[str] = frozenset({
    "email",
    "ssn",
    "dob",
    "name",
    "token",
    "secret",
    "password",
    "authorization",
    "api_key",
    "apikey",
    "prompt",
    "raw_text",
    "raw_prompt",
    "applicant_name",
    "applicant_email",
})
_KEY_SPLIT_RE = __import__("re").compile(r"[._\-]+")
_MAX_SANITIZE_DEPTH = 6


def _is_forbidden_key(key: str) -> bool:
    lk = str(key).lower()
    if lk in _ALLOWED_GENAI_KEYS or lk.startswith("gen_ai.usage."):
        return False
    if any(frag in lk for frag in ("email", "ssn", "dob", "secret", "password", "authorization", "api_key", "apikey", "prompt", "raw_text")):
        return True
    parts = [p for p in _KEY_SPLIT_RE.split(lk) if p]
    return any(p in _FORBIDDEN_KEY_TOKENS for p in parts)


_VALUE_REDACT_PATTERNS = (
    __import__("re").compile(r"(?i)bearer\s+[A-Za-z0-9._\-+/=]{12,}"),
    __import__("re").compile(r"\bsk-[A-Za-z0-9_\-]{12,}"),
    __import__("re").compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
    __import__("re").compile(r"\b\d{3}-\d{2}-\d{4}\b"),
)


def _scrub_string_value(text: str) -> str:
    out = text
    for pat in _VALUE_REDACT_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


def _sanitize_value(val: Any, depth: int) -> Any:
    if depth > _MAX_SANITIZE_DEPTH:
        return "[REDACTED_MAX_DEPTH]"
    if isinstance(val, str):
        return _scrub_string_value(val)
    if isinstance(val, float):
        return val if __import__("math").isfinite(val) else "[NON_FINITE]"
    if isinstance(val, (bool, int)) or val is None:
        return val
    if isinstance(val, dict):
        return _sanitize_attributes(val, depth=depth + 1)
    if isinstance(val, (list, tuple)):
        return [_sanitize_value(x, depth + 1) for x in val[:20]]
    return _scrub_string_value(str(val))


def _sanitize_attributes(attrs: dict[str, Any], *, depth: int = 0) -> dict[str, Any]:
    if depth > _MAX_SANITIZE_DEPTH:
        return {"_truncated": "[REDACTED_MAX_DEPTH]"}
    clean: dict[str, Any] = {}
    for k, v in attrs.items():
        sk = str(k)
        if _is_forbidden_key(sk):
            clean[sk] = "[REDACTED]"
            continue
        clean[sk] = _sanitize_value(v, depth)
    return clean


class JsonlGenAISpanEmitter:
    """Append-only OTel-shaped JSONL tracer following `gen_ai.*` semantic conventions."""

    def __init__(self, sink_path: pathlib.Path, *, service_name: str = "riskguard-v5") -> None:
        self.sink_path = pathlib.Path(sink_path)
        self.service_name = service_name

    def emit_span(
        self,
        *,
        name: str,
        trace_id: str | None = None,
        parent_span_id: str | None = None,
        start_ns: int | None = None,
        end_ns: int | None = None,
        status_code: str = "OK",
        error_type: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now_ns = time.time_ns()
        s_ns = start_ns if start_ns is not None else now_ns
        e_ns = end_ns if end_ns is not None else now_ns
        span: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "service.name": self.service_name,
            "trace_id": trace_id or uuid.uuid4().hex,
            "span_id": uuid.uuid4().hex[:16],
            "parent_span_id": parent_span_id,
            "name": name,
            "start_time_unix_nano": int(s_ns),
            "end_time_unix_nano": int(e_ns),
            "duration_ms": round(max(0, e_ns - s_ns) / 1_000_000.0, 3),
            "status": {"code": status_code, **({"error.type": error_type} if error_type else {})},
            "attributes": _sanitize_attributes(attributes or {}),
        }
        self.sink_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(span, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n"
        with _WRITE_LOCK, self.sink_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
        return span

    @contextmanager
    def start_span(
        self,
        name: str,
        *,
        trace_id: str | None = None,
        parent_span_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        bag: dict[str, Any] = dict(attributes or {})
        tid = trace_id or uuid.uuid4().hex
        start_ns = time.time_ns()
        status_code = "OK"
        err_type: str | None = None
        try:
            yield bag
        except Exception as exc:
            status_code = "ERROR"
            err_type = type(exc).__name__
            raise
        finally:
            self.emit_span(
                name=name,
                trace_id=tid,
                parent_span_id=parent_span_id,
                start_ns=start_ns,
                end_ns=time.time_ns(),
                status_code=status_code,
                error_type=err_type,
                attributes=bag,
            )


def build_genai_attributes(
    *,
    system: str,
    model: str,
    operation: str = "chat",
    input_tokens: int = 0,
    output_tokens: int = 0,
    temperature: float | None = 0.0,
    decision_id: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    attrs: dict[str, Any] = {
        "gen_ai.system": system,
        "gen_ai.operation.name": operation,
        "gen_ai.request.model": model,
        "gen_ai.usage.input_tokens": int(input_tokens),
        "gen_ai.usage.output_tokens": int(output_tokens),
    }
    if temperature is not None:
        attrs["gen_ai.request.temperature"] = float(temperature)
    if decision_id is not None:
        attrs["riskguard.decision_id"] = decision_id
    if extra:
        attrs.update(extra)
    return attrs
