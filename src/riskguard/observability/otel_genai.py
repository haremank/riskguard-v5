"""Lightweight OpenTelemetry GenAI semantic-convention (`gen_ai.*`) JSONL span emitter.

No collector, ClickHouse, Grafana, or Jaeger daemon required on single-host deployments.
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
_FORBIDDEN_KEY_FRAGMENTS = (
    "email",
    "ssn",
    "dob",
    "name",
    "token",
    "secret",
    "password",
    "authorization",
    "api_key",
    "prompt",
    "raw_text",
)


def _sanitize_attributes(attrs: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for k, v in attrs.items():
        lk = str(k).lower()
        if any(frag in lk for frag in _FORBIDDEN_KEY_FRAGMENTS) and not lk.startswith("gen_ai.usage."):
            clean[str(k)] = "[REDACTED]"
            continue
        if isinstance(v, (bool, int, float, str)) or v is None:
            clean[str(k)] = v
        elif isinstance(v, (list, tuple)):
            clean[str(k)] = [x if isinstance(x, (bool, int, float, str)) else str(x) for x in v[:20]]
        else:
            clean[str(k)] = str(v)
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
        line = json.dumps(span, ensure_ascii=True, separators=(",", ":")) + "\n"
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
