"""Blind-test anti-peeking lock & append-only hash-chained access ledger."""
from __future__ import annotations

import hashlib
import json
import pathlib
from datetime import UTC, datetime
from typing import Any

LOCKED_PROTECTED_FILES: frozenset[str] = frozenset({
    "reports/m7_blind_test_result.json",
})


class BlindLockError(RuntimeError):
    """Raised when attempting to overwrite a locked blind-test report or unlock without metadata."""


class BlindLockGuard:
    """Records every blind-set unlock in an append-only SHA-256 hash-chained JSONL ledger."""

    def __init__(self, ledger_path: pathlib.Path) -> None:
        self.ledger_path = pathlib.Path(ledger_path)

    def _read_entries(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        out: list[dict[str, Any]] = []
        for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out

    def count_accesses(self, dataset_id: str) -> int:
        return sum(1 for r in self._read_entries() if r.get("dataset_id") == dataset_id)

    def record_unlock(
        self,
        *,
        dataset_id: str,
        eval_id: str,
        model_sha256: str,
        threshold_lock_sha256: str,
        target_report_rel: str | None = None,
    ) -> dict[str, Any]:
        if not eval_id.strip() or not model_sha256.strip() or not threshold_lock_sha256.strip():
            raise BlindLockError("BLIND_UNLOCK_DENIED: eval_id, model_sha256 and threshold_lock_sha256 are required")
        if target_report_rel and target_report_rel.replace("\\", "/") in LOCKED_PROTECTED_FILES:
            raise BlindLockError(f"BLIND_REPORT_IMMUTABLE: refusing to overwrite locked artifact {target_report_rel}")

        entries = self._read_entries()
        prev_hash = str(entries[-1]["entry_sha256"]) if entries else "0" * 64
        access_count = sum(1 for r in entries if r.get("dataset_id") == dataset_id) + 1
        rec: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "dataset_id": dataset_id,
            "eval_id": eval_id.strip(),
            "model_sha256": model_sha256.strip(),
            "threshold_lock_sha256": threshold_lock_sha256.strip(),
            "access_count": access_count,
            "reused_warning": access_count > 1,
            "prev_sha256": prev_hash,
        }
        digest = hashlib.sha256(
            json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        rec["entry_sha256"] = digest
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec, ensure_ascii=True, separators=(",", ":")) + "\n")
        return rec

    def verify_chain(self) -> tuple[bool, int]:
        entries = self._read_entries()
        prev = "0" * 64
        for rec in entries:
            stored = str(rec.get("entry_sha256") or "")
            body = {k: v for k, v in rec.items() if k != "entry_sha256"}
            if body.get("prev_sha256") != prev:
                return False, len(entries)
            calc = hashlib.sha256(
                json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            ).hexdigest()
            if calc != stored:
                return False, len(entries)
            prev = stored
        return True, len(entries)
