#!/usr/bin/env python3
"""Public-release security & privacy audit gate for RiskGuard v5.0 (SP-06).

Scans a staged export directory for secrets, PII, local absolute paths, proxy endpoints,
personal domains, private emails, forbidden data/binary extensions, and files >1MB.
Exits 0 ONLY when zero violations are found.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN_EXTS = {
    ".db", ".sqlite", ".sqlite3", ".wal", ".shm",
    ".parquet", ".env", ".pem", ".key", ".p12", ".pfx",
    ".ipynb", ".pyc", ".pyo",
}
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "node_modules"}
MAX_BYTES = 1_048_576  # 1 MB

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("secret_openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    ("secret_github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}")),
    ("secret_google_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}")),
    ("secret_aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}")),
    ("secret_private_key", re.compile(r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY")),
    ("secret_jwt_blob", re.compile(r"\beyJ[A-Za-z0-9_-]{12,}\.eyJ[A-Za-z0-9_-]{12,}\.")),
    ("local_win_path", re.compile(r"(?i)(?<![A-Za-z0-9])[A-Z]:\\\\?(?:Users|Antigravity|work|home|dev|tmp|repos|projects)\\\\?[A-Za-z0-9_.-]+")),
    ("local_unix_path", re.compile(r"(?<![A-Za-z0-9:/])/(?:Users|home|mnt/[a-z])/[A-Za-z0-9_.-]+")),
    ("file_uri", re.compile(r"(?i)file:///(?:[A-Za-z]:/|(?:Users|home|mnt)/)")),
    ("personal_domain", re.compile(r"(?i)haremank\.com")),
    ("local_proxy_ref", re.compile(r"(?i)\bzcode-proxy\b|127\.0\.0\.1:8687")),
    ("private_email", re.compile(r"(?i)\b[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com\b|example\.com\b|example\.org\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("cn_mobile", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
]


def scan_dir(root: Path, *, allow_self: bool = True) -> list[str]:
    findings: list[str] = []
    for p in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if allow_self and rel == "scripts/publish_audit.py":
            continue
        if p.suffix.lower() in FORBIDDEN_EXTS:
            findings.append(f"FORBIDDEN_EXT {rel}")
            continue
        size = p.stat().st_size
        if size > MAX_BYTES:
            findings.append(f"TOO_LARGE({size}B) {rel}")
            continue
        try:
            raw = p.read_bytes()
        except OSError as exc:
            findings.append(f"READ_ERROR {rel}: {exc}")
            continue
        if b"\x00" in raw[:4096]:
            continue
        try:
            txt = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            findings.append(f"NON_UTF8_TEXT {rel}: {exc}")
            continue
        for label, rx in PATTERNS:
            for m in rx.finditer(txt):
                findings.append(f"{label} {rel}: {m.group(0)[:48]!r}")
                if len(findings) >= 200:
                    break
            if len(findings) >= 200:
                break
        if len(findings) >= 200:
            break
    # Always check git author/committer emails even if file findings hit the cap
    if (root / ".git").exists():
        try:
            emails = subprocess.check_output(
                ["git", "-C", str(root), "log", "--format=%ae%n%ce"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).splitlines()
            for em in {e.strip() for e in emails if e.strip()}:
                if not em.endswith("@users.noreply.github.com"):
                    findings.append(f"GIT_PRIVATE_EMAIL {em}")
        except (subprocess.SubprocessError, OSError):
            findings.append("GIT_LOG_CHECK_FAILED")
    return findings


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", nargs="?", default=".")
    args = ap.parse_args()
    root = Path(args.target).resolve()
    hits = scan_dir(root)
    if hits:
        print(f"PUBLISH_AUDIT=FAIL count={len(hits)}")
        for h in hits[:40]:
            print(" ", h)
        return 1
    print("PUBLISH_AUDIT=PASS count=0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
