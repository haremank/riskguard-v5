# Security Policy

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories (`Repository → Security → Report a vulnerability`) rather than opening a public issue.

## Core Security Invariants

- **Fail-Closed Auth**: `RISKGUARD_AUTH_REQUIRED` defaults to `true` (pinned `HS256`/`RS256`, `kid` rotation, SQLite `jti` revocation blacklist).
- **CSRF & CSP**: Mutating endpoints reject non-loopback `Origin` headers unless explicitly allowlisted via `RISKGUARD_ALLOWED_ORIGINS`; `/dashboard` enforces `script-src 'self'`.
- **No Raw PII**: `redact_audit_payload()` HMAC-SHA256 pseudonymizes sensitive identifiers before hashing/storage.
- **No Unchecked Eval**: `zen_rules.py` validates field regex whitelists, control characters, finite numbers, and DAG depth `<= 16`.
