---
name: visual-explainer
description: Turn real repository JSON receipts and architecture ADRs into a zero-JS, strict-CSP, plain-first single-file HTML explainer with receipt drawers. Use ONLY when asked to generate an offline/GitHub-Pages explainer report bound to real data files.
---

# `visual-explainer` (Repo-Local Dogfood v1)

> **Scope**: Kept repo-local in `RiskGuard` until a **2nd unrelated repository** reuses it (Rule of Two/Three). Do NOT register globally in CC-Switch before then.

## 1. Trigger Boundary (Zero Overlap)

- **Use when**: Converting real `reports/*.json`, benchmarks, ADRs, or failure galleries into a standalone plain-language + technical HTML explainer (`docs/index.html`) where every metric is bound to a real file receipt.
- **Do NOT use when**:
  - Building a live full-stack app, React/Vite UI, login flow, or real-time dashboard → use `web-dev`.
  - Creating a quick one-off chat widget without repo receipt binding → use `generative_ui`.
  - Generating illustrations, covers, or creative posters → use `image-gen-relay`.
  - Refactoring code or writing text-only ADRs → use `codebase-design`.

## 2. Hard Authoring Rules (4 Rules — Never Violate)

1. **Plain-first single narrative**: Lead with a 1-sentence analogy, Before/After cards, and an always-visible `<=4`-layer architecture overview. Put formulas/JSON paths inside `.tech-detail` toggled by CSS — never maintain two diverging full-text essays.
2. **Action titles**: Never write *"Figure 2: A/B Results"*. Write the conclusion (*"Live LLM vetoed 71.7% of good accounts and ran 5,000x slower"*).
3. **Zero-fabrication SSOT binding**: Every number MUST use `{{ref:<id>|<fmt>}}` pointing to a jailed relative `.json` file. Keep `SKIPPED_*`, `UNDERPOWERED`, `CONSERVATIVE_SAFE_MODE` visible as neutral/amber badges. **Never mark a KPI green when its 95% CI crosses zero.**
4. **HTML/CSS Grid for text, zero JS by default**: Render Chinese/English labels, bars, and discrete 3×3 sensitivity tables in native HTML/CSS Grid (CJK font stack + `tabular-nums` + `-$X.XX`), never continuous sliders over 9 discrete cells, and never inline `<script>` when CSS `:checked` + `<details>` suffice.

## 3. Exact Build & Verification Flow

```bash
# 1. Build & validate JSON spec (path jail, NaN rejection, honesty gates, zero JS, strict CSP)
python scripts/build_explainer.py build docs/explainer.spec.json --root . --out docs/index.html --check

# 2. Scan generated HTML & repo for path/secret/email leaks
python scripts/publish_audit.py .

# 3. Verify tests & mutation checks (traversal, NaN, XSS, CI-crossing-zero)
pytest -q tests/test_explainer.py

# 4. Visual QA (mandatory when CSS/layout changes): open docs/index.html in real browser
#    Check 1280x800 (desktop) & 390x844 (mobile): 0 horizontal overflow, CJK text crisp,
#    -$X.XX formatting, interactive CSS tabs switch cleanly, print preview keeps all 4 layers.
```

## 4. Anti-Bloat Discipline

- Keep this `SKILL.md` strictly `<= 120` lines. Move schema checks, color contrast math, and formatting into `scripts/build_explainer.py` (`--check`) rather than adding prose rules here.
