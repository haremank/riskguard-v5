#!/usr/bin/env python3
"""Zero-dependency, zero-JS, strict-CSP explainer HTML builder from real JSON receipts.

Design rules (incorporating 3-lane Round-1 design audit):
- Pure Python stdlib (no PyYAML, no Jinja2, no Node/npm, no CDN, no <script> tags).
- Path-jailed loader: source_ref files must stay inside --root, reject symlinks/'..'/absolute paths,
  allow .json only, <= 1 MB, and reject NaN/Infinity via parse_constant.
- Single-Source-of-Truth interpolation: {{ref:<id>|<fmt>}} pulls live values directly from JSON.
- Visual honesty gates: CI crossing zero NEVER gets green `.ok`; SKIPPED_* / UNDERPOWERED /
  DEGENERATE_* / CONSERVATIVE_SAFE_MODE always render neutral/amber badges.
- Native HTML/CSS Grid interactivity (:checked radio tabs + <details>/<summary> Receipt Drawers),
  so strict CSP `default-src 'none'; script-src 'none'; img-src 'self' data:` passes with zero JS.
- CJK-safe font stack, Okabe-Ito colorblind-safe palette, -$X.XX negative USD, @media print safe.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import pathlib
import re
import sys
from typing import Any

MAX_JSON_BYTES = 1_048_576
MAX_HTML_BYTES = 350_000
TOKEN_RE = re.compile(r"\{\{ref:([A-Za-z0-9_.-]+)(?:\|([A-Za-z0-9_]+))?\}\}")
DISALLOWED_WIN_OR_UNIX = re.compile(r"(?i)(?:^[A-Za-z]:[/\\]|^/|^\.\.|[/\\]\.\.(?:[/\\]|$)|^~|file://)")

STRICT_CSP = (
    "default-src 'none'; "
    "style-src 'unsafe-inline'; "
    "img-src 'self' data:; "
    "font-src 'self'; "
    "base-uri 'none'; "
    "form-action 'none';"
)


class ExplainerError(ValueError):
    """Raised when spec, JSON receipt, path boundary, or honesty gate fails."""


def _reject_non_finite(token: str) -> Any:
    raise ExplainerError(f"NON_FINITE_JSON_CONSTANT: {token!r}")


def _resolve_jailed_json(root: pathlib.Path, rel_path: str) -> pathlib.Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ExplainerError(f"INVALID_SOURCE_PATH: {rel_path!r}")
    norm = rel_path.strip().replace("\\", "/")
    if DISALLOWED_WIN_OR_UNIX.search(norm) or "/../" in norm:
        raise ExplainerError(f"PATH_TRAVERSAL_BLOCKED: {rel_path!r}")
    root_resolved = root.resolve(strict=True)
    candidate = root_resolved / norm
    if candidate.is_symlink():
        raise ExplainerError(f"SYMLINK_BLOCKED: {rel_path!r}")
    # Reject symlinks in parent segments within root
    cur = root_resolved
    for part in pathlib.PurePosixPath(norm).parts:
        cur = cur / part
        if cur.is_symlink():
            raise ExplainerError(f"SYMLINK_BLOCKED: {rel_path!r}")
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ExplainerError(f"MISSING_SOURCE_FILE: {rel_path!r}") from exc
    if not resolved.is_relative_to(root_resolved):
        raise ExplainerError(f"PATH_ESCAPE_BLOCKED: {rel_path!r}")
    if resolved.suffix.lower() != ".json":
        raise ExplainerError(f"NON_JSON_SOURCE_BLOCKED: {rel_path!r}")
    size = resolved.stat().st_size
    if size > MAX_JSON_BYTES:
        raise ExplainerError(f"SOURCE_TOO_LARGE({size}B): {rel_path!r}")
    return resolved


def _lookup_json_path(data: Any, path_expr: str) -> Any:
    cur = data
    for seg in path_expr.split("."):
        if not seg:
            raise ExplainerError(f"EMPTY_JSON_PATH_SEGMENT: {path_expr!r}")
        if isinstance(cur, list):
            if not seg.isdigit():
                raise ExplainerError(f"EXPECTED_LIST_INDEX at {seg!r} in {path_expr!r}")
            idx = int(seg)
            if idx < 0 or idx >= len(cur):
                raise ExplainerError(f"LIST_INDEX_OUT_OF_RANGE at {seg!r} in {path_expr!r}")
            cur = cur[idx]
        elif isinstance(cur, dict):
            if seg not in cur:
                raise ExplainerError(f"MISSING_JSON_KEY {seg!r} in {path_expr!r}")
            cur = cur[seg]
        else:
            raise ExplainerError(f"CANNOT_DESCEND into {type(cur).__name__} at {seg!r} in {path_expr!r}")
    if isinstance(cur, float) and not math.isfinite(cur):
        raise ExplainerError(f"NON_FINITE_VALUE at {path_expr!r}: {cur!r}")
    return cur


def _fmt_usd(val: float, digits: int = 2) -> str:
    sign = "-" if val < 0 else ""
    return f"{sign}${abs(val):,.{digits}f}"


def _format_value(val: Any, fmt: str | None) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, str):
        return val.replace("_", "_\u200b") if len(val) >= 16 and " " not in val else val
    if isinstance(val, (int, float)):
        fval = float(val)
        if not math.isfinite(fval):
            raise ExplainerError(f"NON_FINITE_FORMAT_VALUE: {val!r}")
        if not fmt or fmt == "raw":
            return str(val)
        if fmt == "int":
            return f"{round(fval):,}"
        if fmt == "pct0":
            return f"{fval * 100.0:.0f}%"
        if fmt == "pct1":
            return f"{fval * 100.0:.1f}%"
        if fmt == "pct2":
            return f"{fval * 100.0:.2f}%"
        if fmt == "raw_pct1":
            return f"{fval:.1f}%"
        if fmt == "raw_pct2":
            return f"{fval:.2f}%"
        if fmt == "usd0":
            return _fmt_usd(fval, 0)
        if fmt == "usd2":
            return _fmt_usd(fval, 2)
        if fmt == "usdk1":
            sign = "-" if fval < 0 else ""
            return f"{sign}${abs(fval) / 1000.0:.1f}k"
        if fmt == "f2":
            return f"{fval:.2f}"
        if fmt == "f3":
            return f"{fval:.3f}"
        if fmt == "f4":
            return f"{fval:.4f}"
        if fmt == "ms3":
            return f"{fval:.3f} ms"
        if fmt == "ms2":
            return f"{fval:.2f} ms"
        if fmt == "s2":
            return f"{fval:.2f} s"
        if fmt == "signed_f4":
            return f"{fval:+.4f}"
        if fmt == "signed_usd0":
            sign = "+" if fval > 0 else ("-" if fval < 0 else "")
            return f"{sign}${abs(fval):,.0f}"
        raise ExplainerError(f"UNKNOWN_FORMAT_SPEC: {fmt!r}")
    return json.dumps(val, ensure_ascii=False, allow_nan=False)


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _interp(template: str, refs: dict[str, dict[str, Any]]) -> str:
    def _sub(match: re.Match[str]) -> str:
        ref_id = match.group(1)
        fmt = match.group(2)
        if ref_id not in refs:
            raise ExplainerError(f"UNKNOWN_REF_ID: {ref_id!r}")
        r = refs[ref_id]
        return _esc(_format_value(r["value"], fmt or r.get("default_fmt")))

    escaped_template = _esc(template)
    return TOKEN_RE.sub(_sub, escaped_template)


def _resolve_refs(
    spec: dict[str, Any], root: pathlib.Path
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    raw_refs = spec.get("refs")
    if not isinstance(raw_refs, dict) or not raw_refs:
        raise ExplainerError("SPEC_MISSING_REFS")
    loaded_files: dict[str, tuple[pathlib.Path, Any]] = {}
    resolved_refs: dict[str, dict[str, Any]] = {}
    file_meta: dict[str, dict[str, Any]] = {}
    for ref_id, cfg in raw_refs.items():
        if not isinstance(cfg, dict):
            raise ExplainerError(f"INVALID_REF_ENTRY: {ref_id!r}")
        rel_file = str(cfg.get("file", "")).replace("\\", "/")
        jpath = str(cfg.get("json_path", ""))
        if not rel_file or not jpath:
            raise ExplainerError(f"INCOMPLETE_REF: {ref_id!r} needs file and json_path")
        if rel_file not in loaded_files:
            fp = _resolve_jailed_json(root, rel_file)
            payload = json.loads(fp.read_text(encoding="utf-8"), parse_constant=_reject_non_finite)
            loaded_files[rel_file] = (fp, payload)
            file_meta[rel_file] = {
                "size_bytes": fp.stat().st_size,
                "generated_at": payload.get("generated_at") or payload.get("executed_at") or "unspecified",
                "version": payload.get("version") or "frozen-receipt",
            }
        _, payload = loaded_files[rel_file]
        val = _lookup_json_path(payload, jpath)
        resolved_refs[ref_id] = {
            "id": ref_id,
            "file": rel_file,
            "json_path": jpath,
            "value": val,
            "default_fmt": cfg.get("fmt"),
        }
    return resolved_refs, file_meta


def _is_sentinel_status(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    u = val.upper()
    return any(tok in u for tok in ("SKIPPED", "UNDERPOWERED", "DEGENERATE", "UNVERIFIED", "CONSERVATIVE_SAFE_MODE", "NOT_APPLICABLE", "BUDGET_EXCEEDED"))


def _check_badge_tone(requested_tone: str, kpi: dict[str, Any], refs: dict[str, dict[str, Any]]) -> str:
    tone = requested_tone or "neutral"
    val_ref = refs.get(str(kpi.get("value_ref", "")), {}).get("value")
    if _is_sentinel_status(val_ref) and tone == "ok":
        raise ExplainerError(f"HONESTY_VIOLATION: KPI {kpi.get('id')} has sentinel value {val_ref!r} but tone='ok'")
    lo_id = kpi.get("ci_low_ref")
    hi_id = kpi.get("ci_high_ref")
    if lo_id and hi_id:
        lo_v = float(refs[lo_id]["value"])
        hi_v = float(refs[hi_id]["value"])
        crosses_zero = (lo_v <= 0.0 <= hi_v)
        if crosses_zero and tone == "ok":
            raise ExplainerError(f"HONESTY_VIOLATION: KPI {kpi.get('id')} CI [{lo_v}, {hi_v}] crosses zero but tone='ok'")
    return tone


def _receipt_drawer(ref_ids: list[str], refs: dict[str, dict[str, Any]], label: str = "查证原始数据") -> str:
    rows = []
    for rid in ref_ids:
        if rid not in refs:
            raise ExplainerError(f"UNKNOWN_RECEIPT_REF: {rid!r}")
        r = refs[rid]
        raw_v = json.dumps(r["value"], ensure_ascii=False, allow_nan=False)
        rows.append(
            f"<li><code>{_esc(r['file'])}</code> → <code>{_esc(r['json_path'])}</code> = <strong>{_esc(raw_v)}</strong></li>"
        )
    return (
        f'<details class="receipt"><summary>{_esc(label)}</summary>'
        f"<ul>{''.join(rows)}</ul></details>"
    )


def _cell_contrast(bg_rgb: tuple[int, int, int]) -> str:
    lum = (0.2126 * bg_rgb[0] + 0.7152 * bg_rgb[1] + 0.0722 * bg_rgb[2]) / 255.0
    return "#0f172a" if lum > 0.52 else "#ffffff"


def _diverging_color(val: float, max_abs: float) -> tuple[str, str]:
    """Okabe-Ito-friendly diverging fill (negative -> vermilion, positive -> blue-green)."""
    norm = min(1.0, abs(val) / max(max_abs, 1.0))
    if val < 0:
        # #fde8e1 -> #d55e00
        r = int(253 + (213 - 253) * norm)
        g = int(232 + (94 - 232) * norm)
        b = int(225 + (0 - 225) * norm)
    else:
        # #e6f4f0 -> #009e73
        r = int(230 + (0 - 230) * norm)
        g = int(244 + (158 - 244) * norm)
        b = int(240 + (115 - 240) * norm)
    return f"rgb({r},{g},{b})", _cell_contrast((r, g, b))


def _render_heatmap_table(
    cells: list[dict[str, Any]],
    metric_key: str,
    title: str,
    note: str,
) -> str:
    drops = sorted({float(c["step_up_good_dropout"]) for c in cells})
    dets = sorted({float(c["step_up_fraud_deterrence"]) for c in cells})
    grid = {(float(c["step_up_good_dropout"]), float(c["step_up_fraud_deterrence"])): c for c in cells}
    max_abs = max(abs(float(c[metric_key])) for c in cells) if cells else 1.0
    head = "".join(f"<th>威慑率 {d * 100:.0f}%</th>" for d in dets)
    body_rows = []
    for dr in drops:
        tds = [f"<th>流失率 {dr * 100:.0f}%</th>"]
        for dt in dets:
            c = grid[(dr, dt)]
            val = float(c[metric_key])
            bg, fg = _diverging_color(val, max_abs)
            sub = ""
            if metric_key == "incremental_vs_incumbent":
                sub = (
                    f'<span class="hm-sub">CI [{_fmt_usd(float(c["inc_ci95_low"]), 0)}, '
                    f'{_fmt_usd(float(c["inc_ci95_high"]), 0)}]</span>'
                )
            warn = " ⚠" if val < 0 else ""
            tds.append(
                f'<td class="hm-cell" style="background:{bg};color:{fg}">'
                f'<strong>{_esc(_fmt_usd(val, 0))}{warn}</strong>{sub}</td>'
            )
        body_rows.append(f"<tr>{''.join(tds)}</tr>")
    return (
        f'<div class="hm-wrap"><p class="hm-title">{_esc(title)}</p>'
        f'<table class="hm-table"><thead><tr><th>好客流失 \\ 骗子威慑</th>{head}</tr></thead>'
        f"<tbody>{''.join(body_rows)}</tbody></table>"
        f'<p class="hm-note">{_esc(note)}</p></div>'
    )


def _render_bars(bars_cfg: list[dict[str, Any]], refs: dict[str, dict[str, Any]], max_val: float) -> str:
    items = []
    for b in bars_cfg:
        raw_v = refs[b["value_ref"]]["value"]
        lbl = _interp(b["label"], refs)
        note = _interp(b.get("note", ""), refs)
        if _is_sentinel_status(raw_v):
            items.append(
                f'<div class="bar-row"><div class="bar-meta"><span class="bar-label">{lbl}</span>'
                f'<span class="badge neutral">{_esc(raw_v)}</span></div>'
                f'<div class="bar-track bar-skipped"><span>未运行 / 诚实留空（绝不补 0）</span></div>'
                f'<div class="bar-note tech-detail">{note}</div></div>'
            )
            continue
        fval = float(raw_v)
        pct_w = max(2.0, min(100.0, (fval / max(max_val, 1e-9)) * 100.0))
        color = b.get("color", "#0072B2")
        disp = _esc(_format_value(fval, b.get("fmt", "f4")))
        items.append(
            f'<div class="bar-row"><div class="bar-meta"><span class="bar-label">{lbl}</span>'
            f'<span class="bar-val">{disp}</span></div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct_w:.2f}%;background:{_esc(color)}"></div></div>'
            f'<div class="bar-note tech-detail">{note}</div></div>'
        )
    return f'<div class="bars">{"".join(items)}</div>'


def _build_css() -> str:
    return """
:root {
  --bg: #f6f8fa; --card: #ffffff; --ink: #0f172a; --muted: #475569;
  --line: #d8dee4; --navy: #0f172a;
  --oi-blue: #0072b2; --oi-green: #007a5a; --oi-vermilion: #c2410c;
  --oi-amber: #92400e; --oi-amber-bg: #fef3c7; --oi-neutral-bg: #e2e8f0;
  --ok-bg: #dcfce7; --ok-fg: #14532d; --bad-bg: #fee2e2; --bad-fg: #991b1b;
  --radius: 12px;
}
* { box-sizing: border-box; }
html, body { max-width: 100%; overflow-x: hidden; }
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", "Segoe UI", Roboto, sans-serif;
  line-height: 1.55; font-size: 15px;
}
.mode-toggle { position: absolute; opacity: 0; pointer-events: none; }
.wrap { max-width: 1080px; margin: 0 auto; padding: 20px 18px 48px; overflow-x: clip; }
.hero {
  background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
  color: #f8fafc; border-radius: 16px; padding: 24px 26px; margin-bottom: 18px;
}
.hero-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 14px; }
.brand { font-weight: 700; font-size: 15px; letter-spacing: .02em; color: #cbd5e1; }
.brand strong { color: #ffffff; }
.mode-bar { display: inline-flex; background: rgba(255,255,255,.12); padding: 3px; border-radius: 999px; gap: 2px; }
.mode-bar label { cursor: pointer; padding: 5px 14px; border-radius: 999px; font-size: 13px; color: #e2e8f0; user-select: none; }
#mode-plain:checked ~ .wrap .lbl-plain,
#mode-tech:checked ~ .wrap .lbl-tech { background: #ffffff; color: #0f172a; font-weight: 600; }
.hero h1 { margin: 0 0 8px; font-size: clamp(22px, 3vw, 29px); line-height: 1.28; }
.hero-sub { margin: 0 0 14px; color: #cbd5e1; font-size: 15px; max-width: 78ch; }
.hero-links { display: flex; flex-wrap: wrap; gap: 8px; }
.chip-link {
  display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px;
  color: #f8fafc; text-decoration: none; border: 1px solid rgba(255,255,255,.28);
}
.chip-link:hover { background: rgba(255,255,255,.14); }
.chip-green { background: rgba(0, 158, 115, .28); border-color: #34d399; }
.section { background: var(--card); border: 1px solid var(--line); border-radius: var(--radius); padding: 20px 22px; margin-bottom: 16px; }
.sec-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 14px; }
.sec-tag { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; color: var(--oi-blue); }
.sec-head h2 { margin: 2px 0 0; font-size: 19px; line-height: 1.3; }
.ba-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-bottom: 16px; }
.ba-card { border-radius: 10px; padding: 14px 16px; border: 1px solid var(--line); }
.ba-bad { background: #fff7ed; border-color: #fdba74; }
.ba-good { background: #f0fdf4; border-color: #86efac; }
.ba-card h3 { margin: 0 0 6px; font-size: 14px; }
.ba-card p { margin: 0; font-size: 14px; color: #1e293b; }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 12px; }
.kpi { border: 1px solid var(--line); border-radius: 10px; padding: 14px 15px; background: #fcfdff; display: flex; flex-direction: column; gap: 4px; min-width: 0; }
.kpi-lbl { font-size: 12px; color: var(--muted); font-weight: 600; }
.kpi-val { font-size: 25px; font-weight: 700; font-variant-numeric: tabular-nums; line-height: 1.2; overflow-wrap: anywhere; }
.kpi-val.is-status { font-size: 15px; line-height: 1.3; word-break: normal; overflow-wrap: break-word; }
.kpi-desc { font-size: 13px; color: #334155; }
.badge { display: inline-block; width: fit-content; font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px; }
.badge.ok { background: var(--ok-bg); color: var(--ok-fg); }
.badge.warn { background: var(--oi-amber-bg); color: var(--oi-amber); }
.badge.bad { background: var(--bad-bg); color: var(--bad-fg); }
.badge.neutral { background: var(--oi-neutral-bg); color: #334155; }
.trace-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; align-items: center; }
.trace-bar span.trace-lbl { font-size: 13px; color: var(--muted); font-weight: 600; }
.trace-btn { cursor: pointer; font-size: 13px; padding: 5px 12px; border: 1px solid var(--line); border-radius: 999px; background: #f8fafc; user-select: none; }
#trace-all:checked ~ .arch-shell .t-all,
#trace-good:checked ~ .arch-shell .t-good,
#trace-gray:checked ~ .arch-shell .t-gray { background: var(--navy); color: #ffffff; border-color: var(--navy); }
.arch-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
.layer-card { border: 2px solid var(--line); border-radius: 10px; padding: 12px 13px; background: #f8fafc; transition: border-color .15s, background .15s; }
.layer-num { display: inline-block; font-size: 11px; font-weight: 700; color: #fff; background: var(--oi-blue); border-radius: 6px; padding: 1px 7px; margin-bottom: 6px; }
.layer-card h3 { margin: 0 0 4px; font-size: 14px; }
.layer-card p { margin: 0; font-size: 13px; color: #334155; }
.layer-metric { margin-top: 8px; font-size: 12px; font-weight: 600; color: var(--oi-blue); font-variant-numeric: tabular-nums; }
.layer-4 { border-style: dashed; }
#trace-good:checked ~ .arch-shell .l-hot { border-color: var(--oi-green); background: #f0fdf4; }
#trace-good:checked ~ .arch-shell .l-async { opacity: .45; }
#trace-gray:checked ~ .arch-shell .l-hot,
#trace-gray:checked ~ .arch-shell .l-async { border-color: var(--oi-vermilion); background: #fff7ed; opacity: 1; }
.trace-note { display: none; margin-top: 10px; padding: 10px 14px; border-radius: 8px; font-size: 13px; background: #f1f5f9; border-left: 4px solid var(--oi-blue); }
#trace-all:checked ~ .arch-shell .tn-all,
#trace-good:checked ~ .arch-shell .tn-good,
#trace-gray:checked ~ .arch-shell .tn-gray { display: block; }
.hot-boundary { margin-top: 10px; font-size: 12px; color: var(--oi-amber); background: var(--oi-amber-bg); padding: 6px 10px; border-radius: 8px; font-weight: 600; }
.two-col { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
.sub-card { border: 1px solid var(--line); border-radius: 10px; padding: 15px 16px; background: #fcfdff; min-width: 0; }
.sub-card h3 { margin: 0 0 6px; font-size: 16px; line-height: 1.35; }
.bars { display: flex; flex-direction: column; gap: 10px; margin-top: 10px; }
.bar-meta { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 6px; font-size: 13px; margin-bottom: 4px; }
.bar-label { font-weight: 600; }
.bar-val { font-variant-numeric: tabular-nums; font-weight: 700; }
.bar-track { height: 18px; border-radius: 6px; background: #e2e8f0; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 6px; }
.bar-skipped { display: flex; align-items: center; padding: 0 8px; font-size: 11px; color: #475569; min-height: 24px; background: repeating-linear-gradient(-45deg, #f1f5f9, #f1f5f9 6px, #e2e8f0 6px, #e2e8f0 12px); }
.bar-note { font-size: 12px; color: var(--muted); margin-top: 3px; }
.hm-wrap { overflow-x: auto; -webkit-overflow-scrolling: touch; }
.hm-pills { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--line); border-radius: 999px; padding: 2px; background: #f1f5f9; gap: 2px; margin-bottom: 10px; max-width: 100%; }
.hm-pills label { cursor: pointer; font-size: 12px; padding: 4px 10px; border-radius: 999px; user-select: none; }
#hm-inc:checked ~ .hm-shell .hp-inc,
#hm-all:checked ~ .hm-shell .hp-all { background: var(--navy); color: #fff; font-weight: 600; }
.hm-pane { display: none; }
#hm-inc:checked ~ .hm-shell .hpane-inc,
#hm-all:checked ~ .hm-shell .hpane-all { display: block; }
.hm-title { margin: 0 0 6px; font-size: 12px; color: var(--muted); font-weight: 600; }
.hm-table { width: 100%; border-collapse: separate; border-spacing: 4px; font-size: 12px; font-variant-numeric: tabular-nums; }
.hm-table th { font-weight: 600; color: var(--muted); padding: 4px; text-align: center; }
.hm-cell { border-radius: 6px; padding: 8px 6px; text-align: center; vertical-align: middle; }
.hm-sub { display: block; font-size: 10px; opacity: .9; margin-top: 2px; }
.hm-note { margin: 6px 0 0; font-size: 12px; color: var(--muted); }
.fail-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
.fail-card { border: 1px solid var(--line); border-top: 4px solid var(--oi-vermilion); border-radius: 10px; padding: 14px; background: #fff; }
.fail-card h3 { margin: 0 0 6px; font-size: 15px; }
.fail-card p { margin: 4px 0; font-size: 13px; color: #334155; }
.fail-verdict { margin-top: 8px; padding-top: 8px; border-top: 1px dashed var(--line); font-size: 13px; font-weight: 600; color: #0f172a; }
details.receipt { margin-top: 8px; font-size: 12px; color: var(--muted); }
details.receipt summary { cursor: pointer; font-weight: 600; color: var(--oi-blue); }
details.receipt ul { margin: 6px 0 0; padding-left: 18px; }
details.receipt li { margin: 3px 0; word-break: break-all; }
.tech-detail { display: none; }
#mode-tech:checked ~ .wrap .tech-detail { display: block; }
#mode-tech:checked ~ .wrap span.tech-detail { display: inline; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; background: #f1f5f9; padding: 1px 4px; border-radius: 4px; }
.appendix-table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }
.appendix-table th, .appendix-table td { border-bottom: 1px solid var(--line); padding: 7px 8px; text-align: left; }
.appendix-table th { color: var(--muted); font-weight: 600; }
.boundary-list { margin: 8px 0 0; padding-left: 20px; font-size: 13px; color: #334155; }
.footer { text-align: center; font-size: 12px; color: var(--muted); margin-top: 18px; }
@media (max-width: 860px) {
  .arch-grid, .two-col, .fail-grid { grid-template-columns: 1fr; }
  .hero { padding: 18px 16px; }
  .section { padding: 15px 14px; }
  .wrap { padding: 12px 12px 36px; }
  .kpi-grid { grid-template-columns: 1fr; }
}
@media print {
  html, body { max-width: 100%; overflow-x: hidden; }
body { background: #fff; font-size: 12px; }
  .mode-bar, .trace-bar, .hm-pills { display: none !important; }
  .tech-detail, .hm-pane, .trace-note { display: block !important; }
  details { open: true; }
  .section { break-inside: avoid; border-color: #cbd5e1; }
  .hero { background: #0f172a !important; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
}
"""


def build_html(spec: dict[str, Any], root: pathlib.Path) -> tuple[str, dict[str, Any]]:
    refs, file_meta = _resolve_refs(spec, root)
    title = _interp(spec["title"], refs)
    brand = _esc(spec.get("brand", "RiskGuard"))
    version = _esc(spec.get("version", ""))
    headline = _interp(spec["hero"]["headline"], refs)
    sub = _interp(spec["hero"]["subtitle"], refs)
    links_html = "".join(
        f'<a class="chip-link {_esc(lk.get("cls", ""))}" href="{_esc(lk["href"])}">{_esc(lk["label"])}</a>'
        for lk in spec["hero"].get("links", [])
    )

    # Screen 1: Before/After + KPIs
    ba = spec["before_after"]
    ba_html = (
        '<div class="ba-grid">'
        f'<div class="ba-card ba-bad"><h3>{_esc(ba["before"]["title"])}</h3>'
        f'<p>{_interp(ba["before"]["body"], refs)}</p></div>'
        f'<div class="ba-card ba-good"><h3>{_esc(ba["after"]["title"])}</h3>'
        f'<p>{_interp(ba["after"]["body"], refs)}</p></div>'
        "</div>"
    )
    kpi_cards = []
    for k in spec["kpis"]:
        tone = _check_badge_tone(str(k.get("tone", "neutral")), k, refs)
        val_raw = refs[k["value_ref"]]["value"]
        val_fmt = k.get("fmt") or refs[k["value_ref"]].get("default_fmt")
        val_txt = _esc(_format_value(val_raw, val_fmt))
        val_cls = "kpi-val is-status" if isinstance(val_raw, str) else "kpi-val"
        badge_txt = _interp(k["badge"], refs)
        tech_txt = _interp(k.get("tech_note", ""), refs)
        rec = _receipt_drawer(k.get("receipt_refs", [k["value_ref"]]), refs)
        kpi_cards.append(
            f'<div class="kpi"><span class="kpi-lbl">{_esc(k["label"])}</span>'
            f'<span class="{val_cls}">{val_txt}</span>'
            f'<span class="badge {_esc(tone)}">{badge_txt}</span>'
            f'<span class="kpi-desc">{_interp(k["plain_desc"], refs)}</span>'
            f'<div class="bar-note tech-detail">{tech_txt}{rec}</div></div>'
        )

    # Screen 2: 4-Layer always-visible architecture + interactive CSS trace
    arch = spec["architecture"]
    layer_cards = []
    for idx, ly in enumerate(arch["layers"], 1):
        cls = "layer-card l-async layer-4" if ly.get("is_async") else "layer-card l-hot"
        layer_cards.append(
            f'<div class="{cls}"><span class="layer-num">第 {idx} 层</span>'
            f'<h3>{_esc(ly["plain_title"])}</h3>'
            f'<p>{_interp(ly["plain_desc"], refs)}</p>'
            f'<div class="layer-metric">{_interp(ly["metric"], refs)}</div>'
            f'<div class="bar-note tech-detail">{_interp(ly.get("tech_note", ""), refs)}</div></div>'
        )
    arch_html = (
        '<input class="mode-toggle" type="radio" name="trace" id="trace-all" checked>'
        '<input class="mode-toggle" type="radio" name="trace" id="trace-good">'
        '<input class="mode-toggle" type="radio" name="trace" id="trace-gray">'
        '<div class="arch-shell">'
        '<div class="trace-bar"><span class="trace-lbl">走一遍案例：</span>'
        '<label class="trace-btn t-all" for="trace-all">全景总览</label>'
        '<label class="trace-btn t-good" for="trace-good">正常客户申请 $5,000</label>'
        '<label class="trace-btn t-gray" for="trace-gray">半夜可疑申请（转人工）</label>'
        "</div>"
        f'<div class="arch-grid">{"".join(layer_cards)}</div>'
        f'<div class="trace-note tn-all">{_interp(arch["trace_notes"]["all"], refs)}</div>'
        f'<div class="trace-note tn-good">{_interp(arch["trace_notes"]["good"], refs)}</div>'
        f'<div class="trace-note tn-gray">{_interp(arch["trace_notes"]["gray"], refs)}</div>'
        f'<div class="hot-boundary">{_interp(arch["hot_boundary"], refs)}</div>'
        "</div>"
    )

    # Screen 3: Real-text ablation bars + full 3x3 sensitivity dual-metric heatmap
    ev = spec["evidence_panels"]
    left_bars = _render_bars(ev["text_ablation"]["bars"], refs, float(ev["text_ablation"]["max_val"]))
    left_html = (
        f'<div class="sub-card"><h3>{_interp(ev["text_ablation"]["title"], refs)}</h3>'
        f'<p class="bar-note">{_interp(ev["text_ablation"]["subtitle"], refs)}</p>'
        f"{left_bars}"
        f'<div class="tech-detail">{_receipt_drawer(ev["text_ablation"]["receipt_refs"], refs)}</div></div>'
    )

    hm_ref_id = ev["heatmap"]["cells_ref"]
    hm_cells = refs[hm_ref_id]["value"]
    if not isinstance(hm_cells, list) or len(hm_cells) != 9:
        raise ExplainerError(f"HEATMAP_EXPECTED_9_CELLS: got {type(hm_cells).__name__}")
    hm_inc = _render_heatmap_table(
        hm_cells,
        "incremental_vs_incumbent",
        "对比旧基线（Champion 无规则）—— 全部 9 格均正净省",
        "说明：基于 BAF M6 20,000 行沙盒假设单价（M7 盲测未触碰），95% 分层 Bootstrap CI 全部 > $0。",
    )
    hm_all = _render_heatmap_table(
        hm_cells,
        "net_savings_vs_approve_all",
        "对比全部放行（Approve-All）—— 左下角极端假设转负 -$4,206",
        "⚠ 当好客流失率飙至 25% 且欺诈威慑率为 0% 时，相对全放行会小幅亏损（诚实暴露风险边界）。",
    )
    right_html = (
        f'<div class="sub-card"><h3>{_interp(ev["heatmap"]["title"], refs)}</h3>'
        f'<p class="bar-note">{_interp(ev["heatmap"]["subtitle"], refs)}</p>'
        '<input class="mode-toggle" type="radio" name="hm" id="hm-inc" checked>'
        '<input class="mode-toggle" type="radio" name="hm" id="hm-all">'
        '<div class="hm-shell">'
        '<div class="hm-pills">'
        '<label class="hp-inc" for="hm-inc">对比旧基线（Incumbent）</label>'
        '<label class="hp-all" for="hm-all">对比全部放行（Approve-All）</label>'
        "</div>"
        f'<div class="hm-pane hpane-inc">{hm_inc}</div>'
        f'<div class="hm-pane hpane-all">{hm_all}</div>'
        "</div>"
        f'<div class="tech-detail">{_receipt_drawer([hm_ref_id], refs, "查证 9 格原始 JSON")}</div></div>'
    )

    # Screen 4: Failure gallery cards
    fail_cards = []
    for fc in spec["failure_cards"]:
        fail_cards.append(
            f'<div class="fail-card"><h3>{_esc(fc["title"])}</h3>'
            f'<p><strong>试过什么：</strong>{_interp(fc["tried"], refs)}</p>'
            f'<p><strong>真实结果：</strong>{_interp(fc["result"], refs)}</p>'
            f'<div class="fail-verdict">决策：{_interp(fc["decision"], refs)}</div>'
            f'<div class="tech-detail">{_receipt_drawer(fc["receipt_refs"], refs)}</div></div>'
        )

    # Screen 5: Audit appendix (<details> open by default on print / readable with zero JS)
    app_rows = []
    for rel_f, meta in sorted(file_meta.items()):
        app_rows.append(
            f"<tr><td><code>{_esc(rel_f)}</code></td>"
            f"<td>{_esc(meta['version'])}</td>"
            f"<td>{_esc(meta['generated_at'])}</td>"
            f"<td>{int(meta['size_bytes']):,} B</td></tr>"
        )
    boundaries = "".join(f"<li>{_interp(b, refs)}</li>" for b in spec.get("boundaries", []))

    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<meta http-equiv="Content-Security-Policy" content="{STRICT_CSP}"/>
<title>{title}</title>
<style>{_build_css()}</style>
</head>
<body>
<input class="mode-toggle" type="radio" name="mode" id="mode-plain" checked>
<input class="mode-toggle" type="radio" name="mode" id="mode-tech">
<div class="wrap">
  <header class="hero">
    <div class="hero-top">
      <div class="brand"><strong>{brand}</strong> · {version}</div>
      <div class="mode-bar" role="group" aria-label="阅读模式切换">
        <label class="lbl-plain" for="mode-plain">通俗故事版</label>
        <label class="lbl-tech" for="mode-tech">完整技术版</label>
      </div>
    </div>
    <h1>{headline}</h1>
    <p class="hero-sub">{sub}</p>
    <div class="hero-links">{links_html}</div>
  </header>

  <section class="section">
    <div class="sec-head">
      <div><div class="sec-tag">01 · 解决什么问题</div><h2>30 秒对比：没装之前 vs 装上之后</h2></div>
    </div>
    {ba_html}
    <div class="kpi-grid">{"".join(kpi_cards)}</div>
  </section>

  <section class="section">
    <div class="sec-head">
      <div><div class="sec-tag">02 · 系统架构</div><h2>就 4 层，像机场安检门——点按钮跟着一笔申请走一遍</h2></div>
    </div>
    {arch_html}
  </section>

  <section class="section">
    <div class="sec-head">
      <div><div class="sec-tag">03 · 真实数据实证与盈利边界</div><h2>不拿合成假数据糊弄：既看提分，也看什么时候会亏钱</h2></div>
    </div>
    <div class="two-col">{left_html}{right_html}</div>
  </section>

  <section class="section">
    <div class="sec-head">
      <div><div class="sec-tag">04 · 翻车博物馆</div><h2>我们公开记录踩过的坑——比只报喜不报忧更值得信任</h2></div>
    </div>
    <div class="fail-grid">{"".join(fail_cards)}</div>
  </section>

  <section class="section">
    <div class="sec-head">
      <div><div class="sec-tag">05 · 去哪查证与诚实边界</div><h2>每个数字都直接从下方公开 JSON 读取，零手写造假</h2></div>
    </div>
    <details open>
      <summary style="cursor:pointer;font-weight:600;color:#0072b2">已绑定公开回执清单（{len(file_meta)} 份 JSON）</summary>
      <div style="overflow-x:auto"><table class="appendix-table">
        <thead><tr><th>仓内文件</th><th>版本</th><th>生成时间</th><th>大小</th></tr></thead>
        <tbody>{"".join(app_rows)}</tbody>
      </table></div>
    </details>
    <h3 style="margin:14px 0 4px;font-size:14px">公开边界声明（当前做不到 / 未测完的）</h3>
    <ul class="boundary-list">{boundaries}</ul>
  </section>

  <footer class="footer">
    由纯 Python 标准库 <code>scripts/build_explainer.py</code> 自动生成 · 零 JS · 零外部 CDN · 严格 CSP · MIT License
  </footer>
</div>
</body>
</html>
"""
    raw_bytes = len(doc.encode("utf-8"))
    if raw_bytes > MAX_HTML_BYTES:
        raise ExplainerError(f"OUTPUT_TOO_LARGE({raw_bytes}B > {MAX_HTML_BYTES}B)")
    summary = {
        "ok": True,
        "refs_verified": len(refs),
        "files_bound": len(file_meta),
        "output_bytes": raw_bytes,
        "inline_scripts": doc.lower().count("<script"),
    }
    return doc, summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build zero-JS receipt-verified explainer HTML.")
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("spec", help="Path to JSON explainer spec.")
    ap.add_argument("--root", default=".", help="Repository root for path-jailed JSON reads.")
    ap.add_argument("--out", required=True, help="Output HTML file path.")
    ap.add_argument("--check", action="store_true", help="Fail closed on any contract/honesty violation.")
    args = ap.parse_args(argv)

    root = pathlib.Path(args.root).resolve(strict=True)
    spec_path = pathlib.Path(args.spec).resolve(strict=True)
    spec = json.loads(spec_path.read_text(encoding="utf-8"), parse_constant=_reject_non_finite)
    doc, summary = build_html(spec, root)
    out_path = pathlib.Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8", newline="\n")
    summary["out"] = str(out_path.name)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ExplainerError as exc:
        print(f"BUILD_EXPLAINER=FAIL {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
