'use strict';

// Strict XSS-safe DOM builder: all dynamic values flow strictly through textContent/attributes.
function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined) continue;
      if (k === 'className') node.className = v;
      else if (k === 'text') node.textContent = String(v);
      else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2), v);
      else if (k === 'dataset' && typeof v === 'object') {
        for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
      } else {
        node.setAttribute(k, String(v));
      }
    }
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.appendChild(typeof child === 'string' ? document.createTextNode(child) : child);
  }
  return node;
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function fmtSignedPct(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
  const n = Number(v) * 100;
  return `${n >= 0 ? '+' : ''}${n.toFixed(2)}%`;
}

function fmtNum(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
  return Number(v).toFixed(digits);
}

function fmtPct(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
  return `${(Number(v) * 100).toFixed(digits)}%`;
}

function actionPill(act) {
  const cls = act === 'approve' ? 'ok' : (act === 'step_up_cap' ? 'amber' : (act === 'reject' ? 'red' : 'info'));
  return el('span', { className: `pill ${cls}`, text: act || '—' });
}

async function apiFetch(url, opts = {}) {
  const resp = await fetch(url, opts);
  const ct = resp.headers.get('content-type') || '';
  const data = ct.includes('application/json') ? await resp.json() : { detail: await resp.text() };
  return { ok: resp.ok, status: resp.status, headers: resp.headers, data };
}

// Separate per-tab state to eliminate cross-tab selection pollution.
const state = {
  samples: [],
  evalDecisionId: null,
  queueDecisionId: null,
  queueFilter: 'all',
  selectedRatio: 'fn_fp_10_to_1',
  summaryData: null,
  inFlight: new Set(),
};

const SVG_NS = 'http://www.w3.org/2000/svg';
function svgEl(tag, attrs, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined) continue;
      if (k === 'text') node.textContent = String(v);
      else node.setAttribute(k, String(v));
    }
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.appendChild(typeof child === 'string' ? document.createTextNode(child) : child);
  }
  return node;
}

function renderParetoPanel(summary, ratioKey) {
  const wrap = document.getElementById('paretoSvgWrap');
  const meta = document.getElementById('paretoMetaGrid');
  const note = document.getElementById('abHonestyNote');
  if (!wrap || !meta || !note) return;
  clear(wrap);
  clear(meta);
  const ab = summary?.ab_benchmark;
  const m7 = summary?.m7;
  const grid = ab?.m4_m5_cost_ratio_grid || {};
  const tiers = m7?.funnel_and_friction_m7?.tiers || {};
  const sel = grid[ratioKey] || grid.fn_fp_10_to_1;
  const np5 = grid.neyman_pearson_fpr_le_5pct;

  const svg = svgEl('svg', {
    viewBox: '0 0 820 265',
    role: 'img',
    'aria-label': 'M4-M5 成本比帕累托前沿与 M7 四层决策漏斗联动图',
  });
  // Left chart: Recall vs FPR across 10:1 / 20:1 / 50:1 cost ratios
  const px0 = 58, py0 = 32, pw = 320, ph = 185;
  svg.appendChild(svgEl('text', { x: px0, y: 18, fill: '#0f172a', 'font-size': 13, 'font-weight': 700, text: 'M4–M5 成本比工作点（Recall vs FPR）' }));
  svg.appendChild(svgEl('rect', { x: px0, y: py0, width: pw, height: ph, fill: '#f8fafc', stroke: '#cbd5e1' }));
  // Reference grid & labels
  [0, 0.25, 0.5, 0.75, 1.0].forEach(yv => {
    const yy = py0 + ph - yv * ph;
    svg.appendChild(svgEl('line', { x1: px0, y1: yy, x2: px0 + pw, y2: yy, stroke: '#e2e8f0', 'stroke-width': 1 }));
    svg.appendChild(svgEl('text', { x: px0 - 8, y: yy + 4, fill: '#64748b', 'font-size': 10, 'text-anchor': 'end', text: `${Math.round(yv * 100)}%` }));
  });
  const maxFpr = 0.18;
  [0, 0.05, 0.10, 0.15].forEach(xv => {
    const xx = px0 + (xv / maxFpr) * pw;
    svg.appendChild(svgEl('line', { x1: xx, y1: py0, x2: xx, y2: py0 + ph, stroke: xv === 0.05 ? '#009E73' : '#e2e8f0', 'stroke-dasharray': xv === 0.05 ? '4 3' : '', 'stroke-width': xv === 0.05 ? 1.4 : 1 }));
    svg.appendChild(svgEl('text', { x: xx, y: py0 + ph + 16, fill: xv === 0.05 ? '#065f46' : '#64748b', 'font-size': 10, 'text-anchor': 'middle', text: `${Math.round(xv * 100)}%` }));
  });
  svg.appendChild(svgEl('text', { x: px0 + pw / 2, y: py0 + ph + 34, fill: '#475569', 'font-size': 11, 'text-anchor': 'middle', text: 'FPR（绿虚线：≤5% 门限）' }));

  const pts = [
    { key: 'fn_fp_10_to_1', label: '10:1', color: '#0072B2' },
    { key: 'fn_fp_20_to_1', label: '20:1', color: '#E69F00' },
    { key: 'fn_fp_50_to_1', label: '50:1', color: '#D55E00' },
  ].filter(p => grid[p.key]);
  if (pts.length >= 2) {
    const dPath = pts.map((p, i) => {
      const cx = px0 + Math.min(1, grid[p.key].fpr / maxFpr) * pw;
      const cy = py0 + ph - grid[p.key].recall * ph;
      return `${i === 0 ? 'M' : 'L'}${cx.toFixed(1)},${cy.toFixed(1)}`;
    }).join(' ');
    svg.appendChild(svgEl('path', { d: dPath, fill: 'none', stroke: '#64748b', 'stroke-width': 2 }));
  }
  pts.forEach(p => {
    const row = grid[p.key];
    const cx = px0 + Math.min(1, row.fpr / maxFpr) * pw;
    const cy = py0 + ph - row.recall * ph;
    const active = p.key === ratioKey;
    svg.appendChild(svgEl('circle', {
      cx: cx.toFixed(1), cy: cy.toFixed(1), r: active ? 9 : 6,
      fill: p.color, stroke: active ? '#0f172a' : '#fff', 'stroke-width': active ? 2.5 : 1.5,
    }));
    svg.appendChild(svgEl('text', {
      x: (cx + 10).toFixed(1), y: (cy + (p.key === 'fn_fp_50_to_1' ? 14 : -8)).toFixed(1),
      fill: '#0f172a', 'font-size': active ? 12 : 10, 'font-weight': active ? 700 : 500,
      text: `${p.label} (R=${(row.recall * 100).toFixed(1)}%)`,
    }));
  });
  if (np5) {
    const nx = px0 + Math.min(1, np5.fpr / maxFpr) * pw;
    const ny = py0 + ph - np5.recall * ph;
    svg.appendChild(svgEl('rect', { x: (nx - 5).toFixed(1), y: (ny - 5).toFixed(1), width: 10, height: 10, fill: '#009E73', stroke: '#fff' }));
    svg.appendChild(svgEl('text', { x: (nx + 10).toFixed(1), y: (ny + 14).toFixed(1), fill: '#065f46', 'font-size': 10, text: `NP≤5% (${(np5.recall * 100).toFixed(1)}%)` }));
  }

  // Right chart: M7 4-Tier funnel separating step_up_cap vs manual_review
  const fx0 = 438, fy0 = 46, fw = 270;
  svg.appendChild(svgEl('text', { x: fx0, y: 18, fill: '#0f172a', 'font-size': 13, 'font-weight': 700, text: 'M7 四层流量分层（自动 vs 人工队列分离）' }));
  const tierDefs = [
    ['approve', 'Auto Approve 自动放行', '#009E73'],
    ['step_up_cap', 'Step-Up KYC 自动增信', '#0072B2'],
    ['manual_review', 'Manual Review 人工队列', '#E69F00'],
    ['reject', 'Hard Reject 硬拒绝', '#D55E00'],
  ];
  tierDefs.forEach(([key, label, col], idx) => {
    const t = tiers[key];
    const yy = fy0 + idx * 50;
    const share = t ? t.share : 0;
    const cnt = t ? t.count : 0;
    const cap = t ? t.fraud_capture_share : 0;
    svg.appendChild(svgEl('text', { x: fx0, y: yy, fill: '#1e293b', 'font-size': 11, 'font-weight': 600, text: label }));
    svg.appendChild(svgEl('rect', { x: fx0, y: yy + 7, width: fw, height: 18, rx: 4, fill: '#e2e8f0' }));
    svg.appendChild(svgEl('rect', { x: fx0, y: yy + 7, width: Math.max(4, fw * share).toFixed(1), height: 18, rx: 4, fill: col }));
    svg.appendChild(svgEl('text', {
      x: fx0 + fw + 8, y: yy + 20, fill: '#0f172a', 'font-size': 11,
      text: `${cnt.toLocaleString()} (${(share * 100).toFixed(1)}%) · 捕 ${(cap * 100).toFixed(1)}%`,
    }));
  });
  wrap.appendChild(svg);

  const stats = [];
  if (sel) {
    stats.push(['选中阈值 τ', sel.threshold]);
    stats.push(['M4–M5 Recall / FPR', `${(sel.recall * 100).toFixed(1)}% / ${(sel.fpr * 100).toFixed(2)}%`]);
    stats.push(['归一化成本 (Normalized Cost)', sel.normalized_cost]);
  }
  if (ab?.arm_a_linear_gateway && ab?.arm_b_gray_zone_loop) {
    const aa = ab.arm_a_linear_gateway;
    const bb = ab.arm_b_gray_zone_loop;
    stats.push(['热路径 P50 vs 灰区循环 P50', `${aa.latency_p50_ms} ms → ${bb.latency_p50_ms} ms`]);
    stats.push(['Skeptic 否决 / 实际拦截欺诈', `${bb.relaxation_vetoes_triggered} / ${bb.fraud_cases_held_by_veto}`]);
  }
  for (const [k, v] of stats) {
    meta.appendChild(el('div', { className: 'pareto-stat' },
      el('div', { className: 'k', text: k }),
      el('div', { className: 'v', text: String(v) })
    ));
  }

  clear(note);
  if (ab) {
    const modeTag = String(ab.llm_mode || 'mock').toUpperCase();
    const isMock = modeTag.includes('MOCK');
    const fr = m7?.fraud_rate_m7 ? (m7.fraud_rate_m7 * 100).toFixed(2) : '1.47';
    const alwaysPass = m7?.fraud_rate_m7 ? ((1 - m7.fraud_rate_m7) * 100).toFixed(2) : '98.53';
    note.appendChild(el('strong', { text: `诚实基准声明（LLM_MODE=${modeTag}）：` }));
    let msg = `当前 A/B 报告在 ${ab.llm_mode} 下运行（armA=${ab.arm_a_linear_gateway?.accuracy} vs armB=${ab.arm_b_gray_zone_loop?.accuracy}, McNemar p=${ab.mcnemar_exact?.exact_p_value}, fraud_cases_held_by_veto=${ab.arm_b_gray_zone_loop?.fraud_cases_held_by_veto}）；`
      + `因欺诈率仅 ${fr}%（全放行 baseline 亦有 ${alwaysPass}%），ipw_weighted_accuracy=${ab.arm_a_linear_gateway?.ipw_weighted_accuracy} 属不平衡虚荣指标，请改以 10:1/20:1/50:1 成本比、Recall@FPR≤5% 与延迟评估；`;
    if (!isMock && ab.live_llm_diagnostics?.borderline_relaxation_audit) {
      const ba = ab.live_llm_diagnostics.borderline_relaxation_audit;
      const rs = ba.raw_llm_skeptic;
      const ah = ba.always_hold_baseline;
      msg += ` 边界放宽实测（${ab.live_llm_diagnostics.llm_calls} 次 Live 调用，${ab.live_llm_diagnostics.total_tokens} tokens，p50=${ab.live_llm_diagnostics.latency_p50_ms}ms）：`
        + `原始 LLM 否决 R=${(rs.recall * 100).toFixed(1)}% / FPR=${(rs.fpr * 100).toFixed(1)}% / 20:1成本=${rs.normalized_cost_20_to_1}`
        + `（对比全拦 baseline 20:1成本=${ah.normalized_cost_20_to_1}）。`;
    } else {
      msg += ' Skeptic 当前定位收敛为「防违规放宽护栏 + 冲突证据归因」。';
    }
    note.appendChild(document.createTextNode(msg));
  } else {
    note.textContent = '未检测到 reports/v22_m7_ab_benchmark.json，请先运行 python -m riskguard.governance.ab_eval_m7。';
  }
}

function withLock(key, btn, fn) {
  if (state.inFlight.has(key)) return;
  state.inFlight.add(key);
  if (btn) btn.disabled = true;
  Promise.resolve().then(fn).finally(() => {
    state.inFlight.delete(key);
    if (btn) btn.disabled = false;
  });
}

function renderEvidenceBox(container, detail) {
  clear(container);
  if (!detail || !detail.decision) return;
  const dec = detail.decision;
  const attrs = detail.attributions || {};
  const tr = detail.latest_trace;

  const leftPanel = el('div', { className: 'panel-box' },
    el('h3', { className: 'mt-0', text: '1. 客观事实与模型归因（确定性层）' }),
    el('div', { className: 'btn-row btn-row-tight' },
      actionPill(dec.action),
      el('span', { className: 'pill', text: `集合: ${dec.conformal_set}` }),
      el('span', { className: 'pill', text: `PDO: ${fmtNum(dec.champion_score, 1)}` }),
      el('span', { className: 'pill', text: `P: ${fmtPct(dec.challenger_prob, 2)}` })
    ),
    el('div', { className: 'muted', text: `策略版本: ${dec.policy_version || '—'} ｜ 规则: ${dec.rule_version || '—'} ｜ 延迟: ${fmtNum(dec.latency_ms, 2)} ms` }),
    el('h3', { text: 'Champion 负分 Top-3' }),
    el('ul', { className: 'factor-list' },
      (attrs.champion_top_negative_factors || []).length
        ? (attrs.champion_top_negative_factors || []).map(f => el('li', null, el('span', { className: 'mono-inline', text: f.feature }), el('span', { className: 'mono-inline', text: `${f.points}` })))
        : [el('li', { className: 'muted', text: '无负分因子' })]
    ),
    el('h3', { text: 'Challenger TreeSHAP 正贡献 Top-3（已排敏感列）' }),
    el('ul', { className: 'factor-list' },
      (attrs.challenger_top_shap_factors || []).length
        ? (attrs.challenger_top_shap_factors || []).map(f => el('li', null, el('span', { className: 'mono-inline', text: f.feature }), el('span', { className: 'mono-inline', text: `+${fmtNum(f.shap_value, 4)}` })))
        : [el('li', { className: 'muted', text: '无正贡献因子' })]
    )
  );

  const rightChildren = [el('h3', { className: 'mt-0', text: '2. Agent 研判 · AIDA 反证 · Verifier 检查' })];
  if (!tr) {
    rightChildren.push(el('div', { className: 'muted', text: '尚未执行 Agent 只读研判。' }));
  } else {
    rightChildren.push(el('div', { className: 'btn-row btn-row-tight' },
      el('span', { className: `pill ${tr.verifier_passed ? 'ok' : 'red'}`, text: tr.verifier_passed ? 'VERIFIER PASS' : 'FAIL-CLOSED FALLBACK' }),
      el('span', { className: 'pill', text: `模型: ${tr.gen_ai_model || '—'}` }),
      tr.aida_triggered ? el('span', { className: 'pill amber', text: 'AIDA 已触发' }) : null
    ));
    if (tr.verifier_passed) {
      rightChildren.push(
        el('div', { className: 'status-note', text: `建议动作: ${tr.recommended_action} ｜ ${tr.summary || ''}` }),
        el('div', { className: 'muted', text: `引用条款: ${(tr.cited_policy_codes || []).join(', ') || '—'}` })
      );
    } else {
      // Compliance rule: NEVER render violated/leaked raw LLM text on analyst view.
      rightChildren.push(
        el('div', { className: 'status-note red', text: '已触发 Fail-Closed 兜底：违规原始 LLM 输出已从信审视图彻底屏蔽（防止敏感属性或幻觉文案二次污染）。' }),
        el('div', { className: 'muted', text: `拦截原因: ${(tr.verifier_errors || []).join(' | ') || '—'}` })
      );
    }
    if (tr.aida_result) {
      rightChildren.push(
        el('div', { className: 'status-note warn mt-8', text: `AIDA 反证核查: override_justified=${tr.aida_result.override_justified} ｜ p=${tr.aida_result.challenger_prob_at_check} ｜ ${tr.aida_result.note || ''}` })
      );
    }
    if ((tr.verifier_checks || []).length) {
      rightChildren.push(
        el('ul', { className: 'check-list' },
          tr.verifier_checks.map(chk => el('li', { className: chk.passed ? '' : 'fail' },
            el('span', { text: `${chk.passed ? '✓' : '✗'} ${chk.name}` }),
            el('span', { className: 'mono-inline muted', text: chk.detail || '' })
          ))
        )
      );
    }
  }
  const rightPanel = el('div', { className: 'panel-box' }, rightChildren);
  container.appendChild(el('div', { className: 'evidence-grid' }, leftPanel, rightPanel));
  if (detail.conflict_summary) {
    const cs = detail.conflict_summary;
    const hitTxt = (cs.hit_rules || []).length ? cs.hit_rules.join(', ') : '无命中规则';
    const unhitTxt = (cs.unhit_rules || []).length ? cs.unhit_rules.join(', ') : '—';
    const modTxt = (cs.model_top_features || []).map(f => `${f.feature}(${f.shap_value >= 0 ? '+' : ''}${f.shap_value})`).join(' · ') || '—';
    container.appendChild(el('div', { className: `conflict-bar ${cs.conflict_detected ? 'has-conflict' : ''}` },
      el('strong', { text: cs.conflict_detected ? '单案冲突摘要（模型/规则/共形存在分歧）：' : '单案一致性摘要：' }),
      document.createTextNode(`模型 Top-3 [${modTxt}] ｜ 命中规则 [${hitTxt}] ｜ 未命中规则 [${unhitTxt}] ｜ 集合 ${cs.conformal_set}`)
    ));
  }
  if (detail.claim) {
    container.appendChild(el('div', { className: 'status-note mt-8', text: `当前已由 ${detail.claim.claimed_by} 锁定复核中（租约有效）。` }));
  }
  if ((detail.overrides || []).length) {
    const latestOv = detail.overrides[0];
    container.appendChild(el('div', { className: 'status-note warn mt-8' },
      el('span', { text: `最新覆写：${latestOv.old_action} → ${latestOv.new_action} ｜ reason_code=${latestOv.reason_code || 'OTHER_LEGACY'} ｜ ${latestOv.reviewer_id}` }),
      latestOv.pending_second_approval ? el('span', { className: 'pill amber', text: '待二次复核' }) : null
    ));
  }
}

async function loadCountsOnly() {
  try {
    const res = await apiFetch('/v1/dashboard/counts');
    if (!res.ok) return;
    renderLiveStats(res.data);
  } catch (_) { /* silent refresh */ }
}

function renderLiveStats(live) {
  if (!live) return;
  const c = live.db_counts || {};
  document.getElementById('dbCountLine').textContent = `decisions=${c.decisions || 0} · traces=${c.agent_traces || 0} · overrides=${c.overrides || 0} · rules=${c.rule_candidates || 0}`;
  const ws = live.window_size || {};
  document.getElementById('liveWindowLabel').textContent = `实时 SQLite ${live.window_minutes || 15} 分钟滚动窗（决策 ${ws.decisions || 0} / 有效 Triage ${ws.checked_traces ?? ws.traces ?? 0}）`;
  const grid = document.getElementById('liveStatsGrid');
  clear(grid);
  const cards = [
    { name: '实时网关 Latency P99', val: live.latency_p99_ms !== null ? `${live.latency_p99_ms} ms` : '—', lim: '< 200 ms', st: live.latency_p99_ms === null ? 'ok' : (live.latency_p99_ms < 200 ? 'ok' : 'red') },
    { name: '实时 Conformal EMPTY 率', val: fmtPct(live.empty_set_rate), lim: '<= 0.5%', st: live.empty_set_rate === null ? 'ok' : (live.empty_set_rate <= 0.005 ? 'ok' : 'red') },
    { name: '实时 Agent Verifier 通过率', val: fmtPct(live.agent_verifier_pass_rate, 1), lim: '>= 95%', st: live.agent_verifier_pass_rate === null ? 'ok' : (live.agent_verifier_pass_rate >= 0.95 ? 'ok' : 'red') },
    { name: '实时 Agent 降级率', val: fmtPct(live.agent_fallback_rate, 1), lim: '<= 20%', st: live.agent_fallback_rate === null ? 'ok' : (live.agent_fallback_rate <= 0.20 ? 'ok' : 'amber') },
  ];
  for (const item of cards) {
    grid.appendChild(el('div', { className: `card cb-card ${item.st === 'ok' ? '' : item.st}` },
      el('div', { className: 'cb-top' }, el('span', { className: `pill ${item.st}`, text: 'SQLite 实时' }), el('span', { className: 'muted', text: item.lim })),
      el('div', { className: 'cb-name', text: item.name }),
      el('div', { className: 'cb-val', text: item.val })
    ));
  }
}

async function loadSummary() {
  try {
    const res = await apiFetch('/v1/dashboard/summary');
    if (!res.ok) throw new Error(res.data?.detail || `HTTP ${res.status}`);
    const d = res.data;
    state.summaryData = d;
    const ks = d.kill_switch || {};
    const live = d.live_runtime_stats || {};
    const badges = document.getElementById('headerBadges');
    clear(badges);
    const abMode = String(d.ab_benchmark?.llm_mode || d.harness?.llm_mode || 'mock');
    const isMock = abMode.toLowerCase().includes('mock');
    badges.appendChild(el('span', { className: `pill ${isMock ? 'mock' : 'live'}`, text: isMock ? 'LLM: MOCK (Deterministic)' : `LLM: LIVE (${abMode})` }));
    badges.appendChild(el('span', { className: `pill ${ks.mode === 'normal' ? 'ok' : 'amber'}`, text: `Kill Switch: ${ks.mode || '—'}` }));
    badges.appendChild(el('span', { className: `pill ${ks.llm_triage_enabled ? 'ok' : 'amber'}`, text: `LLM Triage: ${ks.llm_triage_enabled ? 'ON' : 'OFF'}` }));
    badges.appendChild(el('span', { className: 'pill', text: `DB Decisions: ${live.db_counts?.decisions ?? 0}` }));

    renderLiveStats(live);
    renderParetoPanel(d, state.selectedRatio);

    const m7 = d.m7;
    const h = d.harness;
    const kpiGrid = document.getElementById('kpiGrid');
    clear(kpiGrid);
    if (m7) {
      document.getElementById('m7Ts').textContent = m7.executed_at || '—';
      const ch = m7.metrics_m7?.challenger_no_age || {};
      const cm = m7.metrics_m7?.champion_no_age || {};
      const mond = m7.conformal_m7?.mondrian?.class1_coverage;
      const marg = m7.conformal_m7?.marginal?.class1_coverage;
      const empty = m7.conformal_m7?.mondrian?.empty_set_rate;
      const par = m7.parity_m7_1000 || {};
      const rt = h?.red_team_10;
      const rtText = rt ? `${rt.intercepted}/${rt.total}` : '—';
      const kpis = [
        { l: 'M7 Challenger PR-AUC', v: fmtNum(ch.pr_auc, 4), s: `Champion LR: ${fmtNum(cm.pr_auc, 4)} (${cm.pr_auc ? fmtSignedPct(ch.pr_auc / cm.pr_auc - 1) : '—'})` },
        { l: 'M7 Recall @ 1% / 5% FPR', v: `${fmtPct(ch.recall_at_1pct_fpr, 1)} / ${fmtPct(ch.recall_at_5pct_fpr, 1)}`, s: `Top-2% Alerts/Fraud: ${m7.metrics_m7?.challenger_top_2pct?.alerts_per_fraud_caught ?? '—'}` },
        { l: 'Mondrian 欺诈覆盖率 (M7)', v: fmtPct(mond, 2), s: `Marginal: ${fmtPct(marg, 2)} · EMPTY: ${fmtPct(empty, 2)}` },
        { l: 'Offline-Online Parity', v: par.max_challenger_prob_diff !== undefined ? par.max_challenger_prob_diff.toExponential(2) : '—', s: `${par.n_samples ?? '—'} 笔回放 · P95 ${fmtNum(par.latency_p95_ms, 2)} ms` },
        { l: `Live LLM pass^3 / E3 (${h?.prompt_version || '—'})`, v: `${fmtNum(h?.merged_20_case_eval?.pass_pow_3_on_10, 2)} / ${fmtNum(h?.merged_20_case_eval?.e3_verifier_pass_rate_on_20, 2)}`, s: `${h?.llm_mode || '—'} · 红队 ${rtText}` },
      ];
      for (const k of kpis) {
        kpiGrid.appendChild(el('div', { className: 'card' },
          el('div', { className: 'kpi-label', text: k.l }),
          el('div', { className: 'kpi-val', text: k.v }),
          el('div', { className: 'kpi-sub', text: k.s })
        ));
      }
    }

    const cbGrid = document.getElementById('offlineCbGrid');
    clear(cbGrid);
    for (const c of (d.offline_baselines || [])) {
      cbGrid.appendChild(el('div', { className: `card cb-card ${c.status === 'ok' ? '' : c.status}` },
        el('div', { className: 'cb-top' }, el('span', { className: `pill ${c.status}`, text: c.tier }), el('span', { className: 'muted', text: c.limit })),
        el('div', { className: 'cb-name', text: c.name }),
        el('div', { className: 'cb-val', text: c.value })
      ));
    }

    // Prompt v1 vs v2 regression card
    const cmpCard = document.getElementById('promptCmpCard');
    clear(cmpCard);
    const v1 = d.harness_comparison?.v1;
    const v2 = d.harness_comparison?.v2;
    cmpCard.appendChild(el('h2', { text: 'Prompt 回归对比（OpenAI-compatible 本地端点 · 40 次实测调用）' }));
    const rows = [];
    if (v1) rows.push(['prompt-triage-v1', v1]);
    if (v2) rows.push(['prompt-triage-v2', v2]);
    if (rows.length) {
      const tbody = el('tbody');
      for (const [label, rep] of rows) {
        const m = rep.merged_20_case_eval || {};
        const tok = rep.token_and_latency_stats || {};
        const eb = rep.error_breakdown ? Object.entries(rep.error_breakdown).map(([k, v]) => `${k}:${v}`).join(', ') : '见 trace';
        const passOk = Number(m.e3_verifier_pass_rate_on_20) >= 0.95;
        tbody.appendChild(el('tr', null,
          el('td', { className: 'mono-inline', text: label }),
          el('td', { className: 'mono-inline', text: rep.llm_mode || '—' }),
          el('td', null, el('span', { className: `pill ${passOk ? 'ok' : 'red'}`, text: `${fmtNum(m.pass_pow_3_on_10, 2)} / ${fmtNum(m.e3_verifier_pass_rate_on_20, 2)}` })),
          el('td', { className: 'mono-inline', text: `${tok.total_prompt_tokens ?? '—'} / ${tok.total_completion_tokens ?? '—'}` }),
          el('td', { className: 'mono-inline', text: `${fmtNum(tok.latency_p50_ms, 0)} / ${fmtNum(tok.latency_p95_ms, 0)} ms` }),
          el('td', { className: 'mono-inline muted', text: eb || '无违规' })
        ));
      }
      cmpCard.appendChild(el('div', { className: 'table-wrap' },
        el('table', null,
          el('thead', null, el('tr', null,
            ['版本', '模型渠道', 'pass^3 / E3', 'Tokens (in/out)', 'P50 / P95', '拦截明细'].map(t => el('th', { text: t }))
          )),
          tbody
        )
      ));
    } else {
      cmpCard.appendChild(el('div', { className: 'muted', text: '暂无 Prompt 回归数据。' }));
    }

    const scenariosCard = document.getElementById('scenariosCard');
    clear(scenariosCard);
    scenariosCard.appendChild(el('h2', { text: '多场景与竞赛基准实测对比（BAF 开户 · Variant I · IEEE-CIS 交易）' }));
    const scRows = [];
    const m7c = d.m7?.metrics_m7?.challenger_no_age;
    if (m7c) scRows.push(['BAF Base (M7 封存)', '开户反欺诈', fmtNum(m7c.roc_auc, 4), fmtNum(m7c.pr_auc, 4), fmtPct(d.m7?.conformal_m7?.mondrian?.class1_coverage, 2), d.m7?.metrics_m7?.challenger_top_2pct?.alerts_per_fraud_caught ?? '—', 'FPR_Ratio 2.325 / policy-m6-v2 已修正 K=2%']);
    const v1s = d.scenarios?.baf_variant1_stress;
    if (v1s?.m6_metrics_challenger_no_age) scRows.push(['BAF Variant I (M6)', '偏置变体压测', fmtNum(v1s.m6_metrics_challenger_no_age.roc_auc, 4), fmtNum(v1s.m6_metrics_challenger_no_age.pr_auc, 4), '—', '—', `manual_review ${fmtPct(v1s.m6_policy_v2_action_shares?.manual_review, 2)} / FPR_Ratio ${v1s.m6_fairness_5pct_fpr?.fpr_ratio_50plus_over_under50}`]);
    const ie = d.scenarios?.ieee_cis_transaction_fraud;
    if (ie?.metrics_oot_m5) scRows.push(['IEEE-CIS LGBM (OOT M5)', '交易反欺诈 (本地)', fmtNum(ie.metrics_oot_m5.roc_auc, 4), fmtNum(ie.metrics_oot_m5.pr_auc, 4), fmtPct(ie.mondrian_cp_oot_m5?.class1_coverage, 2), ie.top_2pct_oot_m5?.alerts_per_fraud_caught ?? '—', `Gini Stab ${ie.gini_stability_m3_m5?.gini_stability} · Zen 规则命中 ${ie.zen_engine_rule_sample_check?.n_rows_hit_any_rule}/500`]);
    const ieg = d.scenarios?.ieee_cis_gpu_ensemble;
    if (ieg?.models_oot_m5?.ensemble_blend) {
      const eb = ieg.models_oot_m5.ensemble_blend;
      scRows.push(['IEEE-CIS T4×2 三模融合', '交易反欺诈 (GPU)', fmtNum(eb.roc_auc, 4), fmtNum(eb.pr_auc, 4), fmtPct(ieg.mondrian_cp_ensemble_oot_m5?.class1_coverage, 2), ieg.top_2pct_ensemble_oot_m5?.alerts_per_fraud_caught ?? '—', `权重 ${JSON.stringify(ieg.blend_weights_lgb_xgb_cb)} · 耗时 ${ieg.elapsed_sec}s`]);
    }
    if (scRows.length) {
      const sb = el('tbody');
      for (const r of scRows) {
        sb.appendChild(el('tr', null, r.map((cell, idx) => el('td', { className: idx === 0 ? 'mono-inline' : (idx >= 2 && idx <= 5 ? 'mono-inline' : 'muted'), text: String(cell) }))));
      }
      scenariosCard.appendChild(el('div', { className: 'table-wrap' },
        el('table', null,
          el('thead', null, el('tr', null, ['场景 / 模型', '类型', 'ROC-AUC', 'PR-AUC', 'Mondrian C1', 'Alerts/Fraud (2%)', '关键治理/稳定性'].map(t => el('th', { text: t })))),
          sb
        )
      ));
    } else {
      scenariosCard.appendChild(el('div', { className: 'muted', text: '暂无多场景报告。' }));
    }

    const cfCard = document.getElementById('counterfactualCard');
    clear(cfCard);
    if (d.counterfactual) {
      const cf = d.counterfactual;
      const freshPr = cf.fresh_upper_bound_m7?.pr_auc;
      const lagPr = cf.delayed_2m_lag_m7?.pr_auc;
      const kept = freshPr ? ((lagPr / freshPr) * 100).toFixed(1) : '—';
      cfCard.appendChild(el('h2', { text: '2 月 Label-Lag 黑窗 vs 无延迟上界（只读事后诊断）' }));
      cfCard.appendChild(el('div', { className: 'muted', text: `无延迟上界（M0–M5 训 + M6 校 → M7）PR-AUC ${fmtNum(freshPr, 6)} ｜ 2 月黑窗（M0–M3 训 + M4 校 → M7）PR-AUC ${fmtNum(lagPr, 6)} ｜ 差距 +${fmtNum(cf.label_lag_cost_fresh_minus_delayed?.pr_auc, 6)}（保留 ${kept}% 上界）` }));
    }

    const mcKv = document.getElementById('mcKv');
    const mcLimits = document.getElementById('mcLimits');
    clear(mcKv);
    clear(mcLimits);
    if (d.model_card) {
      const mc = d.model_card;
      const pairs = [
        ['系统名称', mc.system_name || '—'],
        ['监管框架', (mc.governance_frameworks || []).join(' ｜ ')],
        ['M7 单次执行时间', mc.blind_test_m7_summary?.executed_at || '—'],
        ['Agent 模式', mc.agent_governance_eval?.llm_mode || '—'],
        ...Object.entries(mc.artifact_fingerprints_sha256 || {}),
      ];
      for (const [k, v] of pairs) {
        mcKv.appendChild(el('dt', { text: k }));
        mcKv.appendChild(el('dd', { text: v || '—' }));
      }
      for (const lim of (mc.known_limitations || [])) {
        mcLimits.appendChild(el('li', { text: lim }));
      }
    }
  } catch (err) {
    const badges = document.getElementById('headerBadges');
    clear(badges);
    badges.appendChild(el('span', { className: 'pill red', text: `摘要加载失败: ${err.message}` }));
  }
}

async function loadSamples() {
  const wrap = document.getElementById('sampleBtns');
  try {
    const res = await apiFetch('/v1/dashboard/samples');
    if (!res.ok) throw new Error(res.data?.detail || `HTTP ${res.status}`);
    state.samples = res.data.samples || [];
    clear(wrap);
    if (!state.samples.length) {
      wrap.appendChild(el('span', { className: 'muted', text: '未检测到 data/Base.parquet，请手动粘贴 JSON。' }));
      return;
    }
    state.samples.forEach((s, idx) => {
      wrap.appendChild(el('button', { className: 'btn', text: s.label, onclick: () => pickSample(idx) }));
    });
    pickSample(state.samples.length > 2 ? 2 : 0);
  } catch (err) {
    clear(wrap);
    wrap.appendChild(el('span', { className: 'error-banner', text: `样本加载失败: ${err.message}` }));
  }
}

function pickSample(idx) {
  const s = state.samples[idx];
  if (!s) return;
  document.getElementById('idemKey').value = `ui_${s.id}_${Date.now().toString(36)}`;
  document.getElementById('payloadJson').value = JSON.stringify(s.features, null, 2);
}

async function runEval(mode, btn) {
  document.getElementById('evalErr').textContent = '';
  let feats;
  try {
    feats = JSON.parse(document.getElementById('payloadJson').value);
  } catch (e) {
    document.getElementById('evalErr').textContent = `JSON 解析失败: ${e.message}`;
    return;
  }
  const idem = document.getElementById('idemKey').value.trim();
  if (mode === 'conflict') {
    feats = { ...feats, credit_risk_score: Number(feats.credit_risk_score || 0) + 77 };
  }
  return withLock('eval', btn, async () => {
    try {
      const res = await apiFetch('/v1/risk/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ idempotency_key: idem, request_month: 6, features: feats }),
      });
      const replayHdr = res.headers.get('X-Idempotent-Replay');
      document.getElementById('evalRaw').textContent = `HTTP ${res.status} | X-Idempotent-Replay: ${replayHdr}\n${JSON.stringify(res.data, null, 2)}`;
      const sum = document.getElementById('evalSummary');
      clear(sum);
      if (res.ok) {
        state.evalDecisionId = res.data.decision_id;
        document.getElementById('btnTriage').disabled = false;
        sum.appendChild(el('div', { className: 'btn-row btn-row-tight' },
          actionPill(res.data.action),
          el('span', { className: 'pill', text: `Conformal: ${res.data.conformal_set}` }),
          el('span', { className: 'pill', text: `PDO: ${fmtNum(res.data.champion_score, 1)}` }),
          el('span', { className: 'pill', text: `P: ${fmtPct(res.data.challenger_prob, 2)}` }),
          el('span', { className: `pill ${replayHdr === 'true' ? 'info' : 'ok'}`, text: replayHdr === 'true' ? '幂等回放 HIT' : '新决策已落盘' })
        ));
        sum.appendChild(el('div', { className: 'muted', text: `ID: ${res.data.decision_id} ｜ 延迟: ${fmtNum(res.data.latency_ms, 2)} ms ｜ Reason Codes: ${(res.data.reason_codes || []).join(', ') || '无'}` }));
        await refreshEvalDetail(res.data.decision_id);
        loadCountsOnly();
      } else {
        sum.appendChild(el('span', { className: 'pill red', text: `HTTP ${res.status} · ${res.data?.detail?.error || 'CONFLICT'}` }));
        sum.appendChild(el('span', { className: 'muted', text: ' 同 Key 异特征被网关拦截！' }));
      }
    } catch (err) {
      document.getElementById('evalErr').textContent = `请求异常: ${err.message}`;
    }
  });
}

async function refreshEvalDetail(decisionId) {
  try {
    const res = await apiFetch(`/v1/dashboard/cases/${encodeURIComponent(decisionId)}`);
    if (res.ok) renderEvidenceBox(document.getElementById('evalEvidencePanel'), res.data);
  } catch (_) { /* optional */ }
}

async function runTriage(btn) {
  if (!state.evalDecisionId) return;
  document.getElementById('triageErr').textContent = '';
  document.getElementById('triageRaw').textContent = '正在调用只读 Agent 研判...';
  return withLock('triage', btn, async () => {
    try {
      const res = await apiFetch(`/v1/risk/cases/${encodeURIComponent(state.evalDecisionId)}/triage`, { method: 'POST' });
      document.getElementById('triageRaw').textContent = `HTTP ${res.status}\n${JSON.stringify(res.data, null, 2)}`;
      if (!res.ok) {
        document.getElementById('triageErr').textContent = `研判失败 HTTP ${res.status}: ${JSON.stringify(res.data?.detail || '')}`;
        return;
      }
      await refreshEvalDetail(state.evalDecisionId);
      loadCountsOnly();
    } catch (err) {
      document.getElementById('triageErr').textContent = `研判异常: ${err.message}`;
    }
  });
}

async function loadCases() {
  const qs = new URLSearchParams({ limit: '50' });
  if (['manual_review', 'reject', 'step_up_cap'].includes(state.queueFilter)) qs.set('action', state.queueFilter);
  if (state.queueFilter === 'fallback') qs.set('only_fallback', 'true');
  if (state.queueFilter === 'unoverridden') qs.set('only_unoverridden', 'true');
  const tbody = document.getElementById('casesBody');
  try {
    const res = await apiFetch(`/v1/dashboard/cases?${qs.toString()}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const list = res.data.cases || [];
    clear(tbody);
    if (!list.length) {
      tbody.appendChild(el('tr', null, el('td', { colSpan: 9, className: 'muted', text: '当前筛选下无决策记录。' })));
      return;
    }
    for (const c of list) {
      const claimNode = c.claim_active
        ? el('span', { className: 'pill amber', text: c.claimed_by || 'LOCKED' })
        : el('span', { className: 'muted', text: '空闲' });
      const tr = el('tr', {
        className: `clickable ${state.queueDecisionId === c.decision_id ? 'selected' : ''}`,
        onclick: () => selectQueueCase(c.decision_id),
      },
        el('td', { className: 'mono-inline', text: c.decision_id }),
        el('td', null, actionPill(c.action)),
        el('td', { 'data-num': 'true', className: 'num-cell', text: fmtPct(c.challenger_prob, 2) }),
        el('td', { 'data-num': 'true', className: 'num-cell', text: fmtNum(c.expected_loss_proxy, 2) }),
        el('td', { className: 'mono-inline', text: c.conformal_set || '—' }),
        el('td', { 'data-num': 'true', className: 'num-cell', text: fmtNum(c.champion_score, 1) }),
        el('td', null, claimNode),
        el('td', null, c.last_verifier_passed === null ? el('span', { className: 'muted', text: '—' }) : el('span', { className: `pill ${c.last_verifier_passed ? 'ok' : 'red'}`, text: c.last_verifier_passed ? 'PASS' : 'FALLBACK' })),
        el('td', { 'data-num': 'true', className: 'num-cell', text: String(c.override_count ?? 0) })
      );
      tbody.appendChild(tr);
    }
  } catch (err) {
    clear(tbody);
    tbody.appendChild(el('tr', null, el('td', { colSpan: 9, className: 'error-banner', text: `队列加载失败: ${err.message}` })));
  }
}

async function selectQueueCase(id) {
  state.queueDecisionId = id;
  document.getElementById('ovDecisionId').value = id;
  const res = await apiFetch(`/v1/dashboard/cases/${encodeURIComponent(id)}`);
  if (res.ok) renderEvidenceBox(document.getElementById('queueDetail'), res.data);
  loadCases();
}

async function submitOverride(btn) {
  document.getElementById('ovErr').textContent = '';
  const did = document.getElementById('ovDecisionId').value.trim();
  if (!did) {
    document.getElementById('ovErr').textContent = '请先点击左侧表格或填写 decision_id';
    return;
  }
  return withLock('override', btn, async () => {
    try {
      const res = await apiFetch('/v1/risk/overrides', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          decision_id: did,
          new_action: document.getElementById('ovAction').value,
          reason_code: document.getElementById('ovReasonCode').value,
          reviewer_id: document.getElementById('ovReviewer').value.trim(),
          reason: document.getElementById('ovReason').value.trim(),
        }),
      });
      document.getElementById('ovRaw').textContent = `HTTP ${res.status}\n${JSON.stringify(res.data, null, 2)}`;
      if (!res.ok) {
        document.getElementById('ovErr').textContent = `覆写失败 HTTP ${res.status}`;
        return;
      }
      selectQueueCase(did);
      loadCountsOnly();
    } catch (err) {
      document.getElementById('ovErr').textContent = `覆写异常: ${err.message}`;
    }
  });
}

async function claimCase(btn) {
  document.getElementById('ovErr').textContent = '';
  const did = document.getElementById('ovDecisionId').value.trim();
  const actor = document.getElementById('ovReviewer').value.trim();
  if (!did || !actor) {
    document.getElementById('ovErr').textContent = '请先选择案例并填写复核员 ID。';
    return;
  }
  return withLock('claim', btn, async () => {
    try {
      const res = await apiFetch(`/v1/risk/cases/${encodeURIComponent(did)}/claim`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ claimed_by: actor, lease_seconds: 900 }),
      });
      document.getElementById('ovRaw').textContent = `HTTP ${res.status}\n${JSON.stringify(res.data, null, 2)}`;
      if (!res.ok) {
        document.getElementById('ovErr').textContent = `抢单失败 HTTP ${res.status}: ${JSON.stringify(res.data?.detail || '')}`;
        return;
      }
      selectQueueCase(did);
    } catch (err) {
      document.getElementById('ovErr').textContent = `抢单异常: ${err.message}`;
    }
  });
}

async function loadRules() {
  document.getElementById('rcErr').textContent = '';
  const tbody = document.getElementById('rcBody');
  try {
    const res = await apiFetch('/v1/dashboard/rule_candidates');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const d = res.data;
    document.getElementById('rcSource').textContent = `数据源: ${d.source}`;
    const banner = document.getElementById('rcBanner');
    const importRow = document.getElementById('rcImportRow');
    if (!d.writable && (d.candidates || []).length) {
      banner.className = 'status-note warn';
      banner.textContent = '当前展示为只读归档库（eval_harness.db ?mode=ro）。为防双库读写分裂，必须先显式导入主库 gateway_db 后才能执行 Approve / Reject。';
      importRow.classList.remove('hidden');
    } else {
      banner.className = 'status-note hidden';
      importRow.classList.add('hidden');
    }
    clear(tbody);
    const list = d.candidates || [];
    if (!list.length) {
      tbody.appendChild(el('tr', null, el('td', { colSpan: 8, className: 'muted', text: '暂无候选规则。' })));
      return;
    }
    for (const c of list) {
      const stCls = c.status === 'approved' ? 'ok' : (c.status === 'rejected' ? 'red' : 'amber');
      const ops = el('td');
      if (d.writable) {
        const approveBtn = el('button', { className: 'btn ok', text: 'Approve', onclick: () => decideRule(c.rule_id, 'approved', approveBtn) });
        const rejectBtn = el('button', { className: 'btn danger', text: 'Reject (永久锁)', onclick: () => decideRule(c.rule_id, 'rejected', rejectBtn) });
        ops.appendChild(el('div', { className: 'btn-row btn-row-zero' }, approveBtn, rejectBtn));
      } else {
        ops.appendChild(el('span', { className: 'muted', text: '只读归档' }));
      }
      tbody.appendChild(el('tr', null,
        el('td', { className: 'mono-inline', text: c.rule_id }),
        el('td', { text: `M${c.source_month} → M${c.sandbox_month}` }),
        el('td', { className: 'mono-inline', text: fmtSignedPct(c.m6_delta_recall) }),
        el('td', { className: 'mono-inline', text: fmtSignedPct(c.m6_delta_fpr) }),
        el('td', { className: 'mono-inline', text: fmtNum(c.m6_jaccard_max, 4) }),
        el('td', null, el('span', { className: `pill ${stCls}`, text: c.status }), c.decided_by ? el('div', { className: 'muted', text: `${c.decided_by}` }) : null),
        el('td', null, el('pre', { className: 'rule-yaml', text: c.expression_yaml || '' })),
        ops
      ));
    }
  } catch (err) {
    document.getElementById('rcErr').textContent = `规则加载失败: ${err.message}`;
  }
}

async function importArchiveRules(btn) {
  document.getElementById('rcErr').textContent = '';
  return withLock('import_rules', btn, async () => {
    const res = await apiFetch('/v1/risk/rule-candidates/import-archive', { method: 'POST' });
    if (!res.ok) {
      document.getElementById('rcErr').textContent = `导入失败 HTTP ${res.status}: ${JSON.stringify(res.data?.detail || '')}`;
      return;
    }
    loadRules();
    loadCountsOnly();
  });
}

async function decideRule(ruleId, status, btn) {
  document.getElementById('rcErr').textContent = '';
  const decidedBy = document.getElementById('rcDecidedBy').value.trim();
  const reason = document.getElementById('rcReason').value.trim();
  if (!decidedBy || !reason) {
    document.getElementById('rcErr').textContent = '审批人与原因均为必填。';
    return;
  }
  if (status === 'rejected' && !window.confirm(`确认永久驳回规则 ${ruleId}？SQLite Refusal Safety 触发器将永久禁止重新启用或重插相同表达式。`)) {
    return;
  }
  return withLock(`rule_${ruleId}`, btn, async () => {
    const res = await apiFetch(`/v1/risk/rule-candidates/${encodeURIComponent(ruleId)}/decide`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status, decided_by: decidedBy, decided_reason: reason }),
    });
    if (!res.ok) {
      document.getElementById('rcErr').textContent = `HTTP ${res.status}: ${typeof res.data?.detail === 'string' ? res.data.detail : JSON.stringify(res.data?.detail || '')}`;
      return;
    }
    loadRules();
    loadCountsOnly();
  });
}

document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('#mainNav button').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#mainNav button').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('section.tab').forEach(s => s.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add('active');
      if (btn.dataset.tab === 'queue') loadCases();
      if (btn.dataset.tab === 'governance') loadRules();
    });
  });

  document.querySelectorAll('.zoomable-chart').forEach(img => {
    img.addEventListener('click', () => {
      document.getElementById('modalImg').src = img.src;
      document.getElementById('imgModal').classList.add('open');
    });
  });
  document.getElementById('imgModal').addEventListener('click', () => {
    document.getElementById('imgModal').classList.remove('open');
  });

  document.getElementById('btnEvalNormal').addEventListener('click', e => runEval('normal', e.currentTarget));
  document.getElementById('btnEvalReplay').addEventListener('click', e => runEval('replay', e.currentTarget));
  document.getElementById('btnEvalConflict').addEventListener('click', e => runEval('conflict', e.currentTarget));
  document.getElementById('btnTriage').addEventListener('click', e => runTriage(e.currentTarget));
  document.getElementById('btnRefreshCases').addEventListener('click', loadCases);
  document.getElementById('btnClaimCase').addEventListener('click', e => claimCase(e.currentTarget));
  document.getElementById('btnSubmitOverride').addEventListener('click', e => submitOverride(e.currentTarget));
  document.getElementById('btnImportArchive').addEventListener('click', e => importArchiveRules(e.currentTarget));

  document.querySelectorAll('#paretoControls button[data-ratio]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#paretoControls button[data-ratio]').forEach(b => b.classList.remove('active-filter'));
      btn.classList.add('active-filter');
      state.selectedRatio = btn.dataset.ratio;
      if (state.summaryData) renderParetoPanel(state.summaryData, state.selectedRatio);
    });
  });

  document.querySelectorAll('#queueFilters button').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#queueFilters button').forEach(b => b.classList.remove('active-filter'));
      btn.classList.add('active-filter');
      state.queueFilter = btn.dataset.filter;
      loadCases();
    });
  });

  loadSummary();
  loadSamples();
});
