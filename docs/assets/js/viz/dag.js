// Stack map: the dependency DAG, drawn straight from stack_manifest.json.
// Choosing a flagship highlights its exact topological closure and prints the same plan
// (and the same SHA-256) that `silistack plan --model <id>` prints on a terminal.

import { LAYER_COLORS, el } from '../lib/kit.js';
import { buildClonePlan, buildModelPlan, renderCloneScript, resolveModelClosure, topologicalSortRepos } from '../stack.js';

const SVG = 'http://www.w3.org/2000/svg';
const svg = (tag, attrs = {}, ...kids) => {
  const n = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined) n.setAttribute(k, String(v));
  for (const k of kids) n.append(k.nodeType ? k : document.createTextNode(String(k)));
  return n;
};

const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]);

// Arc diagram. Repositories are stacked in build order (tokens at the bottom, flagships on
// top) and every depends_on edge is an arc beside the column, so no edge ever crosses a box.
// Edges into the top layer bow to the right, all others to the left; arcs nest by span.
function layout(doc, narrow) {
  const W = narrow ? 384 : 760;
  const nodeW = narrow ? 124 : 176;
  const nodeH = 40;
  const pitch = 46;
  const layerGap = 10;
  const padTop = 16;
  const ordered = topologicalSortRepos(doc);
  const rowsTopDown = [...ordered].sort((a, b) => b.layer_index - a.layer_index || ordered.indexOf(b) - ordered.indexOf(a));
  const maxLayer = rowsTopDown[0].layer_index;
  const pos = new Map();
  const bands = [];
  let y = padTop;
  let prevLayer = null;
  rowsTopDown.forEach((r, i) => {
    if (prevLayer !== null && r.layer_index !== prevLayer) y += layerGap;
    if (r.layer_index !== prevLayer) bands.push({ layer: r.layer_index, y0: y, y1: y + nodeH });
    else bands[bands.length - 1].y1 = y + nodeH;
    pos.set(r.id, { x: W / 2, y: y + nodeH / 2, row: rowsTopDown.length - 1 - i });
    prevLayer = r.layer_index;
    y += pitch;
  });
  const H = y - (pitch - nodeH) + padTop;
  const maxBulge = (W - nodeW) / 2 - (narrow ? 8 : 18);

  // Edges with their side and span, then port offsets so arcs sharing a box fan out without crossing.
  const edges = [];
  for (const r of ordered) {
    for (const d of r.depends_on) {
      const a = pos.get(d);
      const b = pos.get(r.id);
      edges.push({ from: d, to: r.id, side: r.layer_index === maxLayer ? 1 : -1, span: Math.abs(a.y - b.y) });
    }
  }
  const maxSpan = Math.max(...edges.map((e) => e.span));
  const half = nodeH / 2 - 5;
  for (const side of [-1, 1]) {
    for (const r of ordered) {
      const out = edges.filter((e) => e.side === side && e.from === r.id).sort((p, q) => p.span - q.span);
      out.forEach((e, i) => {
        e.y1 = pos.get(r.id).y - half + (out.length > 1 ? (i * (half - 2)) / (out.length - 1) : (half - 2) / 2);
      });
      const inn = edges.filter((e) => e.side === side && e.to === r.id).sort((p, q) => q.span - p.span);
      inn.forEach((e, i) => {
        e.y2 = pos.get(r.id).y + 2 + (inn.length > 1 ? (i * (half - 2)) / (inn.length - 1) : (half - 2) / 2);
      });
    }
  }
  for (const e of edges) {
    const x = W / 2 + (e.side * nodeW) / 2;
    const bulge = e.side * (18 + (maxBulge - 18) * Math.sqrt(e.span / maxSpan)) * (4 / 3);
    e.d = `M${x},${e.y1.toFixed(1)} C${(x + bulge).toFixed(1)},${e.y1.toFixed(1)} ${(x + bulge).toFixed(1)},${e.y2.toFixed(1)} ${x},${e.y2.toFixed(1)}`;
  }
  return { W, H, nodeW, nodeH, pos, ordered, bands, edges };
}

function planText(plan) {
  const lines = [];
  const push = (html) => lines.push(html);
  push(`<span class="c-acc">SiliStack Model Plan:</span> <span class="c-cmd">${esc(plan.display_name)}</span> (${esc(plan.model)})`);
  push(`  <span class="c-dim">Upstream:  </span> ${esc(plan.upstream_base_model)}`);
  push(`  <span class="c-dim">Runtime:   </span> ${esc(plan.runtime_repo)}`);
  push(`  <span class="c-dim">HF Target: </span> ${esc(plan.huggingface_repo)}`);
  push(`  <span class="c-dim">Topological Repo Closure:</span>`);
  for (const st of plan.steps) {
    const deps = st.depends_on.length ? st.depends_on.join(', ') : 'root';
    const colour = LAYER_COLORS[st.layer_index] || '#fff';
    push(
      `    ${String(st.step).padStart(2, ' ')}. <span style="color:${colour}">[L${esc(st.layer)}] ${esc(st.repo_id)}</span> @ ${esc(st.pinned_commit_sha.slice(0, 12))} <span class="c-dim">(${esc(st.license)}, deps: ${esc(deps)})</span>`,
    );
  }
  push(`  <span class="c-dim">Pipeline Stages:</span>`);
  plan.layer_stages.forEach((stage, i) => {
    push(`    ${i + 1}. ${esc(stage.stage)} <span class="c-dim">(${esc(stage.repo)})</span>`);
    push(`       <span class="c-dim">$ ${esc(stage.command)}</span>`);
  });
  push(`  <span class="c-dim">Plan SHA-256:</span> <span class="c-hash">${esc(plan.plan_sha256)}</span>`);
  return lines.join('\n');
}

export default function mount(root, { doc, layerNames = {} }) {
  root.textContent = '';
  const models = Object.keys(doc.models);
  const byId = new Map(doc.repositories.map((r) => [r.id, r]));
  const dependents = new Map(doc.repositories.map((r) => [r.id, []]));
  for (const r of doc.repositories) for (const d of r.depends_on) dependents.get(d).push(r.id);

  const shell = el('div', { class: 'dag-shell' });
  const left = el('div', { class: 'instrument' });
  const right = el('div', { class: 'instrument dag-side' });
  shell.append(left, right);
  root.append(shell);

  // ── left: graph ──
  const bar = el(
    'div',
    { class: 'instrument-bar' },
    el('span', { class: 'lamp' }),
    el('span', { class: 'title' }, 'Stack map'),
    el('span', {}, 'stack_manifest.json'),
    el('span', { class: 'kind exact' }, 'live from manifest'),
  );
  const body = el('div', { class: 'viz' });
  const pick = el('div', { class: 'viz-controls top' });
  pick.append(el('span', { class: 'viz-label' }, 'Trace a flagship'));
  const seg = el('div', { class: 'seg', role: 'group', 'aria-label': 'Flagship model to trace through the stack' });
  const segButtons = new Map();
  for (const id of ['all', ...models]) {
    const b = el('button', { type: 'button', 'aria-pressed': 'false' }, id === 'all' ? 'whole stack' : id);
    b.addEventListener('click', () => select(id));
    seg.append(b);
    segButtons.set(id, b);
  }
  pick.append(seg);
  const graphHost = el('div', { class: 'viz-stage' });
  body.append(pick, graphHost);
  left.append(
    bar,
    body,
    el('div', {
      class: 'instrument-note',
      html: 'Every box is a public repository pinned to one commit; every arc is one <code>depends_on</code> edge, flowing upward from tokens to flagships. Arcs into the flagship runtimes bow right, the rest bow left. Hover, focus or tap a box to isolate its wiring; press Enter to jump to its layer.',
    }),
  );

  // ── right: info + terminal ──
  const info = el('div', { class: 'dag-info', 'aria-live': 'polite' });
  const term = el('div', { class: 'term' });
  const termTitle = el('span', {}, 'silistack plan');
  const pre = el('pre', { tabindex: '0', 'aria-label': 'Plan output' });
  const copyBtn = el('button', { type: 'button', class: 'btn btn-sm' }, 'Copy clone script');
  const parity = el('span', { class: 'parity' });
  term.append(
    el('div', { class: 'term-bar' }, el('i'), el('i'), el('i'), termTitle),
    pre,
    el('div', { class: 'term-foot' }, copyBtn, parity),
  );
  right.append(info, term);

  let L = null;
  let nodeEls = new Map();
  let edgeEls = [];
  let current = 'all';
  let closure = new Set(doc.repositories.map((r) => r.id));
  let stepOf = new Map();
  let script = '';
  let narrow = null;

  function build() {
    L = layout(doc, narrow);
    graphHost.textContent = '';
    nodeEls = new Map();
    edgeEls = [];
    const s = svg('svg', {
      class: 'dag-svg',
      viewBox: `0 0 ${L.W} ${L.H}`,
      role: 'group',
      'aria-label': `Dependency graph of ${doc.repositories.length} repositories across ${L.bands.length} layers, as an arc diagram`,
    });
    const gBands = svg('g');
    const gEdges = svg('g');
    const gFlow = svg('g');
    const gNodes = svg('g');
    s.append(gBands, gEdges, gFlow, gNodes);

    for (const band of L.bands) {
      const colour = LAYER_COLORS[band.layer];
      gBands.append(
        svg('rect', { x: L.W / 2 - L.nodeW / 2 - 7, y: band.y0 - 4, width: 3, height: band.y1 - band.y0 + 8, rx: 1.5, fill: colour, opacity: 0.85 }),
      );
    }

    for (const edge of L.edges) {
      const colour = LAYER_COLORS[byId.get(edge.from).layer_index];
      const e = svg('path', { class: 'dag-edge', d: edge.d, style: `--ec:${colour}` });
      const f = svg('path', { class: 'dag-flow', d: edge.d });
      gEdges.append(e);
      gFlow.append(f);
      edgeEls.push({ from: edge.from, to: edge.to, e, f });
    }

    for (const r of L.ordered) {
      const p = L.pos.get(r.id);
      const colour = LAYER_COLORS[r.layer_index];
      const g = svg('g', {
        class: 'dag-node',
        transform: `translate(${p.x - L.nodeW / 2},${p.y - L.nodeH / 2})`,
        style: `--nc:${colour}`,
        tabindex: '0',
        role: 'button',
        'aria-label': `${r.id}, layer ${r.layer}. ${r.role}`,
      });
      const step = svg('text', { class: 'n-step', x: L.nodeW - 10, y: L.nodeH / 2 + 4, 'text-anchor': 'end' }, '');
      g.append(
        svg('rect', { width: L.nodeW, height: L.nodeH, rx: 9 }),
        svg('text', { class: 'n-name', x: 12, y: L.nodeH / 2 + 5, style: narrow ? 'font-size:13.5px' : null }, r.id),
        step,
      );
      g.addEventListener('pointerenter', () => focusNode(r.id));
      g.addEventListener('focus', () => focusNode(r.id));
      g.addEventListener('pointerleave', () => focusNode(null));
      g.addEventListener('blur', () => focusNode(null));
      const go = () => {
        const target = document.getElementById(`layer-${r.layer_index}`);
        if (target) target.scrollIntoView();
      };
      g.addEventListener('click', go);
      g.addEventListener('keydown', (ev) => {
        if (ev.key === 'Enter' || ev.key === ' ') {
          ev.preventDefault();
          go();
        }
      });
      gNodes.append(g);
      nodeEls.set(r.id, { g, step });
    }
    graphHost.append(s);
    paint(null);
  }

  function paint(focus) {
    for (const [id, { g, step }] of nodeEls) {
      const inClosure = closure.has(id);
      const near = focus && (id === focus || byId.get(focus).depends_on.includes(id) || dependents.get(focus).includes(id));
      g.classList.toggle('dim', focus ? !near : !inClosure);
      g.classList.toggle('sel', id === focus);
      step.textContent = current !== 'all' && stepOf.has(id) ? `${narrow ? '' : 'step '}${String(stepOf.get(id)).padStart(2, '0')}` : `L${byId.get(id).layer}`;
    }
    for (const { from, to, e, f } of edgeEls) {
      const inClosure = closure.has(from) && closure.has(to);
      const touches = focus && (from === focus || to === focus);
      const on = focus ? touches : current !== 'all' && inClosure;
      e.classList.toggle('on', !!on);
      e.classList.toggle('dim', focus ? !touches : !inClosure);
      f.classList.toggle('on', focus ? !!touches : current !== 'all' && inClosure);
    }
  }

  function showInfo(id) {
    if (!id) {
      const spec = current === 'all' ? null : doc.models[current];
      info.innerHTML = spec
        ? `<div class="eyebrow">Flagship trace</div><h3>${esc(spec.display_name)}</h3>
           <p>${esc(spec.architecture_family)}</p>
           <dl><dt>upstream</dt><dd>${esc(spec.upstream_base_model)}</dd>
           <dt>closure</dt><dd>${closure.size} of ${doc.repositories.length} repositories</dd>
           <dt>release</dt><dd><a class="link ext" href="${esc(spec.huggingface_repo)}" rel="noopener">${esc(spec.huggingface_repo.replace('https://huggingface.co/', ''))}</a></dd></dl>`
        : `<div class="eyebrow">Whole stack</div><h3>${doc.repositories.length} repositories, one acyclic graph</h3>
           <p>${esc(doc.umbrella.role)}</p>
           <dl><dt>schema</dt><dd>${esc(doc.schema)}</dd><dt>flagships</dt><dd>${esc(models.join(' · '))}</dd></dl>`;
      return;
    }
    const r = byId.get(id);
    const lname = layerNames[r.layer_index] || '';
    info.style.setProperty('--accent', LAYER_COLORS[r.layer_index]);
    info.innerHTML = `<div class="eyebrow">Layer ${esc(r.layer)}${lname ? ` · ${esc(lname)}` : ''}</div>
      <h3>${esc(r.id)}</h3><p>${esc(r.role)}</p>
      <dl><dt>pinned</dt><dd><a class="link ext" href="${esc(r.url)}/commit/${esc(r.pinned_commit_sha)}" rel="noopener">${esc(r.pinned_commit_sha.slice(0, 12))}</a></dd>
      <dt>license</dt><dd>${esc(r.license === 'NOASSERTION' ? 'not yet declared' : r.license)}</dd>
      <dt>needs</dt><dd>${esc(r.depends_on.join(', ') || 'nothing (root)')}</dd>
      <dt>feeds</dt><dd>${esc(dependents.get(id).join(', ') || '—')}</dd></dl>`;
  }

  let focusTimer = 0;
  function focusNode(id) {
    clearTimeout(focusTimer);
    if (id) {
      paint(id);
      showInfo(id);
    } else {
      focusTimer = setTimeout(() => {
        info.style.removeProperty('--accent');
        paint(null);
        showInfo(null);
      }, 220);
    }
  }

  async function select(id) {
    current = id;
    for (const [k, b] of segButtons) b.setAttribute('aria-pressed', String(k === id));
    const repos = id === 'all' ? topologicalSortRepos(doc) : resolveModelClosure(doc, id);
    closure = new Set(repos.map((r) => r.id));
    stepOf = new Map(repos.map((r, i) => [r.id, i + 1]));
    paint(null);
    showInfo(null);
    try {
      if (id === 'all') {
        const clone = await buildClonePlan(doc);
        script = renderCloneScript(clone);
        termTitle.textContent = 'silistack clone-plan --shell';
        pre.innerHTML = `<span class="c-prompt">$</span> <span class="c-cmd">silistack clone-plan --shell</span>\n${esc(script)}<span class="c-dim"># clone-plan SHA-256:</span> <span class="c-hash">${clone.plan_sha256}</span>`;
      } else {
        const [plan, clone] = await Promise.all([buildModelPlan(doc, id), buildClonePlan(doc, { modelId: id })]);
        script = renderCloneScript(clone);
        termTitle.textContent = `silistack plan --model ${id}`;
        pre.innerHTML = `<span class="c-prompt">$</span> <span class="c-cmd">silistack plan --model ${esc(id)}</span>\n${planText(plan)}`;
      }
      parity.innerHTML = '<b>✓</b> hashed in your browser — same digest as the CLI';
    } catch (err) {
      pre.textContent = `plan unavailable: ${err.message}`;
      parity.textContent = '';
    }
    pre.scrollTop = 0;
  }

  copyBtn.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(script);
      copyBtn.textContent = 'Copied';
    } catch (err) {
      copyBtn.textContent = 'Copy blocked';
    }
    setTimeout(() => {
      copyBtn.textContent = 'Copy clone script';
    }, 1600);
  });

  const ro = new ResizeObserver(() => {
    const n = graphHost.clientWidth < 520;
    if (n !== narrow) {
      narrow = n;
      build();
    }
  });
  ro.observe(graphHost);
  narrow = graphHost.clientWidth < 520;
  build();
  select('all');

  return { select, destroy: () => ro.disconnect() };
}
