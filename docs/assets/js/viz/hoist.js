// Prefix hoist: why forward-only (evolution-strategy) training is affordable.
// Followed from silitrain/es_core.py: PrefixHoistSpec + PRESET_HOIST_SPECS (layer splits, the
// layer-count bound L/(L-P), the stored reference_speedup_x constants), LinearResidualLayer,
// capture_prefix_cache, run_hoisted_suffix and verify_prefix_hoist_exact.
//
// Symbols used here: L = layers, P = frozen prefix layers, n = antithetic pairs (2n members).
// Exact: the evaluation counts, the ratio, the bound, and a full-vs-hoisted parity run of the
// repo's synthetic residual layer y = x + 0.25 (W + delta) x, executed in the browser.
// Illustrated: the timing. One layer evaluation = one tick, every layer assumed equal cost, both
// panels given the same work rate. The parity run uses this site's seeded PRNG (not Python's
// random.Random), dim 8, batch 2, and antithetic +delta / -delta members, so it reproduces the
// repo's 0.0 result in kind, not its digits.

import { accentOf, animate, button, canvas2d, clamp, controls, gaussian, INK, mulberry32, readouts, reducedMotion, rgba, segmented, slider, stage, statusLine } from '../lib/kit.js';

// PRESET_HOIST_SPECS, verbatim: total_layers, prefix_layers, reference_speedup_x.
export const PRESETS = [
  { id: 'qwen2.5-1.5b', label: 'Qwen2.5-1.5B', short: 'Qwen2.5', L: 28, P: 10, ref: 1.564 },
  { id: 'gemma-4-e2b', label: 'Gemma-4-E2B', short: 'Gemma-4', L: 35, P: 10, ref: 1.266 },
  { id: 'inkling-2-mini', label: 'Inkling-2-Mini', short: 'Inkling-2', L: 24, P: 6, ref: 1.345, loop: [6, 17] },
];

/** Layer evaluations for one ES step on one batch item, with and without the hoist. */
export function hoistCounts(L, P, n) {
  const members = 2 * n;
  const naive = members * L;
  const hoisted = P + members * (L - P);
  return { members, naive, hoisted, saved: naive - hoisted, ratio: naive / hoisted, bound: L / (L - P), skipped: P / L };
}

/**
 * Port of verify_prefix_hoist_exact on the synthetic linear residual stack. Runs every member
 * twice (all L layers from the input, and suffix-only from the cached prefix state) and returns
 * the largest absolute output difference plus the number of layer evaluations each path executed.
 */
export function parityCheck({ L, P, n, dim = 8, batch = 2, seed = 180001 }) {
  const g = gaussian(mulberry32(seed));
  const matrix = (sd) => Array.from({ length: dim }, () => Float64Array.from({ length: dim }, () => sd * g()));
  const weights = Array.from({ length: L }, () => matrix(0.1));
  const inputs = Array.from({ length: batch }, () => Float64Array.from({ length: dim }, () => 0.5 * g()));
  let fullEvals = 0;
  let hoistedEvals = 0;
  const forward = (w, x, delta, sign) => {
    const out = new Float64Array(dim);
    for (let r = 0; r < dim; r += 1) {
      let acc = 0;
      if (delta) for (let c = 0; c < dim; c += 1) acc += (w[r][c] + sign * delta[r][c]) * x[c];
      else for (let c = 0; c < dim; c += 1) acc += w[r][c] * x[c];
      out[r] = x[r] + 0.25 * acc;
    }
    return out;
  };
  // capture_prefix_cache: layers 0..P-1 once per batch input, no perturbation.
  const cache = inputs.map((x0) => {
    let h = x0;
    for (let l = 0; l < P; l += 1) {
      h = forward(weights[l], h, null, 1);
      hoistedEvals += 1;
    }
    return h;
  });
  let maxAbsDiff = 0;
  for (let k = 0; k < n; k += 1) {
    const deltas = Array.from({ length: L - P }, () => matrix(0.02));
    for (const sign of [1, -1]) {
      for (let b = 0; b < batch; b += 1) {
        let hs = cache[b]; // run_hoisted_suffix
        for (let l = P; l < L; l += 1) {
          hs = forward(weights[l], hs, deltas[l - P], sign);
          hoistedEvals += 1;
        }
        let hf = inputs[b]; // full unhoisted forward
        for (let l = 0; l < L; l += 1) {
          hf = forward(weights[l], hf, l < P ? null : deltas[l - P], sign);
          fullEvals += 1;
        }
        for (let i = 0; i < dim; i += 1) maxAbsDiff = Math.max(maxAbsDiff, Math.abs(hf[i] - hs[i]));
      }
    }
  }
  return { maxAbsDiff, fullEvals: fullEvals / batch, hoistedEvals: hoistedEvals / batch };
}

const x3 = (v) => `${v.toFixed(3)}x`;

const parityText = (d) => (d === 0 ? '0.0' : d.toExponential(2));

/** Status text for one configuration (all numbers computed; strings are static). */
export function statusHtml(preset, P, n, lead = '', parity = 0) {
  const c = hoistCounts(preset.L, P, n);
  const head = `${lead}<b>${preset.label}</b>${P !== preset.P ? ` at P = ${P}` : ''}, ${c.members} members: ${c.naive} layer evaluations become <span class="acc">${c.hoisted}</span>. `;
  const tail = ` Parity ${parityText(parity)}: the repo’s synthetic linear stack, run both ways here; not a model.`;
  if (P !== preset.P) {
    const inLoop = preset.loop && P > preset.loop[0] ? ' The boundary now cuts into the looped core.' : '';
    return `${head}Arithmetic only: the stored ${x3(preset.ref)} belongs to the repo’s ${preset.P}-layer split.${inLoop}${tail}`;
  }
  const gap = preset.ref - c.bound;
  const frac = `${preset.L}/${preset.L - P}`;
  const core = preset.loop ? ` Layers ${preset.loop[0]}..${preset.loop[1]} are a looped core, counted once.` : '';
  const verdict =
    gap > 0
      ? `<span class="warn">${gap.toFixed(3)} above</span> the bound ${frac}, a gap the repo leaves unexplained (its preset also freezes the embedding stage).`
      : `${Math.abs(gap).toFixed(3)} below the bound ${frac}.`;
  return `${head}The stored ${x3(preset.ref)} is a constant with no benchmark receipt, ${verdict}${core}${tail}`;
}

const FONT = '11px "JetBrains Mono", ui-monospace, monospace';
const FONT_S = '10px "JetBrains Mono", ui-monospace, monospace';
const HOLD_END = 2.4; // seconds the finished step stays on screen
const HOLD_INPUT = 1.7; // seconds the "hoisted done" keyframe stays after a control moves

/** Pixel geometry shared by drawing and pointer hit-testing. */
function geometry(w, h, dpr, L, P, members, hasLoop) {
  const snap = (v) => Math.floor(v * dpr) / dpr;
  const gap = clamp(w * 0.07, 24, 42);
  const pitch = Math.max(2, snap((w - 20 - gap) / L));
  const padX = Math.round((w - gap - pitch * L) / 2);
  const cellW = pitch - (pitch >= 6 ? 1.5 : 1);
  const xOf = (l) => padX + l * pitch + (l >= P ? gap : 0);
  const xb = padX + P * pitch + 9; // the cache node sits on the freeze boundary
  const axisH = hasLoop ? 38 : 24;
  const gridH = (h - 66 - axisH) / 2;
  const rowPitch = Math.min(14, snap(gridH / members));
  const cellH = Math.max(2, rowPitch - (rowPitch >= 8 ? 3 : rowPitch >= 5 ? 1.5 : 1));
  const topA = 28;
  const topB = topA + gridH + 30;
  const inset = (gridH - rowPitch * members) / 2;
  const yRow = (top, m) => top + inset + m * rowPitch + (rowPitch - cellH) / 2;
  return { gap, pitch, padX, cellW, cellH, rowPitch, xOf, xb, gridH, topA, topB, yRow, axisY: topB + gridH + 4 };
}

function fit(ctx, options, maxW) {
  for (const s of options) if (ctx.measureText(s).width <= maxW) return s;
  return '';
}

export default function mount(root) {
  root.textContent = '';
  const accent = accentOf(root);
  const st = { preset: PRESETS[0], P: PRESETS[0].P, n: 4 };
  let counts = hoistCounts(st.preset.L, st.P, st.n);
  let clock = 0.3; // seconds into the current ES step (starts part-way so the first frame is busy)
  let hold = 0;
  let keyframe = 1; // reduced motion: 0 prefix cached, 1 hoisted done, 2 naive done
  let drag = false;

  const top = controls(root, true);
  const presetSeg = segmented(top, {
    label: 'Model layer split from the repository presets',
    options: PRESETS.map((p) => ({ value: p.id, label: (root.clientWidth || 640) < 440 ? p.short : p.label })),
    value: st.preset.id,
    onChange(id) {
      st.preset = PRESETS.find((p) => p.id === id);
      st.P = st.preset.P;
      freeze.input.max = String(st.preset.L - 1);
      freeze.set(st.P);
      refresh();
    },
  });
  button(top, {
    label: 'Replay step',
    title: 'Run one ES step again (with reduced motion: step through its three keyframes)',
    onClick() {
      if (reducedMotion()) keyframe = (keyframe + 1) % 3;
      else clock = 0;
      hold = 0;
      describe();
      loop.kick();
    },
  });
  const view = canvas2d(stage(root), {
    aspect: 0.42,
    minHeight: 244,
    maxHeight: 300,
    label:
      'Two grids of layer evaluations for one evolution-strategy step, rows are population members and columns are layers. Top: every member recomputes every layer. Bottom: the frozen prefix runs once, its hidden state is cached, and only the suffix layers are replayed for each member. Both fill at the same work rate, so the bottom grid finishes first.',
  });
  const row = controls(root);
  const pairs = slider(row, { label: 'pairs n', min: 1, max: 8, value: st.n, onChange: (v) => ((st.n = v), refresh()) });
  const freeze = slider(row, {
    label: 'freeze P',
    min: 1,
    max: st.preset.L - 1,
    value: st.P,
    format: (v) => `${v}/${st.preset.L}`,
    onChange: (v) => ((st.P = v), refresh()),
  });
  const out = readouts(root, [
    { key: 'evals', label: 'naive → hoisted' },
    { key: 'ratio', label: 'ratio · bound' },
    { key: 'ref', label: 'stored ref · gap' },
    { key: 'parity', label: 'parity max|Δ|' },
  ]);
  const note = statusLine(root);

  const KEY_NOTES = [
    'Frame 1/3: prefix run once, its state cached. ',
    'Frame 2/3: hoisted step done; naive has done equal work. ',
    'Frame 3/3: naive step done. ',
  ];
  let parity = 0;
  function describe() {
    note.set(statusHtml(st.preset, st.P, st.n, reducedMotion() ? KEY_NOTES[keyframe] : '', parity));
  }

  function refresh() {
    counts = hoistCounts(st.preset.L, st.P, st.n);
    const onPreset = st.P === st.preset.P;
    const gap = st.preset.ref - counts.bound;
    parity = parityCheck({ L: st.preset.L, P: st.P, n: st.n }).maxAbsDiff;
    out.set('evals', `${counts.naive} → ${counts.hoisted}`, 'acc');
    out.set('ratio', `${counts.ratio.toFixed(3)} · ${counts.bound.toFixed(3)}`);
    out.set('ref', onPreset ? `${x3(st.preset.ref)} ${gap > 0 ? '+' : '−'}${Math.abs(gap).toFixed(3)}` : `${x3(st.preset.ref)} (P=${st.preset.P})`, onPreset && gap > 0 ? 'warn' : '');
    out.set('parity', parityText(parity), parity === 0 ? 'ok' : 'bad');
    hold = HOLD_INPUT;
    keyframe = 1;
    describe();
    loop.kick();
  }

  // Dragging the dashed boundary on the canvas mirrors the "freeze P" slider.
  const geomNow = () => geometry(view.width, view.height, view.dpr, st.preset.L, st.P, counts.members, !!st.preset.loop);
  const pointerX = (ev) => ev.clientX - view.canvas.getBoundingClientRect().left;
  const setFromX = (x) => {
    const g = geomNow();
    const P = clamp(Math.round((x - g.padX - 9) / g.pitch), 1, st.preset.L - 1);
    if (P === st.P) return;
    st.P = P;
    freeze.set(P);
    refresh();
  };
  const onDown = (ev) => {
    if (Math.abs(pointerX(ev) - geomNow().xb) > 18) return;
    drag = true;
    view.canvas.setPointerCapture(ev.pointerId);
    ev.preventDefault();
  };
  const onMove = (ev) => {
    if (drag) setFromX(pointerX(ev));
    else view.canvas.style.cursor = Math.abs(pointerX(ev) - geomNow().xb) <= 18 ? 'ew-resize' : '';
  };
  const onUp = () => {
    drag = false;
  };
  view.canvas.addEventListener('pointerdown', onDown);
  view.canvas.addEventListener('pointermove', onMove);
  view.canvas.addEventListener('pointerup', onUp);
  view.canvas.addEventListener('pointercancel', onUp);

  function draw(work, flare) {
    const { ctx, width: w, height: h } = view;
    const { L, loop: core } = st.preset;
    const { P } = st;
    const { members: M, naive: N, hoisted: H } = counts;
    const g = geometry(w, h, view.dpr, L, P, M, !!core);
    const wn = Math.min(Math.floor(work), N);
    const wh = Math.min(Math.floor(work), H);
    const cached = wh >= P;
    const tail = M * 1.3; // how many evaluations the scan glow trails behind the front
    ctx.clearRect(0, 0, w, h);
    ctx.textBaseline = 'alphabetic';

    // One cell: dim socket, then fill by state, then an additive flash while freshly evaluated.
    const glows = [];
    const cell = (x, y, cw, ch, age, colour, alpha) => {
      if (age < 0) {
        ctx.fillStyle = rgba(INK.lo, 0.13);
        ctx.fillRect(x, y, cw, ch);
        return;
      }
      ctx.fillStyle = rgba(colour, alpha);
      ctx.fillRect(x, y, cw, ch);
      if (age < tail) glows.push([x, y, cw, ch, 1 - age / tail]);
    };
    const rowAlpha = (m) => (m % 2 ? 0.42 : 0.88); // +eps member bright, its -eps partner paler

    // Naive panel: every member walks every layer; the prefix columns are M identical copies.
    for (let m = 0; m < M; m += 1) {
      const y = g.yRow(g.topA, m);
      const reached = wn - (P * M + m) > 0;
      ctx.fillStyle = rgba(INK.lo, reached ? 0.5 : 0.16);
      ctx.fillRect(g.xOf(P - 1) + g.cellW, y + g.cellH / 2 - 0.5, g.xOf(P) - g.xOf(P - 1) - g.cellW, 1);
      for (let l = 0; l < L; l += 1) {
        const idx = l * M + m;
        const age = idx < wn ? (wn < N ? wn - 1 - idx : tail) : -1;
        if (l < P) cell(g.xOf(l), y, g.cellW, g.cellH, age, INK.lo, 0.5);
        else cell(g.xOf(l), y, g.cellW, g.cellH, age, accent, rowAlpha(m));
      }
    }

    // Hoisted panel: skipped prefix evaluations as a stipple, one prefix lane, cache node, fan-out.
    const yc = g.topB + g.gridH / 2;
    const ph = clamp(g.rowPitch * 1.25, 5, 9);
    ctx.font = FONT_S;
    ctx.textAlign = 'right';
    const tag = fit(ctx, ['cached once', 'cache'], g.xb - 8 - g.padX);
    const tagW = ctx.measureText(tag).width;
    const tagY = yc - ph / 2 - 6;
    ctx.fillStyle = rgba(accent, cached ? 0.95 : 0.3);
    ctx.fillText(tag, g.xb - 8, tagY);
    ctx.fillStyle = rgba(INK.lo, 0.5);
    for (let m = 0; m < M; m += 1) {
      const y = g.yRow(g.topB, m) + g.cellH / 2;
      if (Math.abs(y - yc) < ph / 2 + 2.5) continue;
      const besideTag = y > tagY - 13 && y < tagY + 5;
      for (let l = 0; l < P; l += 1) {
        const x = g.xOf(l) + g.cellW / 2;
        if (besideTag && x > g.xb - 13 - tagW) continue;
        ctx.fillRect(Math.round(x) - 0.5, Math.round(y) - 0.5, 1, 1);
      }
    }
    for (let l = 0; l < P; l += 1) {
      const age = l < wh ? (wh < H ? wh - 1 - l : tail) : -1;
      cell(g.xOf(l), yc - ph / 2, g.cellW, ph, age, accent, 0.95);
    }
    const xs = g.xOf(P);
    ctx.lineWidth = 1;
    ctx.strokeStyle = rgba(accent, cached ? 0.85 : 0.2);
    ctx.beginPath();
    ctx.moveTo(g.xOf(P - 1) + g.cellW, yc);
    ctx.lineTo(g.xb - 4, yc);
    ctx.stroke();
    for (let m = 0; m < M; m += 1) {
      const y = g.yRow(g.topB, m);
      const started = wh - (P + m) > 0;
      ctx.strokeStyle = rgba(accent, started ? (m % 2 ? 0.4 : 0.7) : cached ? 0.22 : 0.08);
      ctx.beginPath();
      ctx.moveTo(g.xb + 4, yc);
      ctx.bezierCurveTo(g.xb + (xs - g.xb) * 0.6, yc, g.xb + (xs - g.xb) * 0.4, y + g.cellH / 2, xs - 1, y + g.cellH / 2);
      ctx.stroke();
      for (let l = P; l < L; l += 1) {
        const idx = P + (l - P) * M + m;
        const age = idx < wh ? (wh < H ? wh - 1 - idx : tail) : -1;
        cell(g.xOf(l), y, g.cellW, g.cellH, age, accent, rowAlpha(m));
      }
    }

    // Freeze boundary (drag handle below), then the cache node on top of it.
    ctx.strokeStyle = rgba(INK.mid, drag ? 0.8 : 0.42);
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    for (const t of [g.topA, g.topB]) {
      ctx.moveTo(g.xb + 0.5, t - 3);
      ctx.lineTo(g.xb + 0.5, t + g.gridH + 3);
    }
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = rgba(INK.mid, drag ? 1 : 0.75);
    ctx.beginPath();
    ctx.moveTo(g.xb + 0.5, g.axisY);
    ctx.lineTo(g.xb + 5.5, g.axisY + 7);
    ctx.lineTo(g.xb - 4.5, g.axisY + 7);
    ctx.fill();
    ctx.fillStyle = INK.bg;
    ctx.beginPath();
    ctx.arc(g.xb + 0.5, yc, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = rgba(accent, cached ? 1 : 0.12);
    ctx.fill();
    ctx.strokeStyle = rgba(accent, cached ? 1 : 0.55);
    ctx.stroke();

    // Additive light: scan fronts and the flare when the prefix state is cached.
    ctx.globalCompositeOperation = 'lighter';
    for (const [x, y, cw, ch, k] of glows) {
      ctx.fillStyle = rgba(accent, 0.3 * k);
      ctx.fillRect(x - 1.5, y - 1.5, cw + 3, ch + 3);
      ctx.fillStyle = rgba('#ffffff', 0.55 * k * k);
      ctx.fillRect(x, y, cw, ch);
    }
    if (cached) {
      const r = 9 + 16 * flare;
      const halo = ctx.createRadialGradient(g.xb, yc, 0, g.xb, yc, r);
      halo.addColorStop(0, rgba(accent, 0.5 + 0.4 * flare));
      halo.addColorStop(1, rgba(accent, 0));
      ctx.fillStyle = halo;
      ctx.fillRect(g.xb - r, yc - r, r * 2, r * 2);
    }
    ctx.globalCompositeOperation = 'source-over';

    // Panel headers: what runs, and the live evaluation counter.
    const header = (y, tag, tagColour, texts, done, total, doneColour) => {
      ctx.font = FONT;
      ctx.textAlign = 'right';
      const full = w >= 440 ? ' layer evals' : '';
      const reserve = ctx.measureText(`${total} / ${total}${full}`).width;
      ctx.fillStyle = done >= total ? doneColour : INK.mid;
      ctx.fillText(`${done} / ${total}${full}`, w - g.padX, y);
      ctx.textAlign = 'left';
      ctx.fillStyle = tagColour;
      ctx.fillText(tag, g.padX, y);
      const tw = ctx.measureText(`${tag} `).width;
      ctx.fillStyle = INK.lo;
      ctx.fillText(fit(ctx, texts, w - 2 * g.padX - reserve - tw - 12), g.padX + tw, y);
    };
    header(g.topA - 9, 'NAIVE', INK.hi, [`${M} full passes, prefix recomputed ${M}×`, `${M} full passes`, `${M} passes`], wn, N, INK.hi);
    header(g.topB - 9, 'HOISTED', accent, [`1 prefix pass, cached, then ${M} suffix rollouts`, `1 prefix + ${M} suffix rollouts`, `1 + ${M} suffix`], wh, H, accent);

    // Axis: which layers are frozen, which are perturbed, and the looped core when there is one.
    ctx.font = FONT_S;
    const ay = g.axisY + 17;
    ctx.fillStyle = INK.lo;
    ctx.textAlign = 'right';
    ctx.fillText(fit(ctx, [`frozen L0..${P - 1}`, `L0..${P - 1}`, `${P}`], g.xb - 8 - g.padX), g.xb - 9, ay);
    ctx.textAlign = 'left';
    const roomR = w - g.padX - g.xb - 9;
    const legendW = ctx.measureText('+ε  −ε').width + 30;
    const right = fit(ctx, [`perturbed L${P}..${L - 1}`, `L${P}..${L - 1}`, `${L - P}`], roomR - legendW - 10) || fit(ctx, [`L${P}..${L - 1}`, `${L - P}`], roomR);
    ctx.fillText(right, g.xb + 10, ay);
    if (roomR - ctx.measureText(right).width - 10 >= legendW) {
      let x = w - g.padX - legendW;
      for (const [alpha, text] of [[0.88, '+ε'], [0.42, '−ε']]) {
        ctx.fillStyle = rgba(accent, alpha);
        ctx.fillRect(x, ay - 8, 8, 8);
        ctx.fillStyle = INK.lo;
        ctx.fillText(text, x + 12, ay);
        x += 12 + ctx.measureText(text).width + 8;
      }
    }
    if (core) {
      const x0 = g.xOf(core[0]);
      const x1 = g.xOf(core[1]) + g.cellW;
      const by = ay + 10;
      const text = fit(ctx, [`looped core L${core[0]}..${core[1]}`, `loop ${core[0]}..${core[1]}`], x1 - x0 - 24);
      const tw = ctx.measureText(text).width;
      const mid = (x0 + x1) / 2;
      ctx.strokeStyle = rgba(INK.lo, 0.7);
      ctx.beginPath();
      ctx.moveTo(x0 + 0.5, by - 4);
      ctx.lineTo(x0 + 0.5, by + 0.5);
      ctx.lineTo(mid - tw / 2 - 6, by + 0.5);
      ctx.moveTo(mid + tw / 2 + 6, by + 0.5);
      ctx.lineTo(x1 - 0.5, by + 0.5);
      ctx.lineTo(x1 - 0.5, by - 4);
      ctx.stroke();
      ctx.textAlign = 'center';
      ctx.fillStyle = INK.lo;
      ctx.fillText(text, mid, by + 4);
    }
  }

  // One ES step, drawn at a constant work rate: both panels receive the same number of layer
  // evaluations per second, so the hoisted panel finishes at H/N of the naive panel's time.
  const loop = animate(root, (_t, dt) => {
    const { naive: N, hoisted: H } = counts;
    if (reducedMotion()) {
      draw([st.P, H, N][keyframe], keyframe === 0 ? 1 : 0);
      return;
    }
    if (hold > 0) {
      hold -= dt;
      if (hold <= 0) clock = 0;
      draw(H, 0);
      return;
    }
    const span = clamp(N / 45, 4.5, 8); // seconds for the naive step (chosen for legibility)
    clock += dt;
    if (clock > span + HOLD_END) clock = 0;
    const sinceCache = clock - (span * st.P) / N;
    draw(Math.min(N, (N * clock) / span), sinceCache >= 0 ? Math.exp(-sinceCache / 0.45) : 0);
  });
  view.onResize = () => loop.kick();
  refresh();
  hold = 0;

  return {
    state: st,
    set(next) {
      if (next.preset) presetSeg.set(next.preset, true);
      if (next.n) {
        st.n = clamp(next.n, 1, 8);
        pairs.set(st.n);
      }
      if (next.P) {
        st.P = clamp(next.P, 1, st.preset.L - 1);
        freeze.set(st.P);
      }
      refresh();
    },
    destroy() {
      loop.stop();
      view.destroy();
      view.canvas.removeEventListener('pointerdown', onDown);
      view.canvas.removeEventListener('pointermove', onMove);
      view.canvas.removeEventListener('pointerup', onUp);
      view.canvas.removeEventListener('pointercancel', onUp);
    },
  };
}
