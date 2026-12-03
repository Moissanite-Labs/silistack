// Contract gate and loss meter (silitok).
//
// Top half: the BOS guard. Ported from silitok/contracts.py: assert_valid_token_ids,
// assert_sequence_has_bos and encode_with_bos_guard (repair and strict_upstream paths), with the
// Gemma 4 preset (bos = 2, vocab = 262144) and the error codes and messages the repo raises.
// Bottom half: the loss meter. Ported from silitok/nll.py: TokenWeightedNllAccumulator
// (add_sequence, finalize, verify_no_mixing) with Neumaier compensation inside each sequence and
// again across sequence totals, perplexity clamp at 709 and the default tolerance 1e-9.
//
// Simplifications (the logic above is exact; the inputs are chosen for the demo):
//  - The upstream tokenizer is a stand-in built on the mapping used by the repo's test mock
//    (id = 100 + charCode % 200). Empty text encodes to no ids here so EMPTY_TOKENS is reachable.
//  - verify_tokenizer_metadata (tokenizer attributes against the contract) is not modelled.
//  - Losses are synthetic: every token of a row carries the same slider value, and each id after
//    BOS counts as one scored token. No model is evaluated. Masks are not modelled.
//  - Rows are checked independently so each verdict is visible; in the library an uncaught raise
//    stops the run at the first bad row.

import { accentOf, animate, button, canvas2d, controls, el, INK, reducedMotion, rgba, segmented, slider, stage, statusLine } from '../lib/kit.js';

export const GEMMA4 = Object.freeze({ name: 'gemma4', bos: 2, vocab: 262144 });
export const OOV_ID = GEMMA4.vocab; // the first id outside [0, vocab)
export const DEFAULT_TOL = 1e-9;
export const NUDGE = 1e-8;
const TEXTS = ['Hi there', 'tokenize'];
const LABELS = ['A', 'B'];
const MAX_NATS = 6;

export class SilitokError extends Error {
  constructor(code, detail, index = -1) {
    super(`[${code}] ${detail}`);
    this.code = code;
    this.detail = detail;
    this.index = index;
  }
}

const strictInt = (v, label) => {
  if (typeof v !== 'number' || !Number.isInteger(v)) throw new SilitokError('INVALID_INT_TOKEN', `${label} must be an integer, got ${typeof v}`);
  return v;
};

export function assertValidTokenIds(ids, vocabSize, label = 'input') {
  const seq = ids.map((t) => strictInt(t, label));
  if (!seq.length) throw new SilitokError('EMPTY_TOKENS', `Empty token sequence for ${label}`);
  seq.forEach((tid, idx) => {
    if (tid < 0 || tid >= vocabSize) throw new SilitokError('TOKEN_OOB', `Token ID out of vocabulary bounds [0, ${vocabSize}) at ${label}[${idx}]: got ${tid}`, idx);
  });
  return seq;
}

export function assertSequenceHasBos(ids, { bosId = 2, vocabSize = null, label = 'input' } = {}) {
  const seq = ids.map((t) => strictInt(t, label));
  if (!seq.length) throw new SilitokError('EMPTY_TOKENS', `Empty token sequence for ${label}; expected ids[0] == ${bosId}`);
  if (seq[0] !== bosId) throw new SilitokError('MISSING_BOS', `Missing explicit BOS token for ${label}: expected ids[0] == ${bosId}, got ${seq[0]}`, 0);
  if (vocabSize !== null) assertValidTokenIds(seq, vocabSize, label);
  return seq;
}

/** Stand-in tokenizer: encode(text, addSpecialTokens). `oovAt` swaps one content id for OOV_ID. */
export function makeUpstream({ dropsBos = false, oovAt = -1 } = {}) {
  return (text, addSpecial) => {
    const ids = Array.from(text, (ch) => 100 + (ch.charCodeAt(0) % 200));
    if (oovAt >= 0 && oovAt < ids.length) ids[oovAt] = OOV_ID;
    return addSpecial && !dropsBos ? [GEMMA4.bos, ...ids] : ids;
  };
}

/** The ids encode_with_bos_guard hands to the assertion, and the label it uses for them. */
export function guardCandidate(encode, text, { strict = false, label = 'input' } = {}) {
  if (strict) return { ids: encode(text, true), label: `${label}.upstream` };
  const raw = encode(text, false);
  return { ids: raw.length && raw[0] === GEMMA4.bos ? raw : [GEMMA4.bos, ...raw], label };
}

export function encodeWithBosGuard(encode, text, opts = {}) {
  const c = guardCandidate(encode, text, opts);
  return assertSequenceHasBos(c.ids, { bosId: GEMMA4.bos, vocabSize: GEMMA4.vocab, label: c.label });
}

/** One row through the guard. `checks` mirrors the order the repo tests in: empty, BOS, range. */
export function guardRow(encode, text, { strict = false, label = 'input' } = {}) {
  const rawSpecial = encode(text, true);
  const upstreamDropped = !rawSpecial.length || rawSpecial[0] !== GEMMA4.bos; // diagnose_upstream_bos_drop
  const { ids } = guardCandidate(encode, text, { strict, label });
  let error = null;
  try {
    encodeWithBosGuard(encode, text, { strict, label });
  } catch (err) {
    if (!(err instanceof SilitokError)) throw err;
    error = err;
  }
  const failed = !error ? 3 : error.code === 'EMPTY_TOKENS' ? 0 : error.code === 'MISSING_BOS' ? 1 : 2;
  const checks = [0, 1, 2].map((i) => (i < failed ? 'pass' : i === failed ? 'fail' : 'skip'));
  return { ok: !error, ids, error, checks, failIndex: error ? error.index : -1, upstreamDropped };
}

export class TokenWeightedNllAccumulator {
  constructor() {
    this.sum = 0;
    this.comp = 0;
    this.totalTokens = 0;
    this.means = [];
  }

  neumaierAdd(value) {
    const t = this.sum + value;
    if (Math.abs(this.sum) >= Math.abs(value)) this.comp += this.sum - t + value;
    else this.comp += value - t + this.sum;
    this.sum = t;
  }

  addSequence(tokenNlls) {
    let s = 0;
    let c = 0;
    let n = 0;
    tokenNlls.forEach((val, idx) => {
      if (typeof val !== 'number' || !Number.isFinite(val) || val < 0) throw new SilitokError('INVALID_NLL', `Invalid NLL at index ${idx}: ${val}`);
      const t = s + val;
      if (Math.abs(s) >= Math.abs(val)) c += s - t + val;
      else c += val - t + s;
      s = t;
      n += 1;
    });
    if (n === 0) throw new SilitokError('EMPTY_ACTIVE_TOKENS', 'Sequence has zero active tokens');
    const total = s + c;
    this.neumaierAdd(total);
    this.totalTokens += n;
    this.means.push(total / n);
    return [total / n, n];
  }

  finalize() {
    if (this.totalTokens <= 0 || !this.means.length) throw new SilitokError('ZERO_TOKENS', 'Cannot finalize NLL accumulator with zero tokens');
    const totalSum = this.sum + this.comp;
    const weighted = totalSum / this.totalTokens;
    const exMean = this.means.reduce((a, b) => a + b, 0) / this.means.length;
    return {
      tokenWeightedNll: weighted,
      perplexity: Math.exp(Math.min(weighted, 709)),
      totalNllSum: totalSum,
      totalTokens: this.totalTokens,
      exampleCount: this.means.length,
      unweightedExampleMeanNll: exMean,
      aggregationSkewNats: Math.abs(weighted - exMean),
    };
  }

  verifyNoMixing(reported, tol = DEFAULT_TOL) {
    const res = this.finalize();
    if (!Number.isFinite(reported)) throw new SilitokError('INVALID_REPORTED_NLL', `Non-finite reported NLL: ${reported}`);
    if (Math.abs(reported - res.tokenWeightedNll) > tol) {
      throw new SilitokError(
        'NLL_AGGREGATION_MIXING',
        `Reported NLL ${reported.toFixed(9)} != exact token-weighted NLL ${res.tokenWeightedNll.toFixed(9)} ` +
          `(unweighted per-example mean=${res.unweightedExampleMeanNll.toFixed(9)}, skew=${res.aggregationSkewNats.toFixed(9)})`,
      );
    }
    return res;
  }
}

/** Whole instrument state -> gate verdict per row, accumulator report, verify_no_mixing verdict. */
export function evaluate(state) {
  const rows = state.rows.map((r, i) => {
    const oovAt = state.oov && i === 1 && r.n > 0 ? Math.min(2, r.n - 1) : -1;
    const g = guardRow(makeUpstream({ dropsBos: state.dropsBos, oovAt }), TEXTS[i].slice(0, r.n), { strict: state.strict, label: LABELS[i] });
    return { ...g, name: LABELS[i], n: r.n, v: r.v, scored: false, meterError: null };
  });
  const acc = new TokenWeightedNllAccumulator();
  for (const row of rows) {
    if (!row.ok) continue;
    try {
      acc.addSequence(new Array(row.ids.length - 1).fill(row.v)); // every id after BOS is one scored token
      row.scored = true;
    } catch (err) {
      row.meterError = err;
    }
  }
  let report = null;
  let meterError = null;
  let verify = null;
  try {
    report = acc.finalize();
  } catch (err) {
    meterError = err;
  }
  if (report) {
    const r = state.reported === 'ex' ? report.unweightedExampleMeanNll : state.reported === 'nudge' ? report.tokenWeightedNll + NUDGE : report.tokenWeightedNll;
    verify = { r, diff: Math.abs(r - report.tokenWeightedNll), ok: true, error: null };
    try {
      acc.verifyNoMixing(r);
    } catch (err) {
      verify.ok = false;
      verify.error = err;
    }
  }
  return { rows, report, meterError, verify };
}

const tiny = (x) => (x === 0 ? '0' : x.toExponential(1));
const F10 = '10px "JetBrains Mono", monospace';
const F11 = '11px "JetBrains Mono", monospace';
const GHOST = 'rgba(132,145,170,0.55)';

function describe(state, ev) {
  const [a, b] = ev.rows;
  const parts = [];
  if (state.strict && state.dropsBos) parts.push('<b>Strict</b> keeps the upstream ids; id 2 is missing, so the guard raises.');
  else if (state.strict) parts.push('<b>Strict</b>: upstream kept id 2 at ids[0].');
  else if (state.dropsBos) parts.push('Upstream dropped &lt;bos&gt;; <b>repair</b> prepends id 2.');
  else parts.push('<b>Repair</b> prepends id 2; upstream was healthy anyway.');
  if (state.oov) {
    if (b.error && b.error.code === 'TOKEN_OOB') parts.push(`Row B holds id ${OOV_ID}, one past the last valid id: <span class="bad">TOKEN_OOB</span> at [${b.failIndex}].`);
    else if (b.n === 0) parts.push('Row B has no token to corrupt.');
    else parts.push('The bad id in row B is never reached: the BOS check raised first.');
  }
  for (const row of [a, b]) {
    if (row.meterError) parts.push(`Row ${row.name} is just [2], no scored token: <span class="bad">${row.meterError.code}</span>.`);
  }
  if (!ev.report) {
    parts.push(`<span class="bad">${ev.meterError.code}</span>: no token survived, so no loss is printed.`);
  } else if (!ev.verify.ok) {
    const tw = ev.report.tokenWeightedNll.toFixed(6);
    const why = state.reported === 'ex' ? `is the mean of sequence means, not the token-weighted ${tw}` : 'is off by 1e-8, ten times the tolerance';
    parts.push(`Reported ${ev.verify.r.toFixed(6)} ${why}: <span class="bad">NLL_AGGREGATION_MIXING</span>.`);
  } else if (state.reported === 'ex') {
    parts.push('The two averages coincide here, so the check cannot tell them apart: <span class="ok">PASS</span>.');
  } else {
    parts.push(`Reported value is the token-weighted mean over ${ev.report.totalTokens} tokens: <span class="ok">PASS</span>.`);
  }
  return parts.join(' ');
}

export default function mount(root) {
  root.textContent = '';
  const accent = accentOf(root);
  const state = { dropsBos: true, strict: false, oov: false, rows: [{ n: 2, v: 1.0 }, { n: 6, v: 3.0 }], reported: 'ex' };
  let ev = evaluate(state);

  const top = controls(root, true);
  const dropBtn = button(top, { label: '', onClick: () => flip('dropsBos') });
  const oovBtn = button(top, { label: '', onClick: () => flip('oov') });
  const group = (parent, label) => {
    const g = el('span', { style: { display: 'inline-flex', alignItems: 'center', flexWrap: 'wrap', gap: '8px 10px' } }, el('span', { class: 'viz-label' }, label));
    parent.append(g);
    return g;
  };
  segmented(group(top, 'guard'), {
    label: 'Guard mode',
    options: [{ value: 'repair', label: 'repair' }, { value: 'strict', label: 'strict' }],
    value: 'repair',
    onChange: (v) => { state.strict = v === 'strict'; refresh(); },
  });

  const stageNode = stage(root);
  const isNarrow = () => root.clientWidth - 32 < 460;
  const ranges = [];
  const sizeStage = () => {
    stageNode.style.height = `${isNarrow() ? 354 : 272}px`;
    for (const input of ranges) input.style.width = root.clientWidth < 326 ? '112px' : '';
  };
  sizeStage();
  const view = canvas2d(stageNode, {
    fill: true,
    label:
      'Two token sequences pass through the begin-of-sequence guard, each with three check lamps and a verdict. Below, a bar per scored token with the token-weighted mean and the mean of per-sequence means drawn as lines, and the verdict on the reported loss.',
  });
  view.canvas.style.height = '100%';

  const sliders = controls(root);
  state.rows.forEach((row, i) => {
    ranges.push(slider(sliders, { label: `${LABELS[i]} tokens`, min: 0, max: 8, step: 1, value: row.n, onChange: (v) => { row.n = Math.round(v); refresh(); } }).input);
    ranges.push(slider(sliders, { label: `${LABELS[i]} nats/tok`, min: 0, max: MAX_NATS, step: 0.1, value: row.v, format: (v) => v.toFixed(1), onChange: (v) => { row.v = Math.round(v * 10) / 10; refresh(); } }).input);
  });
  sizeStage();
  segmented(group(controls(root), 'reported NLL'), {
    label: 'Which number the evaluation reports',
    options: [{ value: 'ex', label: 'mean of seq means' }, { value: 'tok', label: 'token-weighted' }, { value: 'nudge', label: 'token-weighted + 1e-8' }],
    value: state.reported,
    onChange: (v) => { state.reported = v; refresh(); },
  });
  const note = statusLine(root);

  // Eased display values; they start on target so the first frame is already correct.
  const disp = { bos: ev.rows.map((r) => (r.ids[0] === GEMMA4.bos ? 1 : 0)), v: state.rows.map((r) => r.v), tok: 0, ex: 0, r: 0 };
  const targets = () => ({ tok: ev.report ? ev.report.tokenWeightedNll : 0, ex: ev.report ? ev.report.unweightedExampleMeanNll : 0, r: ev.verify ? ev.verify.r : 0 });
  Object.assign(disp, targets());

  function flip(key) {
    state[key] = !state[key];
    refresh();
  }

  function refresh() {
    ev = evaluate(state);
    const narrow = isNarrow();
    dropBtn.textContent = `${narrow ? 'drop BOS' : 'upstream drops BOS'} · ${state.dropsBos ? 'on' : 'off'}`;
    dropBtn.setAttribute('aria-pressed', String(state.dropsBos));
    oovBtn.textContent = `${narrow ? 'OOV id' : 'inject OOV id'} · ${state.oov ? 'on' : 'off'}`;
    oovBtn.setAttribute('aria-pressed', String(state.oov));
    const rp = ev.report;
    const gate = ev.rows.map((r) => `row ${r.name} ${r.ok ? 'passes' : `fails with ${r.error.code}`}`).join(', ');
    const meter = rp
      ? `token-weighted NLL ${rp.tokenWeightedNll.toFixed(6)}, mean of sequence means ${rp.unweightedExampleMeanNll.toFixed(6)}, skew ${rp.aggregationSkewNats.toFixed(6)} nats, perplexity ${rp.perplexity.toFixed(3)}; reported value ${ev.verify.ok ? 'passes' : 'is rejected'}`
      : `no loss: ${ev.meterError.code}`;
    view.canvas.setAttribute('aria-label', `Begin-of-sequence guard over two token rows: ${gate}. Loss meter: ${meter}.`);
    note.set(describe(state, ev));
    if (loop) loop.kick();
  }

  const text = (ctx, s, x, y, color, align = 'left', font = F10) => {
    ctx.font = font;
    ctx.textAlign = align;
    ctx.fillStyle = color;
    ctx.fillText(s, x, y);
  };
  const lamp = (ctx, x, y, kind) => {
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, Math.PI * 2);
    if (kind === 'skip') {
      ctx.strokeStyle = GHOST;
      ctx.lineWidth = 1;
      ctx.stroke();
      return;
    }
    const c = kind === 'pass' ? INK.good : INK.bad;
    ctx.shadowColor = c;
    ctx.shadowBlur = 7;
    ctx.fillStyle = c;
    ctx.fill();
    ctx.shadowBlur = 0;
  };
  const box = (ctx, x, y, w, h, { stroke, fill = null, dash = null, glow = null }) => {
    ctx.beginPath();
    ctx.roundRect(x + 0.5, y + 0.5, w - 1, h - 1, 4);
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (glow) {
      ctx.shadowColor = glow;
      ctx.shadowBlur = 10;
    }
    ctx.setLineDash(dash || []);
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.shadowBlur = 0;
  };

  function drawGate(ctx, W, narrow, pad, t) {
    const still = reducedMotion();
    text(ctx, 'BOS GUARD', pad, 13, accent);
    text(ctx, narrow ? 'bos = 2 · vocab = 262144' : 'gemma4 contract · ids[0] = 2 · every id in [0, 262144)', W - pad, 13, INK.lo, 'right');
    const laneH = narrow ? 46 : 42;
    const x0 = pad + (narrow ? 13 : 16);
    const gap = narrow ? 3 : 5;
    const font = narrow ? F10 : F11;
    ctx.font = font;
    const oovW = Math.ceil(ctx.measureText(String(OOV_ID)).width) + (narrow ? 8 : 14);
    const cw = Math.min(42, (W - pad - x0 - 8 * gap - oovW) / 8);
    const lampLabels = narrow ? ['len', 'bos', 'range'] : ['len > 0', 'ids[0] = 2', '0 ≤ id < V'];

    ev.rows.forEach((row, i) => {
      const y = 25 + i * laneH;
      text(ctx, row.name, pad, y + 10, INK.hi, 'left', F11);
      const hasBos = row.ids[0] === GEMMA4.bos;
      const amt = disp.bos[i];
      const scan = still ? -1 : Math.floor(((t * 0.4 + i * 0.37) % 1) * (row.ids.length + 4));
      const limit = row.failIndex >= 0 ? row.failIndex : row.ids.length - 1;

      if (amt < 0.98) {
        ctx.globalAlpha = 1 - amt;
        box(ctx, x0, y, cw, 20, { stroke: INK.bad, dash: [3, 3] });
        text(ctx, '2?', x0 + cw / 2, y + 10.5, INK.bad, 'center', font);
        ctx.globalAlpha = 1;
      }
      if (amt > 0.02) {
        ctx.globalAlpha = amt;
        const bx = x0 - (1 - amt) * 14;
        const lit = scan === 0 || (row.upstreamDropped && !state.strict);
        box(ctx, bx, y, cw, 20, { stroke: accent, fill: rgba(accent, 0.18), glow: lit ? accent : null });
        text(ctx, String(GEMMA4.bos), bx + cw / 2, y + 10.5, INK.hi, 'center', font);
        ctx.globalAlpha = 1;
      }
      let x = x0 + cw + gap;
      const off = hasBos ? 1 : 0;
      row.ids.slice(off).forEach((id, j) => {
        const q = j + off;
        const w = id === OOV_ID ? Math.max(cw, oovW) : cw;
        const bad = q === row.failIndex;
        ctx.globalAlpha = row.failIndex >= 0 && q > row.failIndex ? 0.38 : 1;
        if (bad) box(ctx, x, y, w, 20, { stroke: INK.bad, fill: rgba(INK.bad, 0.14), glow: INK.bad });
        else if (q === scan && q <= limit) box(ctx, x, y, w, 20, { stroke: accent, fill: rgba(accent, 0.1), glow: accent });
        else box(ctx, x, y, w, 20, { stroke: 'rgba(148,163,184,0.34)' });
        text(ctx, String(id), x + w / 2, y + 10.5, bad ? INK.bad : INK.mid, 'center', font);
        ctx.globalAlpha = 1;
        x += w + gap;
      });

      const y2 = y + (narrow ? 32 : 30);
      let lx = x0;
      row.checks.forEach((kind, c) => {
        lamp(ctx, lx + 3, y2, kind);
        text(ctx, lampLabels[c], lx + 10, y2 + 0.5, kind === 'fail' ? INK.bad : INK.lo);
        lx += 10 + ctx.measureText(lampLabels[c]).width + (narrow ? 9 : 14);
      });
      let long;
      let short;
      if (row.ok) {
        short = !state.strict && row.upstreamDropped ? 'PASS · repaired' : 'PASS';
        long = state.strict ? 'PASS · upstream BOS intact' : row.upstreamDropped ? 'PASS · BOS restored by guard' : 'PASS · BOS prepended by guard';
      } else {
        short = row.error.code;
        const d = row.error.code === 'TOKEN_OOB' ? `ids[${row.failIndex}] = ${OOV_ID} ≥ vocab` : row.error.code === 'MISSING_BOS' ? `expected ids[0] == 2, got ${row.ids[0]}` : 'expected ids[0] == 2';
        long = `${short} · ${d}`;
      }
      ctx.font = F10;
      const label = ctx.measureText(long).width <= W - pad - lx - 6 ? long : short;
      text(ctx, label, W - pad, y2 + 0.5, row.ok ? INK.good : INK.bad, 'right');
    });
    return 25 + 2 * laneH + 2;
  }

  function drawMeter(ctx, W, H, narrow, pad, top) {
    ctx.strokeStyle = INK.line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad, top + 0.5);
    ctx.lineTo(W - pad, top + 0.5);
    ctx.stroke();
    text(ctx, 'LOSS METER', pad, top + 15, accent);
    text(ctx, narrow ? 'synthetic nats / token' : 'synthetic nats per token · Neumaier float64 sums', W - pad, top + 15, INK.lo, 'right');

    const px = pad + 18;
    const py = top + 30;
    const pw = narrow ? W - px - pad - 16 : Math.round(W * 0.46);
    const ph = narrow ? H - py - 82 : H - py - 24;
    const yOf = (v) => py + ph - (Math.min(v, MAX_NATS) / MAX_NATS) * ph;
    for (let g = 0; g <= MAX_NATS; g += 2) {
      ctx.strokeStyle = INK.line;
      ctx.beginPath();
      ctx.moveTo(px, Math.round(yOf(g)) + 0.5);
      ctx.lineTo(px + pw, Math.round(yOf(g)) + 0.5);
      ctx.stroke();
      text(ctx, String(g), px - 6, yOf(g) + 0.5, INK.lo, 'right');
    }

    // One unit-width bar per token: the token-weighted mean is the mean height of all bars.
    const total = state.rows[0].n + state.rows[1].n;
    const u = pw / Math.max(7, total + 1);
    let x = px + u * 0.25;
    ev.rows.forEach((row, i) => {
      const bw = Math.max(2, u - (u > 12 ? 4 : 2));
      const yTop = yOf(disp.v[i]);
      for (let j = 0; j < row.n; j += 1) {
        const bx = Math.round(x + j * u) + 0.5;
        if (row.scored) {
          ctx.fillStyle = rgba(accent, 0.13);
          ctx.fillRect(bx, yTop, bw, py + ph - yTop);
          ctx.strokeStyle = rgba(accent, 0.42);
          ctx.strokeRect(bx, yTop, bw, py + ph - yTop);
          ctx.shadowColor = accent;
          ctx.shadowBlur = 8;
          ctx.fillStyle = accent;
          ctx.fillRect(bx, yTop - 1, bw, 2);
          ctx.shadowBlur = 0;
        } else {
          ctx.setLineDash([3, 3]);
          ctx.strokeStyle = GHOST;
          ctx.strokeRect(bx, yTop, bw, Math.max(1, py + ph - yTop));
          ctx.setLineDash([]);
        }
      }
      if (row.n > 0) {
        const span = row.n * u;
        const options = row.scored ? [`${row.name} · ${row.n} × ${row.v.toFixed(1)}`, `${row.name} · ${row.n}`, row.name] : [`${row.name} · blocked`, row.name];
        ctx.font = F10;
        const lbl = options.find((s) => ctx.measureText(s).width <= span + u * 0.3) || row.name;
        text(ctx, lbl, x + span / 2 - (u - bw) / 2, py + ph + 12, row.scored ? INK.lo : INK.bad, 'center');
      }
      x += row.n * u + (row.n ? u * 0.5 : 0);
    });

    const rp = ev.report;
    if (rp) {
      const yT = yOf(disp.tok);
      const yE = yOf(disp.ex);
      ctx.strokeStyle = INK.mid;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(px, yE);
      ctx.lineTo(px + pw, yE);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      ctx.shadowColor = accent;
      ctx.shadowBlur = 10;
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(px, yT);
      ctx.lineTo(px + pw, yT);
      ctx.stroke();
      ctx.restore();
      if (Math.abs(yT - yE) > 3) {
        const bx = px + pw - 6.5;
        ctx.strokeStyle = INK.warn;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(bx - 3, yT);
        ctx.lineTo(bx + 3, yT);
        ctx.moveTo(bx, yT);
        ctx.lineTo(bx, yE);
        ctx.moveTo(bx - 3, yE);
        ctx.lineTo(bx + 3, yE);
        ctx.stroke();
      }
      const yR = yOf(disp.r);
      const rc = ev.verify.ok ? INK.good : INK.bad;
      ctx.fillStyle = rc;
      ctx.shadowColor = rc;
      ctx.shadowBlur = 8;
      ctx.beginPath();
      ctx.moveTo(px + pw + 2, yR);
      ctx.lineTo(px + pw + 9, yR - 4.5);
      ctx.lineTo(px + pw + 9, yR + 4.5);
      ctx.closePath();
      ctx.fill();
      ctx.shadowBlur = 0;
      text(ctx, 'r', px + pw + 12, yR + 0.5, rc);
    }

    const swatch = (sx, sy, solid) => {
      ctx.strokeStyle = solid ? accent : INK.mid;
      ctx.lineWidth = solid ? 1.6 : 1;
      ctx.setLineDash(solid ? [] : [4, 3]);
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(sx + 13, sy);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.lineWidth = 1;
    };
    const vc = rp && ev.verify.ok ? INK.good : INK.bad;
    const verdict = !rp ? `${ev.meterError.code} · no loss reported` : ev.verify.ok ? 'PASS · within 1e-9 of token-weighted' : 'NLL_AGGREGATION_MIXING';
    const cmp = rp ? `${tiny(ev.verify.diff)} ${ev.verify.ok ? '≤' : '>'} 1e-9` : '';
    if (narrow) {
      const ty = py + ph + 30;
      if (rp) {
        swatch(pad, ty, true);
        text(ctx, `token-weighted ${rp.tokenWeightedNll.toFixed(4)}`, pad + 17, ty + 0.5, accent);
        text(ctx, `seq means ${rp.unweightedExampleMeanNll.toFixed(4)}`, W - pad, ty + 0.5, INK.mid, 'right');
        swatch(W - pad - ctx.measureText(`seq means ${rp.unweightedExampleMeanNll.toFixed(4)}`).width - 17, ty, false);
        text(ctx, `skew ${rp.aggregationSkewNats.toFixed(4)}`, pad, ty + 15.5, rp.aggregationSkewNats > DEFAULT_TOL ? INK.warn : INK.mid);
        text(ctx, `perplexity ${rp.perplexity.toFixed(3)}`, W - pad, ty + 15.5, INK.mid, 'right');
        text(ctx, `r = ${ev.verify.r.toFixed(9)}`, pad, ty + 30.5, INK.hi);
        text(ctx, `|r − tw| = ${cmp}`, W - pad, ty + 30.5, vc, 'right');
      } else {
        text(ctx, 'no sequence survived the gate', pad, ty + 15.5, INK.lo);
      }
      lamp(ctx, pad + 3, ty + 46, rp && ev.verify.ok ? 'pass' : 'fail');
      text(ctx, verdict, pad + 11, ty + 46.5, vc);
    } else {
      const tx = px + pw + 34;
      const right = W - pad;
      const lh = 17;
      let ty = py + 3;
      if (rp) {
        swatch(tx, ty, true);
        text(ctx, 'token-weighted', tx + 19, ty + 0.5, INK.mid);
        text(ctx, `${rp.totalNllSum.toFixed(1)} / ${rp.totalTokens} = ${rp.tokenWeightedNll.toFixed(6)}`, right, ty + 0.5, accent, 'right');
        ty += lh;
        swatch(tx, ty, false);
        text(ctx, 'mean of seq means', tx + 19, ty + 0.5, INK.mid);
        text(ctx, rp.unweightedExampleMeanNll.toFixed(6), right, ty + 0.5, INK.mid, 'right');
        ty += lh;
        text(ctx, `skew ${rp.aggregationSkewNats.toFixed(6)}`, tx, ty + 0.5, rp.aggregationSkewNats > DEFAULT_TOL ? INK.warn : INK.mid);
        text(ctx, `perplexity ${rp.perplexity.toFixed(3)}`, right, ty + 0.5, INK.mid, 'right');
        ty += lh + 6;
        text(ctx, 'verify_no_mixing(r, tol = 1e-9)', tx, ty + 0.5, INK.lo);
        ty += lh;
        text(ctx, 'reported r', tx, ty + 0.5, INK.mid);
        text(ctx, ev.verify.r.toFixed(9), right, ty + 0.5, INK.hi, 'right');
        ty += lh;
        text(ctx, '|r − token-weighted|', tx, ty + 0.5, INK.mid);
        text(ctx, cmp, right, ty + 0.5, vc, 'right');
        ty += lh;
      } else {
        text(ctx, 'no sequence survived the gate', tx, ty + 0.5, INK.lo);
        ty += lh;
      }
      lamp(ctx, tx + 3, ty, rp && ev.verify.ok ? 'pass' : 'fail');
      text(ctx, verdict, tx + 11, ty + 0.5, vc);
    }
  }

  function frame(t, dt) {
    const { ctx } = view;
    const W = view.width;
    const H = view.height;
    const k = reducedMotion() ? 1 : 1 - Math.exp(-dt * 11);
    const tg = targets();
    for (const key of ['tok', 'ex', 'r']) disp[key] += (tg[key] - disp[key]) * k;
    ev.rows.forEach((row, i) => {
      disp.bos[i] += ((row.ids[0] === GEMMA4.bos ? 1 : 0) - disp.bos[i]) * k;
      disp.v[i] += (row.v - disp.v[i]) * k;
    });
    const narrow = W < 460;
    const pad = narrow ? 10 : 14;
    ctx.clearRect(0, 0, W, H);
    ctx.textBaseline = 'middle';
    ctx.lineWidth = 1;
    const gateBottom = drawGate(ctx, W, narrow, pad, t);
    drawMeter(ctx, W, H, narrow, pad, gateBottom + 4);
  }

  let loop = null;
  loop = animate(root, frame);
  view.onResize = () => loop.kick();
  const ro = new ResizeObserver(() => {
    sizeStage();
    refresh(); // button captions shorten on narrow panels
  });
  ro.observe(root);
  refresh();

  return {
    destroy() {
      loop.stop();
      ro.disconnect();
      view.destroy();
    },
  };
}
