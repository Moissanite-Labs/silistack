// Shells and the bit budget: how large a ball of lattice points fits in a given number of bits.
// Exact counting in BigInt, following siliquant's Construction-A reference
// (experiments/hamming-lattices-real-weights-2026-11-24/hamming.py: shells, poly_pow, ball_bound):
//   N_r = sum_w A_w [q^r] O(q)^w E(q)^(16-w)   with E, O the theta series of the even / odd integers
//   and A_w the weight enumerator of the extended Hamming [16,11,4] code; the series of a group is
//   that of one block raised to the number of blocks; the ball is the largest whole squared radius
//   whose running count stays within 2^bits.
// Differences from the repo, none of which change a count: squared lengths in A16 are even, so the
// block series is squared in the variable q^2; Z^n uses the exact power-series recurrence
// m c_m = 2 sum_k ((n+1) k^2 - m) c_(m-k^2) instead of repeated products; the work is cut into
// short slices so the page never stalls. Scale bits follow the repo for 32 weights (one byte, the
// packed file) and 128 weights (16 bits); 16 bits for a lone 16-weight block is this demo's choice.

import { INK, TAU, accentOf, animate, button, canvas2d, clamp, controls, el, readouts, reducedMotion, rgba, segmented, slider, smooth, stage, statusLine } from '../lib/kit.js';

/** Weight enumerator of the extended Hamming [16,11,4] code (MacWilliams from its dual RM(1,4)). */
export const HAMMING_16_11_4 = [[0, 1n], [4, 140n], [6, 448n], [8, 870n], [10, 448n], [12, 140n], [16, 1n]];

/** Weights under one ball -> blocks of 16, scale bits, slider step, and the radii the repo states. */
export const GROUPS = {
  16: { blocks: 1, scaleBits: 16, step: 1, repo: {}, note: 'One block alone is not a repo arm (16 scale bits assumed here).' },
  32: { blocks: 2, scaleBits: 8, step: 1, repo: { 136: 1207, 88: 151 }, note: 'This is the 18-byte block of the packed file.' },
  128: { blocks: 8, scaleBits: 16, step: 4, repo: { 560: 5213, 368: 651 }, note: 'This is the arm the repo recommends at 4.5 bpw when there is no calibration data.' },
};

/** Bits left for the point when a group of n weights gets `bpw` bits per weight in total. */
export const budgetFor = (n, bpw) => Math.round(bpw * n) - GROUPS[n].scaleBits;

const zeros = (limit) => new Array(limit + 1).fill(0n);

/** Run a stepping generator to completion (Node checks); the page runs the same generators in slices. */
export function run(gen) {
  let s = gen.next();
  while (!s.done) s = gen.next();
  return s.value;
}

function* phase(gen, from, to) {
  let s = gen.next();
  while (!s.done) {
    yield from + (to - from) * s.value;
    s = gen.next();
  }
  return s.value;
}

function timesSparse(dense, sparse, limit) {
  const out = zeros(limit);
  for (let r = 0; r <= limit; r += 1) {
    const x = dense[r];
    if (x === 0n) continue;
    for (const [c, mult] of sparse) {
      if (r + c > limit) break;
      out[r + c] += x * mult;
    }
  }
  return out;
}

function* mulSteps(a, b, limit) {
  const out = zeros(limit);
  for (let i = 0; i <= limit; i += 1) {
    const x = a[i];
    if (x === 0n) continue;
    for (let j = 0; j <= limit - i; j += 1) if (b[j] !== 0n) out[i + j] += x * b[j];
    if (i % 16 === 0) yield i / limit;
  }
  return out;
}

function* squareSteps(a, limit) {
  const out = zeros(limit);
  for (let k = 0; k <= limit; k += 1) {
    let s = 0n;
    for (let i = 0; 2 * i < k; i += 1) if (a[i] !== 0n) s += a[i] * a[k - i];
    s *= 2n;
    if (k % 2 === 0) s += a[k / 2] * a[k / 2];
    out[k] = s;
    if (k % 8 === 0) yield (k / limit) ** 2;
  }
  return out;
}

/** Points of A16 on each squared radius 0..limit. */
export function* a16ShellSteps(limit) {
  const E = [];
  const O = [];
  for (let k = 0; k * k <= limit; k += 1) (k % 2 ? O : E).push([k * k, k === 0 ? 1n : 2n]);
  const one = zeros(limit);
  one[0] = 1n;
  const Opow = [one];
  const Epow = [one];
  for (let i = 1; i <= 16; i += 1) {
    Opow.push(timesSparse(Opow[i - 1], O, limit));
    Epow.push(timesSparse(Epow[i - 1], E, limit));
    yield 0;
  }
  const total = zeros(limit);
  for (let t = 0; t < HAMMING_16_11_4.length; t += 1) {
    const [w, words] = HAMMING_16_11_4[t];
    const p = yield* phase(mulSteps(Opow[w], Epow[16 - w], limit), t / 7, (t + 1) / 7);
    for (let r = 0; r <= limit; r += 1) if (p[r] !== 0n) total[r] += words * p[r];
  }
  return total;
}

/** Points of Z^n on each squared radius 0..limit: theta_3(q)^n by its exact recurrence. */
export function* integerShellSteps(n, limit) {
  const c = zeros(limit);
  c[0] = 1n;
  const n1 = BigInt(n + 1);
  for (let m = 1; m <= limit; m += 1) {
    let s = 0n;
    for (let k = 1; k * k <= m; k += 1) s += (n1 * BigInt(k * k) - BigInt(m)) * c[m - k * k];
    c[m] = (2n * s) / BigInt(m);
    if (m % 64 === 0) yield m / limit;
  }
  return c;
}

export function log2Big(c) {
  if (c <= 0n) return -Infinity;
  const len = c.toString(2).length;
  return len <= 53 ? Math.log2(Number(c)) : len - 53 + Math.log2(Number(c >> BigInt(len - 53)));
}

/** Shell counts at radii 0, step, 2·step, … with running totals and their base-2 logs. */
export function makeTable(counts, step) {
  const cum = [];
  let total = 0n;
  for (const c of counts) cum.push((total += c));
  return { step, counts, cum, lgCount: Float64Array.from(counts, log2Big), lgCum: Float64Array.from(cum, log2Big) };
}

/** Largest whole squared radius whose ball holds at most 2^bits points, as the repo's ball_bound. */
export function ballBound(table, bits) {
  const cap = 1n << BigInt(bits);
  let lo = 0;
  let hi = table.cum.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (table.cum[mid] > cap) hi = mid;
    else lo = mid + 1;
  }
  if (lo === 0 || lo === table.cum.length) return null; // the table must reach past the budget
  const count = table.cum[lo - 1];
  let half = 0;
  while (2n * table.cum[half] < count) half += 1;
  return { r2: lo * table.step - 1, count, log2: table.lgCum[lo - 1], medianR2: half * table.step };
}

/** Everything one group needs: A16 repeated over its blocks and Z^n, counted far enough for maxBits. */
export function* countSteps(n, maxBits) {
  const { blocks } = GROUPS[n];
  let lnFact = 0;
  for (let i = 2; i <= n / 2; i += 1) lnFact += Math.log(i);
  // Radius of the n-ball whose volume is 2^maxBits cells of volume 2^5 per block, plus a margin.
  let limit = 2 * Math.ceil(0.53 * (Math.exp((2 * lnFact) / n) / Math.PI) * 2 ** ((2 * (maxBits + 5 * blocks)) / n)) + 8;
  for (;;) {
    const shell = yield* phase(a16ShellSteps(limit), 0, 0.3);
    if (shell.some((c, r) => r % 2 === 1 && c !== 0n)) throw new Error('A16 has no odd squared lengths');
    let group = shell.filter((_, r) => r % 2 === 0);
    const squarings = Math.log2(blocks);
    for (let s = 0; s < squarings; s += 1) group = yield* phase(squareSteps(group, limit / 2), 0.3 + (0.6 * s) / squarings, 0.3 + (0.6 * (s + 1)) / squarings);
    const a16 = makeTable(group, 2);
    if (a16.cum[a16.cum.length - 1] > 1n << BigInt(maxBits)) {
      const zn = makeTable(yield* phase(integerShellSteps(n, limit), 0.9, 1), 1);
      return { a16, zn, kissing: shell[4], limit };
    }
    limit = 2 * Math.floor(limit * 0.65) + 8;
  }
}

const FONT = '10.5px "JetBrains Mono", monospace';
const fmtInt = (b) => b.toLocaleString('en-US');

export default function mount(root) {
  root.textContent = '';
  const accent = accentOf(root);
  const state = { n: 32, bits: budgetFor(32, 4.5), compare: true };
  const tables = new Map();
  const jobs = new Map();
  let progress = 0;
  let timer = 0;
  let started = false;
  let cur = null; // { t, ball, zball } for the current state
  let shownR2 = 0;

  const top = controls(root, true);
  top.append(el('span', { class: 'viz-label' }, 'weights per ball'));
  segmented(top, {
    label: 'Weights under one ball',
    options: Object.keys(GROUPS).map((n) => ({ value: +n, label: n })),
    value: state.n,
    onChange: (n) => setGroup(n),
  });
  top.append(el('span', { class: 'spacer' }));
  const cmpBtn = button(top, {
    label: 'compare Z^n',
    title: 'Overlay the plain integer lattice at the same bit budget',
    onClick: () => {
      state.compare = !state.compare;
      refresh();
    },
  });

  const box = stage(root);
  const view = canvas2d(box, { fill: true, label: 'Shells of the lattice and the cumulative point count against the bit budget.' });
  view.canvas.style.height = '100%';
  const sizeStage = () => {
    box.style.height = `${root.clientWidth < 540 ? 410 : 286}px`;
  };
  const ro = new ResizeObserver(sizeStage);
  ro.observe(root);
  sizeStage();

  const bar = controls(root);
  const budget = slider(bar, {
    label: 'budget',
    min: budgetFor(state.n, 2),
    max: state.bits,
    step: 1,
    value: state.bits,
    format: (v) => `${v} bits`,
    onChange: (v) => {
      state.bits = v;
      refresh();
    },
  });
  const presets = [4.5, 3].map((bpw) => ({
    bpw,
    node: button(bar, { label: `${bpw.toFixed(1)} bpw`, title: `Budget that gives ${bpw.toFixed(1)} bits per weight with the scale`, onClick: () => setBits(budgetFor(state.n, bpw)) }),
  }));
  const out = readouts(root, [
    { key: 'first', label: 'first shell r²=4' },
    { key: 'r2', label: 'ball R²' },
    { key: 'lg', label: 'log2 points' },
    { key: 'bpw', label: 'bits per weight' },
  ]);
  const note = statusLine(root);

  function setBits(bits) {
    state.bits = bits;
    budget.set(bits);
    refresh();
  }

  function setGroup(n) {
    state.n = n;
    Object.assign(budget.input, { min: budgetFor(n, 2), max: budgetFor(n, 4.5), step: GROUPS[n].step });
    setBits(budgetFor(n, 4.5));
    ensure(n);
  }

  function ensure(n) {
    if (tables.has(n) || jobs.has(n)) return;
    jobs.set(n, countSteps(n, budgetFor(n, 4.5)));
    if (!timer) timer = setTimeout(pump, 0);
  }

  // Run the selected group's count (or any pending one) for a few milliseconds, then yield to the page.
  function pump() {
    timer = 0;
    const n = jobs.has(state.n) ? state.n : jobs.keys().next().value;
    const job = jobs.get(n);
    const t0 = performance.now();
    let s = job.next();
    while (!s.done && performance.now() - t0 < 7) s = job.next();
    if (s.done) {
      jobs.delete(n);
      tables.set(n, s.value);
    } else if (n === state.n) progress = s.value;
    if (jobs.size) timer = setTimeout(pump, 0);
    refresh();
  }

  function refresh() {
    const { n, bits, compare } = state;
    const cfg = GROUPS[n];
    const t = tables.get(n);
    cmpBtn.setAttribute('aria-pressed', String(compare));
    for (const p of presets) p.node.setAttribute('aria-pressed', String(bits === budgetFor(n, p.bpw)));
    const bpw = ((bits + cfg.scaleBits) / n).toFixed(3);
    out.set('bpw', bpw);
    if (!t) {
      cur = null;
      for (const k of ['first', 'r2', 'lg']) out.set(k, '…');
      note.set(`Counting the points of A16 on every shell, exactly, for a ball over ${n} weights…`);
      loop.kick();
      return;
    }
    const ball = ballBound(t.a16, bits);
    const zball = ballBound(t.zn, bits);
    cur = { t, ball, zball };
    const name = cfg.blocks === 1 ? 'A16' : `A16×${cfg.blocks}`;
    const first = t.a16.counts[2];
    out.set('first', cfg.blocks > 1 && first === BigInt(cfg.blocks) * t.kissing ? `${cfg.blocks} × ${fmtInt(t.kissing)}` : fmtInt(first));
    out.set('r2', String(ball.r2), 'acc');
    out.set('lg', ball.log2.toFixed(3));
    let html = `<span class="acc">R² = ${ball.r2}</span> is the largest ball of ${name} with at most 2^${bits} points (it holds 2^${ball.log2.toFixed(3)}); (${bits} + ${cfg.scaleBits} scale bits) / ${n} = ${bpw} bpw.`;
    if (n === 16 || bits === budgetFor(n, 4.5)) html += ` ${cfg.note}`;
    if (cfg.repo[bits]) html += cfg.repo[bits] === ball.r2 ? ' <span class="ok">The repo’s exporter uses this radius.</span>' : ' <span class="bad">Differs from the repo’s exporter table.</span>';
    if (compare) html += ` Z^${n} fills the same budget by R² = ${zball.r2}: A16 keeps 2^11 of the 2^16 parity patterns per block, so its ball has ${(ball.r2 / zball.r2).toFixed(2)}× the squared radius.`;
    note.set(html);
    view.canvas.setAttribute(
      'aria-label',
      `Shells of ${name} drawn as rings out to the ball of squared radius ${ball.r2}, and the cumulative count of points (log2 ${ball.log2.toFixed(1)}) reaching the budget line at ${bits} bits.${compare ? ` The integer lattice reaches the same budget at squared radius ${zball.r2}.` : ''}`,
    );
    loop.kick();
  }

  function drawDisc(ctx, b, time) {
    const { t, ball, zball } = cur;
    const cx = b.x + b.w / 2;
    const cy = b.y + b.h / 2;
    const rad = Math.min(b.w, b.h) / 2 - 24;
    const px = (r2) => rad * Math.sqrt(r2 / t.limit);
    const { lgCount } = t.a16;
    const lgTop = lgCount[lgCount.length - 1];
    // One ring per pixel of radius: the brightest shell that lands there.
    const bins = new Float32Array(Math.ceil(rad) + 2).fill(-1);
    for (let i = 1; i < lgCount.length; i += 1) {
      const p = Math.round(px(2 * i));
      if (lgCount[i] > bins[p]) bins[p] = lgCount[i];
    }
    let lgMin = lgTop;
    for (const v of bins) if (v >= 0 && v < lgMin) lgMin = v;
    const span = Math.max(1, lgTop - lgMin);
    const edge = px(shownR2);
    ctx.lineWidth = 1;
    ctx.globalCompositeOperation = 'lighter';
    for (let p = 1; p < bins.length; p += 1) {
      if (bins[p] < 0) continue;
      const glow = 0.06 + 0.5 * ((bins[p] - lgMin) / span) ** 3;
      ctx.strokeStyle = p <= edge + 0.5 ? rgba(accent, glow) : rgba(INK.lo, glow * 0.3);
      ctx.beginPath();
      ctx.arc(cx, cy, p, 0, TAU);
      ctx.stroke();
    }
    ctx.fillStyle = rgba(accent, 0.9);
    ctx.beginPath();
    ctx.arc(cx, cy, 1.6, 0, TAU);
    ctx.fill();
    // The count sweeps outward, shell by shell, until the budget is spent.
    if (time !== null && time < 1) {
      ctx.strokeStyle = rgba(INK.hi, 0.5 * (1 - time * time));
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, cy, Math.max(1, edge * time), 0, TAU);
      ctx.stroke();
    }
    ctx.strokeStyle = rgba(accent, 0.3);
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.arc(cx, cy, edge, 0, TAU);
    ctx.stroke();
    ctx.globalCompositeOperation = 'source-over';
    ctx.strokeStyle = INK.hi;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(cx, cy, edge, 0, TAU);
    ctx.stroke();
    ctx.setLineDash([1.5, 4]);
    ctx.strokeStyle = rgba(INK.hi, 0.55);
    ctx.beginPath();
    ctx.arc(cx, cy, px(ball.medianR2), 0, TAU);
    ctx.stroke();
    if (state.compare) {
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = INK.mid;
      ctx.beginPath();
      ctx.arc(cx, cy, px(zball.r2), 0, TAU);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.textBaseline = 'alphabetic';
    ctx.textAlign = 'left';
    ctx.fillStyle = INK.lo;
    ctx.fillText(`shells of A16${GROUPS[state.n].blocks > 1 ? `×${GROUPS[state.n].blocks}` : ''}`, b.x + 12, b.y + 18);
    ctx.fillStyle = accent;
    ctx.fillText(`ball R² ${ball.r2}`, b.x + 12, b.y + b.h - 10);
    ctx.textAlign = 'right';
    ctx.fillStyle = INK.lo;
    ctx.fillText(`half lie beyond ${ball.medianR2}`, b.x + b.w - 12, b.y + 18);
    if (state.compare) {
      ctx.fillStyle = INK.mid;
      ctx.fillText(`Z^${state.n} ball ${zball.r2}`, b.x + b.w - 12, b.y + b.h - 10);
    }
  }

  function drawChart(ctx, b, time) {
    const { t, ball, zball } = cur;
    const { n, bits, compare } = state;
    const x0 = b.x + 38;
    const x1 = b.x + b.w - 14;
    const y0 = b.y + b.h - (compare ? 36 : 24);
    const y1 = b.y + 30;
    const yMax = budgetFor(n, 4.5) * 1.2;
    const X = (r2) => x0 + ((x1 - x0) * r2) / t.limit;
    const Y = (lg) => y0 - ((y0 - y1) * Math.max(0, lg)) / yMax;
    const trace = (table, key) => {
      ctx.beginPath();
      for (let p = 0; p <= x1 - x0; p += 1) {
        const i = Math.min(table[key].length - 1, Math.floor((p / (x1 - x0)) * t.limit / table.step));
        ctx.lineTo(x0 + p, Y(table[key][i]));
      }
    };
    ctx.lineWidth = 1;
    ctx.strokeStyle = INK.line;
    ctx.beginPath();
    ctx.moveTo(x0, y1 - 8);
    ctx.lineTo(x0, y0);
    ctx.lineTo(x1, y0);
    ctx.stroke();
    // Points on each shell (filled) under the running total (line).
    trace(t.a16, 'lgCount');
    ctx.lineTo(x1, y0);
    ctx.lineTo(x0, y0);
    ctx.fillStyle = rgba(accent, 0.13);
    ctx.fill();
    if (compare) {
      trace(t.zn, 'lgCum');
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = INK.mid;
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.globalCompositeOperation = 'lighter';
    trace(t.a16, 'lgCum');
    ctx.strokeStyle = rgba(accent, 0.25);
    ctx.lineWidth = 5;
    ctx.stroke();
    ctx.globalCompositeOperation = 'source-over';
    ctx.strokeStyle = accent;
    ctx.lineWidth = 1.6;
    ctx.stroke();
    // Budget line and where each lattice meets it.
    const yb = Y(bits);
    ctx.lineWidth = 1;
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = rgba(INK.hi, 0.85);
    ctx.beginPath();
    ctx.moveTo(x0, yb);
    ctx.lineTo(x1, yb);
    ctx.stroke();
    const drop = (r2, lg, colour) => {
      ctx.setLineDash([2, 3]);
      ctx.strokeStyle = colour;
      ctx.beginPath();
      ctx.moveTo(X(r2), Y(lg));
      ctx.lineTo(X(r2), y0);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = INK.bg;
      ctx.beginPath();
      ctx.arc(X(r2), Y(lg), 3.2, 0, TAU);
      ctx.fill();
      ctx.stroke();
    };
    if (compare) drop(zball.r2, zball.log2, INK.mid);
    drop(shownR2, ball.log2, accent);
    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.arc(X(shownR2), Y(ball.log2), 1.6, 0, TAU);
    ctx.fill();
    if (time !== null && time < 1) {
      const r2 = shownR2 * time * time;
      const lg = t.a16.lgCum[Math.min(t.a16.lgCum.length - 1, Math.floor(r2 / t.a16.step))];
      ctx.fillStyle = INK.hi;
      ctx.beginPath();
      ctx.arc(X(r2), Y(lg), 2.4, 0, TAU);
      ctx.fill();
      ctx.textAlign = 'left';
      ctx.fillText(`2^${lg.toFixed(0)}`, X(r2) + 7, Y(lg) + 13);
    }
    ctx.textBaseline = 'alphabetic';
    ctx.textAlign = 'right';
    ctx.fillStyle = INK.hi;
    ctx.fillText(String(bits), x0 - 6, yb + 3.5);
    ctx.fillStyle = INK.lo;
    if (yb < y0 - 14) ctx.fillText('0', x0 - 6, y0 + 3.5);
    ctx.textAlign = 'left';
    ctx.fillText('log2 points within r²', x0 + 6, b.y + 18);
    ctx.textAlign = 'center';
    const tag = (text, r2, row, colour) => {
      const half = ctx.measureText(text).width / 2;
      ctx.fillStyle = colour;
      ctx.fillText(text, clamp(X(r2), x0 + half - 30, x1 - half + 10), y0 + 14 + 12 * row);
    };
    tag(`R² ${ball.r2}`, shownR2, 0, accent);
    if (compare) tag(`Z^${n} ${zball.r2}`, zball.r2, 1, INK.mid);
  }

  function draw(clock, dt) {
    if (!started) {
      started = true; // nothing is counted until the instrument is first on screen
      ensure(state.n);
    }
    const { ctx, width: W, height: H } = view;
    ctx.clearRect(0, 0, W, H);
    ctx.font = FONT;
    if (!cur) {
      ctx.textAlign = 'center';
      ctx.fillStyle = INK.lo;
      ctx.fillText(`counting shells exactly  ${Math.round(progress * 100)}%`, W / 2, H / 2 + 34);
      ctx.strokeStyle = INK.line;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(W / 2, H / 2 - 8, 22, 0, TAU);
      ctx.stroke();
      ctx.strokeStyle = accent;
      ctx.beginPath();
      ctx.arc(W / 2, H / 2 - 8, 22, -TAU / 4, -TAU / 4 + TAU * progress);
      ctx.stroke();
      return;
    }
    const still = reducedMotion();
    const target = cur.ball.r2;
    // A smaller group's table ends below the previous ball: snap rather than ease in from outside it.
    if (shownR2 > (cur.t.a16.lgCum.length - 1) * cur.t.a16.step) shownR2 = target;
    shownR2 = still || Math.abs(target - shownR2) < 0.5 ? target : shownR2 + (target - shownR2) * (1 - Math.exp(-dt * 12));
    const time = still ? null : smooth(clamp((clock % 7) / 3.4, 0, 1)) * (clock % 7 < 3.4 ? 1 : 2);
    const wide = W >= 500;
    const disc = wide ? { x: 0, y: 0, w: Math.min(H, W * 0.47), h: H } : { x: 0, y: 0, w: W, h: Math.min(236, H * 0.54) };
    const chart = wide ? { x: disc.w, y: 0, w: W - disc.w, h: H } : { x: 0, y: disc.h, w: W, h: H - disc.h };
    ctx.strokeStyle = INK.line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    if (wide) ctx.moveTo(disc.w + 0.5, 14), ctx.lineTo(disc.w + 0.5, H - 14);
    else ctx.moveTo(14, disc.h + 0.5), ctx.lineTo(W - 14, disc.h + 0.5);
    ctx.stroke();
    drawDisc(ctx, disc, time);
    drawChart(ctx, chart, time);
  }

  const loop = animate(root, draw);
  refresh();

  return {
    set(next) {
      if (next.n && next.n !== state.n) setGroup(next.n);
      if (next.compare !== undefined) state.compare = !!next.compare;
      if (next.bits) setBits(next.bits);
      else refresh();
    },
    destroy() {
      clearTimeout(timer);
      jobs.clear();
      loop.stop();
      ro.disconnect();
      view.destroy();
    },
  };
}
