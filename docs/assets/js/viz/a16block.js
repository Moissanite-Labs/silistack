// One block, end to end: quantise / store / verify 16 weights on the A16 lattice. Exact.
//
// A16 = C + 2Z^16, C the extended Hamming [16,11,4] code. Followed from the siliquant repository:
//   - the Hamming-lattice experiment's hamming.py / hamming_dp.c, closest(): nearest point by a
//     dynamic program over the 32 partial syndromes; check vector h_i = i | 16; e = 2*rint(x/2),
//     o = e + 1 if x >= e else e - 1; an odd move is taken only when strictly cheaper.
//   - the Hugging Face publisher's modeling_siliquant.py, check_a16_syndrome_errors(): y = 2k + c,
//     checks p0, s0..s3 over the low bits (masks FFFF / AAAA / CCCC / F0F0 / FF00), parity bits at
//     positions 0, 1, 2, 4, 8 and information bits at 3, 5, 6, 7, 9..15.
//   - shape/hampack.py: block scale = top * 2^(-code/16); the slider steps through that code.
// Chosen for the demo, not taken from the repo: the 16 weights (seeded Student-t with 5 degrees of
// freedom, cut at 4.5), the top scale 0.02, and letting the reader pick the scale (the pipeline
// finds it by bisection against a ball bound). The optional Hadamard turn is left out.

import { accentOf, animate, button, canvas2d, clamp, controls, el, gaussian, INK, mulberry32, readouts, reducedMotion, rgba, segmented, slider, stage, statusLine } from '../lib/kit.js';

export const N = 16;
export const MASKS = [0xffff, 0xaaaa, 0xcccc, 0xf0f0, 0xff00]; // p0, s0, s1, s2, s3
export const PARITY_POS = [0, 1, 2, 4, 8];
export const Z_EQUAL_STEP = 2 ** (5 / 16); // Z^16 at this step has A16's cell volume, 32
const TOP_SCALE = 0.02;

/** Round half to even, as C rint() and numpy.rint do. */
export function rint(v) {
  const r = Math.round(v);
  return r - v === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

/** Exact nearest point of A_n (n = 2^m) to x: Viterbi over the 2n partial syndromes. */
export function nearestA(x, m = 4) {
  const n = 1 << m;
  const states = 2 * n;
  const e = [];
  const o = [];
  const de = [];
  const dd = [];
  for (let i = 0; i < n; i += 1) {
    e[i] = 2 * rint(x[i] / 2);
    o[i] = x[i] >= e[i] ? e[i] + 1 : e[i] - 1;
    de[i] = (x[i] - e[i]) ** 2;
    dd[i] = (x[i] - o[i]) ** 2;
  }
  let S = new Float64Array(states).fill(Infinity);
  S[0] = 0;
  const take = [];
  const reach = [S];
  for (let i = 0; i < n; i += 1) {
    const h = i | n;
    const T = new Float64Array(states);
    const tk = new Uint8Array(states);
    for (let s = 0; s < states; s += 1) {
      const a = S[s] + de[i];
      const c = S[s ^ h] + dd[i];
      if (c < a) {
        T[s] = c;
        tk[s] = 1;
      } else T[s] = a;
    }
    take.push(tk);
    reach.push(T);
    S = T;
  }
  const y = new Array(n);
  const path = new Array(n + 1);
  let s = 0;
  path[n] = 0;
  for (let i = n - 1; i >= 0; i -= 1) {
    if (take[i][s]) {
      y[i] = o[i] + 0;
      s ^= i | n;
    } else y[i] = e[i] + 0;
    path[i] = s;
  }
  return { y, cost: S[0], take, reach, path };
}

/** y = 2k + c with c = y mod 2 (two's complement low bit). */
export function splitLowBits(y) {
  const c = y.map((v) => v & 1);
  return { c, k: y.map((v, i) => (v - c[i]) / 2) };
}

const parity = (v) => {
  let p = 0;
  for (let w = v; w; w &= w - 1) p ^= 1;
  return p;
};

/** Five parity checks of a 16-bit low-bit vector. `state` is the trellis end state 16*p0 + s. */
export function syndrome(c) {
  let word = 0;
  c.forEach((b, j) => {
    if (b & 1) word |= 1 << j;
  });
  const checks = MASKS.map((mask) => parity(word & mask));
  const s = checks[1] | (checks[2] << 1) | (checks[3] << 2) | (checks[4] << 3);
  return { checks, p0: checks[0], s, state: (checks[0] << 4) | s };
}

/** Plain per-weight rounding to the integer grid of the given step. */
export const roundZ = (x, step = 1) => x.map((v) => step * rint(v / step) + 0);
export const sqErr = (x, y) => x.reduce((acc, v, i) => acc + (v - y[i]) ** 2, 0);
export const scaleOf = (code) => TOP_SCALE * 2 ** (-code / 16);

/** The demo block: 16 heavy-tailed weights, the same for every visitor. */
export function sampleBlock(index) {
  const g = gaussian(mulberry32(0xa16b10c + (index + 1) * 7919));
  const w = [];
  while (w.length < N) {
    const chi = (g() ** 2 + g() ** 2 + g() ** 2 + g() ** 2 + g() ** 2) / 5;
    const t = g() / Math.sqrt(chi);
    if (Math.abs(t) < 4.5) w.push(0.02 * t);
  }
  return w;
}

const font = (px) => `${px}px "JetBrains Mono", monospace`;
const f3 = (v) => v.toFixed(3);
const crisp = (v) => Math.round(v) + 0.5;
const CHECK_NAMES = ['p0', 's0', 's1', 's2', 's3'];

export default function mount(root) {
  root.textContent = '';
  const accent = accentOf(root);
  const st = { block: 0, code: 33, compare: 'off', flips: new Uint8Array(N), hot: -1 };
  const pulse = new Float32Array(N).fill(1);
  let q = null;
  let sweep = 0;
  let dirty = true;
  let loop = null;

  const top = controls(root, true);
  button(top, { label: 'New block', onClick: () => change(() => { st.block += 1; st.flips.fill(0); sweep = 0; }) });
  top.append(el('span', { class: 'viz-label' }, 'compare'));
  segmented(top, {
    label: 'Compare with plain integer rounding',
    value: st.compare,
    options: [
      { value: 'off', label: 'off' },
      { value: 'step', label: 'Z16 step' },
      { value: 'vol', label: 'Z16 density' },
    ],
    onChange: (v) => change(() => { st.compare = v; }),
  });

  const stageNode = stage(root);
  const view = canvas2d(stageNode, {
    fill: true,
    label: 'Sixteen weights as bars, their residual to the nearest A16 lattice point, the 32-state syndrome trellis with the winning path, the stored integers split into quotient and low bit, and the five parity checks over the low bits.',
  });
  view.canvas.style.height = '100%';
  const cells = Array.from({ length: N }, (_, j) => {
    const b = el('button', { type: 'button' });
    Object.assign(b.style, { position: 'absolute', background: 'transparent', border: '0', padding: '0', cursor: 'pointer', outlineOffset: '-2px' });
    b.addEventListener('click', () => change(() => { st.flips[j] ^= 1; pulse[j] = 0; }));
    const hot = (v) => () => { st.hot = v; dirty = true; if (loop) loop.kick(); };
    b.addEventListener('pointerenter', hot(j));
    b.addEventListener('pointerleave', hot(-1));
    b.addEventListener('focus', hot(j));
    b.addEventListener('blur', hot(-1));
    stageNode.append(b);
    return b;
  });

  const bar = controls(root);
  slider(bar, { label: 'scale t', min: 0, max: 48, step: 1, value: st.code, format: (v) => scaleOf(v).toFixed(4), onChange: (v) => change(() => { st.code = v; st.flips.fill(0); }) });
  const fixBtn = button(bar, { label: 'Repair', title: 'Flip the position the syndrome names', onClick: () => change(() => { if (q.syn.p0) { st.flips[q.syn.s] ^= 1; pulse[q.syn.s] = 0; } }) });
  const clearBtn = button(bar, { label: 'Clear flips', onClick: () => change(() => st.flips.fill(0)) });
  const out = readouts(root, [
    { key: 'err', label: 'error ‖x−y‖²' },
    { key: 'syn', label: 'p0 · s3s2s1s0' },
    { key: 'loc', label: 'located position' },
    { key: 'verdict', label: 'verdict' },
  ]);
  const note = statusLine(root);

  function derive() {
    const t = scaleOf(st.code);
    const w = sampleBlock(st.block);
    const x = w.map((v) => v / t);
    const dp = nearestA(x);
    const { k, c } = splitLowBits(dp.y);
    const cs = c.map((b, j) => b ^ st.flips[j]);
    const ys = k.map((v, j) => 2 * v + cs[j]);
    const stored = [0];
    cs.forEach((b, i) => stored.push(stored[i] ^ (b ? i | N : 0)));
    const zy = roundZ(x, st.compare === 'vol' ? Z_EQUAL_STEP : 1);
    const flipped = [];
    st.flips.forEach((b, j) => b && flipped.push(j));
    q = {
      t, w, x, dp, k, c, cs, ys, stored, zy, flipped,
      wMax: Math.max(...w.map(Math.abs)),
      syn: syndrome(cs),
      errA: sqErr(x, ys),
      errZ: sqErr(x, zy),
      moved: x.filter((v, i) => Math.abs(v - dp.y[i]) > 0.5).length,
    };
  }

  function geom() {
    const W = view.width;
    const gut = W < 440 ? 22 : 34;
    const cw = (W - 2 * gut) / N;
    const stag = cw < 26 ? 10 : 0; // narrow: zig-zag the integers so three characters fit
    let yy = 6;
    const row = (h, gap) => { const at = yy; yy += h + gap; return at; };
    const g = { W, gut, cw, stag, wH: 40, rH: 38, tH: 66, hPitch: 11 };
    g.wLab = row(12, 0);
    g.wTop = row(g.wH, 6);
    g.rLab = row(12, 0);
    g.rTop = row(g.rH, 6);
    g.tTop = row(g.tH, 6);
    g.yRow = row(17 + stag, 0);
    g.kRow = row(16 + stag, 0);
    g.cRow = row(22, 0);
    g.iRow = row(12, 4);
    g.hTop = row(5 * g.hPitch, 4);
    g.H = yy;
    g.cx = (j) => gut + (j + 0.5) * cw;
    return g;
  }

  function place() {
    const g = geom();
    stageNode.style.height = `${g.H + 2}px`;
    cells.forEach((b, j) => Object.assign(b.style, { left: `${g.gut + j * g.cw}px`, top: `${g.yRow}px`, width: `${g.cw}px`, height: `${g.hTop + 5 * g.hPitch - g.yRow}px` }));
  }

  function explain() {
    const { syn, flipped: fl, errA, errZ } = q;
    const n = fl.length;
    const a = `<span class="acc">${f3(errA)}</span>`;
    if (n === 0 && st.compare === 'step') return `Z16 at the same step: <b>${f3(errZ)}</b> against ${a} for A16. It cannot lose, since every A16 point is an integer point; it pays in rate, with 16 free low bits per block instead of 11. One block, not a benchmark.`;
    if (n === 0 && st.compare === 'vol') {
      const rel = Math.round(Math.abs(1 - errA / errZ) * 100);
      return `Z16 with its step widened by 2^(5/16) = 1.242 has A16's points per volume. Here Z16 <b>${f3(errZ)}</b>, A16 ${a}: ${rel}% ${errA <= errZ ? 'lower' : 'higher'} for A16. One block, not a benchmark; single blocks fall either way.`;
    }
    if (n === 0) {
      const mv = q.moved ? `${q.moved} weight${q.moved > 1 ? 's take their' : ' takes its'} second-nearest integer so all five checks close` : 'plain rounding already lands on the lattice';
      return `Nearest A16 point at ‖x−y‖² = ${a}: ${mv}. Click or tab to a low bit c to flip it.`;
    }
    const bin = syn.s.toString(2).padStart(4, '0');
    if (!syn.p0 && !syn.s) return `<span class="bad">${n} low bits are wrong and all five checks pass.</span> The flips add up to another codeword${n === 4 ? ' (140 of the 1,820 four-flip patterns do)' : ''}, so parity cannot see them. The published files rely on a SHA-256 receipt of every file for integrity, not on this check.`;
    if (!syn.p0) return n === 2
      ? `Low bits ${fl[0]} and ${fl[1]} flipped: p0 = 0, but s = ${fl[0]} XOR ${fl[1]} = ${syn.s} is not zero. <span class="bad">Detected</span>, and the stored path ends in state ${syn.state}. Eight different pairs give this same syndrome, so no position can be named.`
      : `${n} low bits flipped: p0 = 0 with s = ${syn.s}. <span class="bad">Detected, not locatable</span>: an even number of flips never names a position.`;
    if (n === 1) return `Low bit ${fl[0]} flipped: the stored integer reads ${q.ys[fl[0]]} instead of ${q.dp.y[fl[0]]}. p0 = 1 means an odd number of flips, and s3s2s1s0 = ${bin} spells <span class="warn">${syn.s}</span>. The stored path leaves the lattice path at column ${fl[0]} and ends in state 16 + ${syn.s} = ${syn.state}. Repair flips it back.`;
    return `${n} low bits flipped, but an odd count looks exactly like one flip: the check names position ${syn.s}, which ${st.flips[syn.s] ? 'is only one of them' : 'was never touched'}. <span class="bad">Distance 4 corrects one flip and detects two, no more.</span> Repair would now give a block that is valid and wrong.`;
  }

  function refresh() {
    derive();
    const { syn, flipped: fl } = q;
    const n = fl.length;
    out.set('err', st.compare === 'off' ? f3(q.errA) : `${f3(q.errA)} · Z ${f3(q.errZ)}`, n ? 'bad' : 'acc');
    out.set('syn', `${syn.p0} · ${syn.s.toString(2).padStart(4, '0')}`, syn.state ? 'bad' : 'ok');
    out.set('loc', syn.p0 ? String(syn.s) : syn.s ? 'none' : '—', syn.p0 ? 'warn' : syn.s ? 'bad' : '');
    if (n === 0) out.set('verdict', 'valid', 'ok');
    else if (!syn.state) out.set('verdict', 'undetected', 'bad');
    else if (!syn.p0) out.set('verdict', 'detected only', 'bad');
    else if (n === 1) out.set('verdict', 'repairable', 'warn');
    else out.set('verdict', 'miscorrects', 'bad');
    fixBtn.disabled = !syn.p0;
    clearBtn.disabled = n === 0;
    fixBtn.style.opacity = fixBtn.disabled ? '0.45' : '';
    clearBtn.style.opacity = clearBtn.disabled ? '0.45' : '';
    cells.forEach((b, j) => {
      b.setAttribute('aria-pressed', String(!!st.flips[j]));
      b.setAttribute('aria-label', `Weight ${j}: stored integer ${q.ys[j]}, low bit ${q.cs[j]}${st.flips[j] ? ' (flipped)' : ''}. Press to flip the low bit.`);
    });
    note.set(explain());
    dirty = true;
  }

  function change(fn) {
    fn();
    refresh();
    loop.kick();
  }

  function draw(time) {
    const { ctx } = view;
    const g = geom();
    const { W, gut, cw, cx } = g;
    const { syn } = q;
    const right = W - gut;
    const text = (s, x, y, color, align = 'center', px = 10) => {
      ctx.font = font(px);
      ctx.fillStyle = color;
      ctx.textAlign = align;
      ctx.fillText(s, x, y);
    };
    const seg = (x1, y1, x2, y2, color, lw = 1) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    };
    const lighter = (fn) => {
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      fn();
      ctx.restore();
    };
    ctx.clearRect(0, 0, W, view.height);
    ctx.textBaseline = 'middle';
    ctx.lineCap = 'round';
    const wide = cw >= 26;

    // Column bands under the integer rows: hover / focus, and the position the syndrome names.
    const bandTop = g.yRow - 3;
    const bandH = g.hTop + 5 * g.hPitch - bandTop + 2;
    if (st.hot >= 0) {
      ctx.fillStyle = rgba(INK.hi, 0.05);
      ctx.fillRect(gut + st.hot * cw, bandTop, cw, bandH);
    }
    if (syn.p0) {
      const breathe = 0.5 + 0.5 * Math.sin(time * 3.2);
      ctx.fillStyle = rgba(INK.warn, 0.07 + 0.06 * breathe);
      ctx.fillRect(gut + syn.s * cw, bandTop, cw, bandH);
      ctx.strokeStyle = rgba(INK.warn, 0.55);
      ctx.lineWidth = 1;
      ctx.strokeRect(crisp(gut + syn.s * cw) , crisp(bandTop), Math.round(cw) - 1, Math.round(bandH) - 1);
    }

    // 1. Weights: fixed bars, a grid of spacing t that the slider refines, the lattice point as a tick.
    const range = q.wMax * 1.14;
    const wMid = g.wTop + g.wH / 2;
    const wPy = (v) => wMid - clamp(v / range, -1, 1) * (g.wH / 2 - 2);
    let mult = 1;
    while (((mult * q.t) / range) * (g.wH / 2 - 2) < 3.5) mult *= 2;
    text('weights w', gut, g.wLab + 5, INK.lo, 'left');
    text(`grid lines every ${mult > 1 ? mult : ''}t${wide ? ` = ${(mult * q.t).toFixed(4)}` : ''}`, right, g.wLab + 5, INK.lo, 'right');
    ctx.strokeStyle = INK.line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let v = mult * q.t; v <= range; v += mult * q.t) {
      for (const sgn of [1, -1]) {
        ctx.moveTo(gut, crisp(wPy(sgn * v)));
        ctx.lineTo(right, crisp(wPy(sgn * v)));
      }
    }
    ctx.stroke();
    seg(gut, crisp(wMid), right, crisp(wMid), rgba(INK.lo, 0.55));
    const tick = Math.min(cw * 0.62, 16);
    for (let j = 0; j < N; j += 1) {
      const col = st.flips[j] ? INK.bad : accent;
      seg(cx(j), wMid, cx(j), wPy(q.w[j]), rgba(INK.mid, 0.8), 1.5);
      ctx.fillStyle = INK.hi;
      ctx.beginPath();
      ctx.arc(cx(j), wPy(q.w[j]), 1.8, 0, 7);
      ctx.fill();
      const ty = wPy(q.ys[j] * q.t);
      lighter(() => seg(cx(j) - tick / 2, ty, cx(j) + tick / 2, ty, rgba(col, 0.28), 5));
      seg(cx(j) - tick / 2, ty, cx(j) + tick / 2, ty, col, 1.5);
    }

    // 2. Residual x - y in grid units. Plain rounding stays inside +-1/2; the code sometimes cannot.
    const rMid = g.rTop + g.rH / 2;
    const rPy = (v) => rMid - clamp(v / 1.25, -1, 1) * (g.rH / 2 - 1);
    const cmp = st.compare !== 'off';
    text(wide ? 'residual x − y, grid units' : 'x − y', gut, g.rLab + 5, INK.lo, 'left');
    ctx.font = font(10);
    const zText = cmp ? `   Z16 ${f3(q.errZ)}` : '';
    if (cmp) text(zText, right, g.rLab + 5, INK.mid, 'right');
    text(`‖x−y‖² A16 ${f3(q.errA)}`, right - ctx.measureText(zText).width, g.rLab + 5, q.flipped.length ? INK.bad : accent, 'right');
    seg(gut, crisp(rMid), right, crisp(rMid), rgba(INK.lo, 0.55));
    ctx.setLineDash([3, 4]);
    seg(gut, crisp(rPy(0.5)), right, crisp(rPy(0.5)), rgba(INK.lo, 0.5));
    seg(gut, crisp(rPy(-0.5)), right, crisp(rPy(-0.5)), rgba(INK.lo, 0.5));
    ctx.setLineDash([]);
    text('+.5', gut - 4, rPy(0.5), INK.lo, 'right');
    text('−.5', gut - 4, rPy(-0.5), INK.lo, 'right');
    const off = cmp ? Math.min(4, cw * 0.2) : 0;
    for (let j = 0; j < N; j += 1) {
      const r = q.x[j] - q.ys[j];
      const far = Math.abs(r) > 0.5;
      const col = st.flips[j] ? INK.bad : accent;
      if (far) lighter(() => seg(cx(j) - off, rMid, cx(j) - off, rPy(r), rgba(col, 0.3), 7));
      seg(cx(j) - off, rMid, cx(j) - off, rPy(r), rgba(col, far ? 1 : 0.7), 3);
      if (cmp) {
        const zr = q.x[j] - q.zy[j];
        seg(cx(j) + off, rMid, cx(j) + off, rPy(zr), rgba(INK.mid, 0.7), 1);
        ctx.strokeStyle = INK.hi;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(cx(j) + off, rPy(zr), 2, 0, 7);
        ctx.stroke();
      }
    }

    // 3. Trellis: 32 partial syndromes (rows) x 16 coordinates. Faint = survivor into each state.
    const bx = (i) => gut + i * cw;
    const sy = (s) => g.tTop + 3 + (s * (g.tH - 6)) / 31;
    text('0', gut - 4, sy(0) + 1, INK.lo, 'right');
    text('16', gut - 4, sy(16), INK.lo, 'right');
    text('31', gut - 4, sy(31) - 1, INK.lo, 'right');
    seg(gut, crisp(sy(15.5)), right, crisp(sy(15.5)), INK.line);
    text(wide ? 'syndrome trellis · 32 states' : 'trellis', gut + 5, sy(28), INK.lo, 'left');
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, g.tTop - 2, gut + sweep * N * cw + 1, g.tH + 4);
    ctx.clip();
    ctx.strokeStyle = rgba(INK.lo, 0.2);
    ctx.lineWidth = 0.7;
    ctx.beginPath();
    for (let i = 0; i < N; i += 1) {
      for (let s = 0; s < 2 * N; s += 1) {
        if (!Number.isFinite(q.dp.reach[i + 1][s])) continue;
        ctx.moveTo(bx(i), sy(q.dp.take[i][s] ? s ^ (i | N) : s));
        ctx.lineTo(bx(i + 1), sy(s));
      }
    }
    ctx.stroke();
    const trace = (states, color, lw) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      states.forEach((s, i) => (i ? ctx.lineTo(bx(i), sy(s)) : ctx.moveTo(bx(i), sy(s))));
      ctx.stroke();
    };
    lighter(() => trace(q.dp.path, rgba(accent, 0.22), 6));
    trace(q.dp.path, accent, 1.6);
    ctx.fillStyle = accent;
    q.dp.path.forEach((s, i) => {
      ctx.beginPath();
      ctx.arc(bx(i), sy(s), 1.9, 0, 7);
      ctx.fill();
    });
    if (q.flipped.length) {
      ctx.setLineDash([4, 3]);
      trace(q.stored, INK.bad, 1.4);
      ctx.setLineDash([]);
      ctx.fillStyle = INK.bad;
      ctx.beginPath();
      ctx.arc(bx(N), sy(syn.state), 2.6, 0, 7);
      ctx.fill();
    }
    ctx.restore();
    if (sweep >= 1) text(String(syn.state), right + 5, clamp(sy(syn.state), g.tTop + 5, g.tTop + g.tH - 5), syn.state ? INK.bad : INK.good, 'left');

    // 4. Stored integers y = 2k + c, and the low bits as cells (dashed outline = parity position).
    text('y', gut - 6, g.yRow + 8 + g.stag / 2, INK.mid, 'right', 11);
    text('k', gut - 6, g.kRow + 8 + g.stag / 2, INK.lo, 'right', 11);
    text('c', gut - 6, g.cRow + 11, accent, 'right', 11);
    for (let j = 0; j < N; j += 1) {
      const dy = j % 2 ? g.stag : 0;
      const bad = !!st.flips[j];
      text(String(q.ys[j]), cx(j), g.yRow + 8 + dy, bad ? INK.bad : INK.hi, 'center', wide ? 12 : 10);
      text(String(q.k[j]), cx(j), g.kRow + 8 + dy, INK.lo, 'center', wide ? 11 : 10);
      const bw = Math.min(cw - 3, 26);
      const x0 = crisp(cx(j) - bw / 2);
      const y0 = crisp(g.cRow + 1);
      const col = bad ? INK.bad : accent;
      if (q.cs[j]) {
        ctx.fillStyle = rgba(col, 0.2);
        ctx.fillRect(x0, y0, bw, 19);
      }
      if (PARITY_POS.includes(j)) ctx.setLineDash([2, 2]);
      ctx.strokeStyle = q.cs[j] || bad ? rgba(col, 0.9) : rgba(INK.lo, 0.5);
      ctx.lineWidth = 1;
      ctx.strokeRect(x0, y0, bw, 19);
      ctx.setLineDash([]);
      text(String(q.cs[j]), cx(j), g.cRow + 11, bad ? INK.bad : q.cs[j] ? INK.hi : INK.lo, 'center', 12);
      text(String(j), cx(j), g.iRow + 7, PARITY_POS.includes(j) ? INK.mid : INK.lo, 'center', 10);
      if (pulse[j] < 1) {
        const p = pulse[j];
        lighter(() => {
          ctx.strokeStyle = rgba(col, 0.8 * (1 - p));
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(cx(j), g.cRow + 11, 9 + 20 * p, 0, 7);
          ctx.stroke();
        });
      }
    }

    // 5. The parity-check matrix: row r covers the columns in MASKS[r]; column j spells j | 16.
    for (let r = 0; r < 5; r += 1) {
      const hy = g.hTop + g.hPitch / 2 + r * g.hPitch;
      const fail = syn.checks[r];
      text(CHECK_NAMES[r], gut - 6, hy, fail ? INK.bad : INK.lo, 'right');
      text(String(fail), right + 5, hy, fail ? INK.bad : INK.good, 'left', 11);
      seg(cx(r ? 1 << (r - 1) : 0), crisp(hy), cx(15), crisp(hy), fail ? rgba(INK.bad, 0.45) : INK.line);
      for (let j = 0; j < N; j += 1) {
        if (!((MASKS[r] >> j) & 1)) continue;
        const on = q.cs[j];
        const col = st.flips[j] ? INK.bad : accent;
        if (on) lighter(() => { ctx.fillStyle = rgba(col, 0.3); ctx.beginPath(); ctx.arc(cx(j), hy, 4.5, 0, 7); ctx.fill(); });
        ctx.fillStyle = on ? col : rgba(INK.lo, 0.6);
        ctx.beginPath();
        ctx.arc(cx(j), hy, on ? 2.3 : 1.4, 0, 7);
        ctx.fill();
      }
    }
  }

  view.onResize = () => {
    place();
    dirty = true;
    if (loop) loop.kick();
  };
  place();
  refresh();
  loop = animate(root, (time, dt) => {
    const still = reducedMotion();
    let moving = !still && !!q.syn.p0;
    if (sweep < 1) {
      sweep = still ? 1 : Math.min(1, sweep + dt / 0.9);
      moving = true;
    }
    for (let j = 0; j < N; j += 1) {
      if (pulse[j] < 1) {
        pulse[j] = still ? 1 : Math.min(1, pulse[j] + dt / 0.5);
        moving = true;
      }
    }
    if (!dirty && !moving) return;
    dirty = false;
    draw(time);
  });
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { dirty = true; loop.kick(); });

  return {
    destroy() {
      loop.stop();
      view.destroy();
      root.textContent = '';
    },
  };
}
