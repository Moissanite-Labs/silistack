// Nibbles to dot product, without unpacking: the fused decode-and-multiply inner loop. Exact.
//
// Followed from the silikernels repository:
//   - cuda/sm86/a16_v2_ampere_kernels.cuh: the 22-bit activation quantiser (scale = amax /
//     2064384, q = round-to-nearest-even(x / scale), q_hi / q_md / q_lo by rounded division) and the
//     three-accumulator GEMV: u = w ^ 0x8888..., three dp4a accumulators against the same weight
//     bytes, total = (ih << 14) + (im << 7) + il - 8 * sum(q), y = float(total) * (w_scale * x_scale).
//   - cpu/avx512/a16_v2_avx512_swar.c: the same quantiser and recombination; XOR with 8 per
//     nibble, AND with 0x0F on u and on u >> 4, then a byte interleave into dot-product operands.
//   - cuda/sm86/aletheion_sm86_ptx_foundry.cu: the 32-bit register form shown here (mask
//     0x0F0F0F0F on w and w >> 4, byte permutes with selectors 0x5140 and 0x7362, dp4a u8 x s8).
//   - cuda/sm86/qwen25_sm86_a16_engine.cu: the plain 8-bit activation path (scale = amax / 127,
//     clamp to +-127, round to nearest even) used for the precision contrast.
// All float steps are evaluated in float32 (Math.fround) as the kernels do; the reference dot
// product is float64. Simplified for one register: the group is 8 activations instead of 32, the
// activations are taken as already rotated by H4/2, and the inline parity check that runs before
// the XOR is left out. Chosen for the demo: the seeded weights, activations and weight scale.

import { accentOf, animate, button, canvas2d, clamp, controls, el, gaussian, hex, INK, mulberry32, readouts, reducedMotion, rgba, sci, segmented, smooth, stage, statusLine } from '../lib/kit.js';

export const BIAS = 0x88888888;
export const MASK = 0x0f0f0f0f;
export const SEL_0123 = 0x5140;
export const SEL_4567 = 0x7362;
export const Q22 = 2064384; // 126 * 2^14
const f32 = Math.fround;

/** Round half to even, as __float2int_rn and lrintf do. */
export function rint(v) {
  const r = Math.round(v);
  return (r - v === 0.5 && r % 2 !== 0 ? r - 1 : r) + 0;
}

/** Eight signed 4-bit weights of a register: nibble k = bits 4k..4k+3, two's complement. */
export const nibbles = (w) => Array.from({ length: 8 }, (_, k) => (((w >>> (4 * k)) & 15) ^ 8) - 8);
export const wordOf = (n) => n.reduce((w, c, k) => (w | ((c & 15) << (4 * k))) >>> 0, 0);
export const biasXor = (w) => (w ^ BIAS) >>> 0;
export const maskSplit = (u) => ({ ue: (u & MASK) >>> 0, uo: ((u >>> 4) & MASK) >>> 0 });

/** PTX prmt.b32: output byte i = byte (sel >> 4i) & 7 of the 8-byte pool [a0..a3, b0..b3]. */
export function prmt(a, b, sel) {
  let out = 0;
  for (let i = 0; i < 4; i += 1) {
    const pick = (sel >>> (4 * i)) & 7;
    out |= (((pick < 4 ? a : b) >>> (8 * (pick & 3))) & 255) << (8 * i);
  }
  return out >>> 0;
}

/** dp4a.u32.s32: acc + sum of four (unsigned byte of a) x (signed byte of b). */
export function dp4a(acc, a, b) {
  let s = acc;
  for (let i = 0; i < 4; i += 1) s += ((a >>> (8 * i)) & 255) * (((b >>> (8 * i)) & 255) << 24 >> 24);
  return s;
}

export const packS8 = (v) => v.reduce((w, c, i) => (w | ((c & 255) << (8 * i))) >>> 0, 0);

/** q = 2^14 hi + 2^7 md + lo, each division rounded half away from zero (the kernels' shifts). */
export function splitLimbs(q) {
  const hi = (q >= 0 ? (q + 8192) >> 14 : -((-q + 8192) >> 14)) + 0;
  const r1 = q - hi * 16384;
  const md = (r1 >= 0 ? (r1 + 64) >> 7 : -((-r1 + 64) >> 7)) + 0;
  return [hi, md, r1 - md * 128];
}

const amaxOf = (x) => x.reduce((m, v) => Math.max(m, Math.abs(v)), 0);

/** 22-bit activations as three int8 limbs. */
export function quant22(x) {
  const amax = amaxOf(x);
  const sc = Math.max(f32(amax / Q22), f32(1e-12));
  const q = x.map((v) => rint(f32(v / sc)));
  const parts = q.map(splitLimbs);
  return {
    amax, sc, q, sumq: q.reduce((a, b) => a + b, 0),
    limbs: [['hi', 16384], ['md', 128], ['lo', 1]].map(([name, radix], i) => ({ name, radix, v: parts.map((p) => p[i]) })),
  };
}

/** Plain int8 activations in [-127, 127]. */
export function quant8(x) {
  const amax = amaxOf(x);
  const sc = amax > 1e-12 ? f32(amax / 127) : f32(1e-12);
  const inv = f32(1 / sc);
  const q = x.map((v) => rint(clamp(f32(v * inv), -127, 127)));
  return { amax, sc, q, sumq: q.reduce((a, b) => a + b, 0), limbs: [{ name: 's8', radix: 1, v: q }] };
}

/** The whole fused path for one register against eight float activations. */
export function fusedDot(word, x, ws, bits = 22) {
  const n = nibbles(word);
  const u = biasXor(word);
  const { ue, uo } = maskSplit(u);
  const quads = [prmt(ue, uo, SEL_0123), prmt(ue, uo, SEL_4567)];
  const act = bits === 8 ? quant8(x) : quant22(x);
  const part = act.limbs.map((limb) => quads.map((quad, h) => dp4a(0, quad, packS8(limb.v.slice(4 * h, 4 * h + 4)))));
  const acc = part.map((p) => p[0] + p[1]);
  const biased = acc.reduce((s, a, i) => s + a * act.limbs[i].radix, 0);
  const total = biased - 8 * act.sumq;
  const signed = n.reduce((s, c, k) => s + c * act.q[k], 0);
  const y = f32(f32(total) * f32(ws * act.sc));
  const ref = n.reduce((s, c, k) => s + ws * c * x[k], 0);
  return { n, u, ue, uo, quads, act, part, acc, biased, total, signed, y, ref, err: Math.abs(y - ref), roundErr: Math.abs(total * ws * act.sc - ref) };
}

/** Nearest IEEE half-float value (normal range), the storage format of the weight scale. */
export function toFp16(v) {
  const e = Math.floor(Math.log2(Math.abs(v)));
  return Math.round(v / 2 ** (e - 10)) * 2 ** (e - 10);
}

/** The demo group: the same weights, activations and scale for every visitor. */
export function sampleGroup(index) {
  const rand = mulberry32(0x51b1e + index * 7919);
  const g = gaussian(rand);
  const n = Array.from({ length: 8 }, () => clamp(rint(g() * 3.3), -8, 7));
  const x = Array.from({ length: 8 }, () => f32(g() * 0.8));
  return { word: wordOf(n), x, ws: toFp16(0.009 + 0.012 * rand()) };
}

const STAGES = ['load', 'xor', 'mask', 'weave', 'limbs', 'dp4a', 'sum'];
const LAST = STAGES.length - 1;
const font = (px, weight = 400) => `${weight} ${px}px "JetBrains Mono", monospace`;
const crisp = (v) => Math.round(v) + 0.5;
const neg = (s) => String(s).replace('-', '−');
const int = (v) => neg(v.toLocaleString('en-US'));
const par = (v) => (v < 0 ? `(${int(v)})` : int(v));
const H1 = (v) => v.toString(16).toUpperCase();
/** Column slot (0 = left = most significant) of element k in the split and woven rows. */
const splitSlot = (k) => (k & 1 ? (7 - k) / 2 : 4 + (6 - k) / 2);
const wovenSlot = (k) => 7 - k;

export default function mount(root) {
  root.textContent = '';
  const accent = accentOf(root);
  const st = { group: 0, word: 0, bits: 22, step: 0, sel: 2 };
  const rev = new Float32Array(STAGES.length);
  const pulse = new Float32Array(8).fill(1);
  let base = sampleGroup(0);
  st.word = base.word;
  let r = null; // current mode
  let other = null; // the other precision, for the contrast
  let hot = -1;
  let event = null;
  let playing = !reducedMotion();
  let hold = 0;
  let dirty = true;
  let loop = null;
  if (!playing) st.step = LAST;

  const top = controls(root, true);
  button(top, { label: 'New word', onClick: () => change(() => { st.group += 1; base = sampleGroup(st.group); st.word = base.word; event = 'new'; }) });
  segmented(top, {
    label: 'Activation precision',
    value: st.bits,
    options: [{ value: 8, label: '8-bit x' }, { value: 22, label: '22-bit x · 3 limbs' }],
    onChange: (v) => change(() => { st.bits = v; event = 'bits'; }),
  });
  button(top, { label: 'Back', title: 'Go back one stage', onClick: () => { playing = false; goto(st.step <= 0 ? LAST : st.step - 1); } });
  const playBtn = button(top, { label: 'Pause', onClick: () => {
    if (playing) playing = false;
    else if (reducedMotion()) goto(LAST);
    else { if (st.step >= LAST) { goto(0); rev.fill(0); } playing = true; hold = 0; }
    syncPlay();
    loop.kick();
  } });
  button(top, { label: 'Step', title: 'Advance one stage', onClick: () => { playing = false; goto(st.step >= LAST ? 0 : st.step + 1); } });

  const stageNode = stage(root);
  const view = canvas2d(stageNode, {
    fill: true,
    label: 'A 32-bit register of eight signed 4-bit weights flowing through XOR with 0x88888888, the 0x0F0F0F0F mask split into two byte registers, the byte interleave into two dot-product operands, the activation limbs, the dp4a accumulators and the exact recombined integer dot product.',
  });
  view.canvas.style.height = '100%';
  const cells = Array.from({ length: 8 }, (_, slot) => {
    const k = 7 - slot;
    const b = el('button', { type: 'button' });
    Object.assign(b.style, { position: 'absolute', background: 'transparent', border: '0', padding: '0', cursor: 'pointer', outlineOffset: '-2px' });
    const bump = (d) => change(() => {
      const n = nibbles(st.word);
      n[k] = ((n[k] + d + 8) & 15) - 8;
      st.word = wordOf(n);
      st.sel = k;
      pulse[k] = 0;
      event = 'edit';
    });
    b.addEventListener('click', () => bump(1));
    b.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowUp' && e.key !== 'ArrowDown') return;
      e.preventDefault();
      bump(e.key === 'ArrowUp' ? 1 : -1);
    });
    const setHot = (v) => () => { hot = v; dirty = true; if (loop) loop.kick(); };
    b.addEventListener('pointerenter', setHot(k));
    b.addEventListener('pointerleave', setHot(-1));
    b.addEventListener('focus', () => { st.sel = k; dirty = true; if (loop) loop.kick(); });
    stageNode.append(b);
    return b;
  });

  const out = readouts(root, [
    { key: 'y', label: 'pipeline y (f32)' },
    { key: 'ref', label: 'reference (f64)' },
    { key: 'e22', label: 'error, 22-bit' },
    { key: 'e8', label: 'error, 8-bit' },
  ]);
  const note = statusLine(root);
  note.node.style.minHeight = '100px'; // four lines at 640px: stepping does not shift the page

  function syncPlay() {
    playBtn.textContent = playing ? 'Pause' : 'Play';
    playBtn.setAttribute('aria-pressed', String(playing));
  }

  function goto(step) {
    st.step = step;
    hold = 0;
    event = null;
    syncPlay();
    refresh();
    loop.kick();
  }

  function geom() {
    const W = view.width;
    const narrow = W < 440;
    const gutL = narrow ? 37 : 40;
    const gutR = narrow ? 46 : 88;
    const cw = (W - gutL - gutR) / 8;
    const stag = cw < 54 ? 11 : 0;
    let yy = 6;
    const row = (h, gap = 0) => { const at = yy; yy += h + gap; return at; };
    const g = { W, narrow, gutL, gutR, cw, stag, cellH: 27, byteH: 21, limbH: 15, braidH: 19 };
    g.hdr = row(12);
    g.w = row(g.cellH, 1);
    g.n = row(13);
    g.xor = row(13);
    g.u = row(g.cellH, 1);
    g.ud = row(14);
    g.b1 = row(g.braidH);
    g.sp = row(g.byteH);
    g.b2 = row(g.braidH);
    g.qd = row(g.byteH, 6);
    g.x = row(18, 1);
    g.err = row(14, 2);
    g.q = row(13 + stag, 2);
    g.limb = row(3 * g.limbH, 7);
    g.t1 = row(15);
    g.t2 = row(15, 4);
    g.H = yy;
    g.sx = (slot) => gutL + (slot + 0.5) * cw;
    return g;
  }

  function place() {
    const g = geom();
    stageNode.style.height = `${g.H + 2}px`;
    cells.forEach((b, slot) => Object.assign(b.style, { left: `${g.gutL + slot * g.cw}px`, top: `${g.w}px`, width: `${g.cw}px`, height: `${g.xor - g.w}px` }));
  }

  function explain() {
    const k = st.sel;
    const a = r.act;
    const wide22 = st.bits === 22;
    const pair = `Error here: <span class="acc">${sci(wide22 ? r.err : other.err)}</span> at 22 bits, <b>${sci(wide22 ? other.err : r.err)}</b> at 8.`;
    if (event === 'bits') return `${wide22 ? 'Three int8 limbs carry each 22-bit activation through the byte multiplier.' : 'One int8 per activation, 127 levels each side of zero.'} ${pair} SiliGemma (Gemma 4 E2B) reports 0.4319 max logit error from 8-bit activations over 35 synthetic layers; with the split, 2.74e-5 on one layer.`;
    if (event === 'edit') return `Weight n${k} is now <b>${neg(r.n[k])}</b>: stored nibble 0x${H1(r.n[k] & 15)}, biased u = ${r.u >>> (4 * k) & 15}. One step of a weight moves the integer dot by exactly q${k} = ${int(a.q[k])}; pipeline and signed reference both read <span class="ok">${int(r.total)}</span>.`;
    if (event === 'new') return `New register <b>w = ${hex(st.word, 8)}</b>, new activations, weight scale ${base.ws.toPrecision(5)} (a half-float). Integer dot <span class="ok">${int(r.total)}</span> both ways; output error ${sci(r.err)}.`;
    switch (st.step) {
      case 0: return `One 32-bit register, <b>w = ${hex(st.word, 8)}</b>: eight signed 4-bit weights, two's-complement nibbles from −8 to 7. Nothing is unpacked to memory on the way to the dot product. Click a nibble to add one; arrow keys step it.`;
      case 1: return `XOR with 0x88888888 flips bit 3 of every nibble, which adds 8: <b>u = n + 8</b>, 0 to 15. The byte multiplier wants an unsigned operand; the extra 8 per weight is paid back in the last stage.`;
      case 2: return `AND with 0x0F0F0F0F keeps one nibble per byte. Even elements come from u: <b>ue = ${hex(r.ue, 8)}</b>. Odd elements come from u >> 4: <b>uo = ${hex(r.uo, 8)}</b>. Every weight is now a clean unsigned byte.`;
      case 3: return `Two byte permutes (selectors 0x5140, 0x7362) weave ue and uo back into element order: <b>u0123</b> and <b>u4567</b>, four bytes per dp4a. The GPU kernel fuses XOR and mask: 1 shift, 2 logic ops, 2 permutes per 8 weights.`;
      case 4: return wide22
        ? `Once per activation group: scale = max|x| / 2,064,384 (126·2^14), q = round(x / scale) = 16384·hi + 128·md + lo, each limb rounded half away from zero to fit an int8. x${k} = ${neg(base.x[k].toFixed(4))} → q = ${int(a.q[k])} = ${par(a.limbs[0].v[k])}·16384 + ${par(a.limbs[1].v[k])}·128 + ${par(a.limbs[2].v[k])}.`
        : `Plain 8-bit activations: scale = max|x| / 127, q = round(x / scale), one int8 from −127 to 127. x${k} = ${neg(base.x[k].toFixed(4))} → q = ${neg(a.q[k])}. The err row is what that rounding threw away, up to half a step each.`;
      case 5: return `Each dp4a adds four u8 × s8 products to a 32-bit accumulator: u0123, then u4567. ${wide22 ? `ih = ${int(r.acc[0])}, im = ${int(r.acc[1])}, il = ${int(r.acc[2])} reuse the same weight bytes` : `I = Σ u·q = ${int(r.acc[0])}`}. AVX-512 VNNI does the same per lane; the older pairwise multiply-add saturates at 16 bits but is exact for u ≤ 128 (here u ≤ 15).`;
      default: return `${wide22 ? `${par(r.acc[0])}·16384 + ${par(r.acc[1])}·128 + ${par(r.acc[2])}` : par(r.acc[0])} − 8·${par(a.sumq)} = <span class="ok">${int(r.total)}</span>: <span class="ok">exactly</span> Σ n·q, since 8·Σq is what the XOR added. Times weight scale × activation scale: y = ${neg(r.y.toPrecision(8))}. The gap to float64 is the rounding of x to q (${sci(r.roundErr)}) plus float32's last bit.`;
    }
  }

  function refresh() {
    r = fusedDot(st.word, base.x, base.ws, st.bits);
    other = fusedDot(st.word, base.x, base.ws, st.bits === 22 ? 8 : 22);
    const [r22, r8] = st.bits === 22 ? [r, other] : [other, r];
    out.set('y', neg(r.y.toPrecision(8)), 'acc');
    out.set('ref', neg(r.ref.toPrecision(9)));
    out.set('e22', sci(r22.err), st.bits === 22 ? 'acc' : '');
    out.set('e8', sci(r8.err), st.bits === 8 ? 'acc' : '');
    cells.forEach((b, slot) => {
      const k = 7 - slot;
      b.setAttribute('aria-label', `Weight n${k}: stored nibble 0x${H1(r.n[k] & 15)}, signed value ${r.n[k]}. Press to add one; up and down arrows change it.`);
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
    const { W, gutL, cw, narrow } = g;
    const right = gutL + 8 * cw;
    const focus = hot >= 0 ? hot : st.sel;
    const A = (s) => 0.12 + 0.88 * smooth(rev[s]);
    const text = (s, x, y, color, align = 'center', px = 10, weight = 400) => {
      ctx.font = font(px, weight);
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
    /** A register: one rounded box spanning slots s0..s1 with a divider between cells. */
    const register = (s0, s1, y, h, color, glow = 0) => {
      const x0 = crisp(gutL + s0 * cw + 1);
      const x1 = crisp(gutL + (s1 + 1) * cw - 2);
      ctx.fillStyle = rgba(INK.bg, 0.55);
      ctx.beginPath();
      ctx.roundRect(x0, crisp(y), x1 - x0, h, 4);
      ctx.fill();
      if (glow > 0) lighter(() => { ctx.strokeStyle = rgba(accent, 0.3 * glow); ctx.lineWidth = 5; ctx.stroke(); });
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.stroke();
      for (let s = s0 + 1; s <= s1; s += 1) seg(crisp(gutL + s * cw), y + 3, crisp(gutL + s * cw), y + h - 2, INK.line);
    };
    const bitStrip = (v, cx, y, flipped) => {
      const sq = 3.5;
      const pitch = 5;
      for (let b = 3; b >= 0; b -= 1) {
        const on = (v >> b) & 1;
        const x = cx - 2 * pitch + (3 - b) * pitch + 0.75;
        const mark = b === 3 && flipped;
        ctx.fillStyle = on ? (mark ? accent : b === 3 ? INK.hi : INK.lo) : rgba(mark ? accent : INK.lo, mark ? 0.35 : 0.22);
        ctx.fillRect(x, y, sq, sq);
        if (mark && on) lighter(() => { ctx.fillStyle = rgba(accent, 0.5); ctx.fillRect(x - 1.5, y - 1.5, sq + 3, sq + 3); });
      }
    };
    /** Element k's path from one row to the next, drawn up to fraction p. */
    const strand = (x1, y1, x2, y2, p, color, lw) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      const steps = 14;
      for (let i = 1; i <= steps; i += 1) {
        const t = (i / steps) * p;
        const e = smooth(t);
        ctx.lineTo(x1 + (x2 - x1) * e, y1 + (y2 - y1) * t);
      }
      ctx.stroke();
    };
    const braid = (yTop, from, to, p) => {
      for (const pass of [0, 1]) {
        for (let k = 0; k < 8; k += 1) {
          const isHot = k === focus;
          if ((pass === 1) !== isHot) continue;
          const col = k & 1 ? INK.mid : accent;
          const x1 = g.sx(from(k));
          const x2 = g.sx(to(k));
          if (isHot) lighter(() => strand(x1, yTop + 3, x2, yTop + g.braidH - 2, p, rgba(col, 0.22), 4));
          strand(x1, yTop + 3, x2, yTop + g.braidH - 2, p, rgba(col, isHot ? 1 : 0.5), isHot ? 1.6 : 1);
        }
      }
    };

    ctx.clearRect(0, 0, W, view.height);
    ctx.textBaseline = 'middle';
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // Stage counter, top left: which of the seven stages is lit.
    text(`${st.step + 1}/${STAGES.length}`, 4, g.hdr + 6, accent, 'left', 10, 500);

    // The traced element: a faint band down its column in the register rows and the activation rows.
    ctx.fillStyle = rgba(INK.hi, 0.045);
    ctx.fillRect(gutL + wovenSlot(focus) * cw, g.hdr, cw, g.ud + 14 - g.hdr);
    ctx.fillRect(gutL + wovenSlot(focus) * cw, g.qd - 2, cw, g.limb + 3 * g.limbH - g.qd + 4);

    // 0. The stored register: hex nibble, its four bits, the signed weight it encodes.
    ctx.globalAlpha = A(0);
    register(0, 7, g.w, g.cellH, rgba(INK.lo, 0.7));
    text('w', gutL - 7, g.w + g.cellH / 2 + 2, INK.mid, 'right', 11);
    text('n', gutL - 7, g.n + 7, INK.lo, 'right', 11);
    if (!narrow) text(hex(st.word, 8), right + 8, g.w + g.cellH / 2 + 2, INK.mid, 'left', 11);
    text(narrow ? 'bit 0' : '← bit 0', right + 8, g.hdr + 6, INK.lo, 'left');
    for (let k = 0; k < 8; k += 1) {
      const cx = g.sx(wovenSlot(k));
      const nib = r.n[k] & 15;
      text(`n${k}`, cx, g.hdr + 6, k === focus ? INK.hi : INK.lo);
      bitStrip(nib, cx, g.w + 4, false);
      text(H1(nib), cx, g.w + 17.5, INK.hi, 'center', 13, 500);
      text(neg(r.n[k]), cx, g.n + 7, k === focus ? INK.hi : INK.mid, 'center', 11);
      if (pulse[k] < 1) {
        const p = pulse[k];
        lighter(() => {
          ctx.strokeStyle = rgba(accent, 0.8 * (1 - p));
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(cx, g.w + g.cellH / 2, 8 + 18 * p, 0, 7);
          ctx.stroke();
        });
      }
    }

    // 1. XOR 0x88888888: one 8 per nibble flips bit 3, so u = n + 8.
    ctx.globalAlpha = A(1);
    for (let k = 0; k < 8; k += 1) {
      const cx = g.sx(wovenSlot(k));
      const cy = g.xor + 6.5;
      ctx.strokeStyle = st.step === 1 ? accent : INK.lo;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(cx - 5, cy, 3.6, 0, 7);
      ctx.moveTo(cx - 8.6, cy);
      ctx.lineTo(cx - 1.4, cy);
      ctx.moveTo(cx - 5, cy - 3.6);
      ctx.lineTo(cx - 5, cy + 3.6);
      ctx.stroke();
      text('8', cx + 4, cy + 0.5, st.step === 1 ? accent : INK.lo, 'center', 10);
    }
    text(narrow ? 'xor' : '^ 0x88888888', right + 8, g.xor + 7, INK.lo, 'left');
    register(0, 7, g.u, g.cellH, rgba(accent, 0.75), st.step === 1 ? rev[1] : 0);
    text('u', gutL - 7, g.u + g.cellH / 2 + 2, accent, 'right', 11);
    text('n+8', gutL - 7, g.ud + 7, INK.lo, 'right');
    if (!narrow) text(hex(r.u, 8), right + 8, g.u + g.cellH / 2 + 2, accent, 'left', 11);
    for (let k = 0; k < 8; k += 1) {
      const cx = g.sx(wovenSlot(k));
      const un = (r.u >>> (4 * k)) & 15;
      bitStrip(un, cx, g.u + 4, true);
      text(H1(un), cx, g.u + 17.5, INK.hi, 'center', 13, 500);
      text(String(un), cx, g.ud + 7, k === focus ? accent : INK.mid, 'center', 11);
    }

    // 2. AND 0x0F0F0F0F on u and on u >> 4: odd elements to uo, even elements to ue, one byte each.
    ctx.globalAlpha = A(2);
    braid(g.b1, wovenSlot, splitSlot, smooth(rev[2]));
    const byteCell = (k, slot, y, asHex) => {
      const un = (r.u >>> (4 * k)) & 15;
      const cx = g.sx(slot);
      const col = k === focus ? (k & 1 ? INK.hi : accent) : INK.hi;
      if (asHex) {
        text('0', cx - 4, y + g.byteH / 2 + 1, INK.lo, 'center', 12);
        text(H1(un), cx + 4, y + g.byteH / 2 + 1, col, 'center', 12, 500);
      } else text(String(un), cx, y + g.byteH / 2 + 1, col, 'center', 12, 500);
      if (k === focus) seg(cx - 7, y + g.byteH - 2.5, cx + 7, y + g.byteH - 2.5, k & 1 ? INK.mid : accent, 1.5);
    };
    register(0, 3, g.sp, g.byteH, rgba(INK.mid, 0.6), st.step === 2 ? rev[2] * 0.6 : 0);
    register(4, 7, g.sp, g.byteH, rgba(accent, 0.75), st.step === 2 ? rev[2] : 0);
    for (let k = 0; k < 8; k += 1) byteCell(k, splitSlot(k), g.sp, true);
    text('uo', gutL - 7, g.sp + g.byteH / 2 + 1, INK.mid, 'right', 11);
    text('ue', right + 8, g.sp + g.byteH / 2 + 1, accent, 'left', 11);
    text(narrow ? 'and' : '& 0x0F0F0F0F', right + 8, g.b1 + g.braidH / 2, INK.lo, 'left');

    // 3. Two byte permutes interleave the registers back into element order.
    ctx.globalAlpha = A(3);
    braid(g.b2, splitSlot, wovenSlot, smooth(rev[3]));
    const sweep = st.step === 5 && rev[5] < 1 ? (rev[5] < 0.5 ? 0 : 1) : -1; // which operand dp4a is reading
    const lit = (h) => (st.step === 3 ? rev[3] : sweep === h ? 1 : 0);
    register(0, 3, g.qd, g.byteH, rgba(accent, 0.75), lit(1));
    register(4, 7, g.qd, g.byteH, rgba(accent, 0.75), lit(0));
    for (let k = 0; k < 8; k += 1) byteCell(k, wovenSlot(k), g.qd, false);
    text('u4567', gutL - 5, g.qd + g.byteH / 2 + 1, accent, 'right');
    text('u0123', right + 7, g.qd + g.byteH / 2 + 1, accent, 'left', narrow ? 10 : 11);
    text(narrow ? 'prmt' : 'prmt × 2', right + 8, g.b2 + g.braidH / 2, INK.lo, 'left');

    // 4. Activation side: x, its rounding error in 8-bit steps, the integer q and its int8 limbs.
    ctx.globalAlpha = A(4);
    const a = r.act;
    const xMid = g.x + 9;
    const eMid = g.err + 7;
    const step8 = a.amax / 127 || 1;
    const bw = Math.min(cw * 0.3, 12);
    text('x', gutL - 7, xMid, INK.mid, 'right', 11);
    text('err', gutL - 5, eMid, INK.lo, 'right');
    text('q', gutL - 7, g.q + 7, INK.mid, 'right', 11);
    text(narrow ? `±${a.amax.toFixed(2)}` : `max ${a.amax.toFixed(4)}`, right + 8, xMid, INK.lo, 'left');
    text(narrow ? '±½/127' : '±½ · max/127', right + 8, eMid, INK.lo, 'left');
    seg(gutL, crisp(xMid), right, crisp(xMid), rgba(INK.lo, 0.5));
    seg(gutL, crisp(eMid), right, crisp(eMid), rgba(INK.lo, 0.4));
    ctx.setLineDash([2, 4]);
    seg(gutL, crisp(eMid - 6), right, crisp(eMid - 6), rgba(INK.lo, 0.4));
    seg(gutL, crisp(eMid + 6), right, crisp(eMid + 6), rgba(INK.lo, 0.4));
    ctx.setLineDash([]);
    for (let k = 0; k < 8; k += 1) {
      const cx = g.sx(wovenSlot(k));
      const xr = base.x[k] / (a.amax || 1);
      ctx.fillStyle = rgba(k === focus ? INK.hi : INK.mid, 0.85);
      ctx.fillRect(cx - bw / 2, xMid, bw, -xr * 8);
      const e = (a.sc * a.q[k] - base.x[k]) / step8; // in 8-bit steps: within +-1/2 for int8
      const eh = clamp(e, -0.5, 0.5) * 12;
      if (Math.abs(eh) > 0.4) {
        lighter(() => { ctx.fillStyle = rgba(accent, 0.25); ctx.fillRect(cx - bw / 2 - 2, eMid, bw + 4, -eh); });
        ctx.fillStyle = accent;
        ctx.fillRect(cx - bw / 2, eMid, bw, -eh);
      } else seg(cx - bw / 2, eMid, cx + bw / 2, eMid, accent, 1.5);
      // Narrow panels stagger q over two lines (leftmost slot low, clear of the row label) and
      // abbreviate 22-bit q to thousands; the exact value is in the status line and the limbs.
      const dy = g.stag && wovenSlot(k) % 2 === 0 ? g.stag : 0;
      const qs = g.stag && Math.abs(a.q[k]) >= 10000 ? `${neg(Math.round(a.q[k] / 1000))}k` : neg(a.q[k]);
      text(qs, cx, g.q + 7 + dy, k === focus ? INK.hi : INK.mid, 'center', narrow ? 10 : 11);
    }
    a.limbs.forEach((limb, i) => {
      const y = g.limb + i * g.limbH;
      const yMid = y + g.limbH / 2 + 0.5;
      const top = limb.radix === 16384 ? 126 : limb.radix === 1 && a.limbs.length === 1 ? 127 : 64;
      for (const h of [0, 1]) register(h ? 0 : 4, h ? 3 : 7, y + 1, g.limbH - 2, rgba(INK.lo, 0.55), sweep === h ? 1 : 0);
      text(limb.name, gutL - 5, yMid, INK.mid, 'right');
      for (let k = 0; k < 8; k += 1) {
        const v = limb.v[k];
        const cx = g.sx(wovenSlot(k));
        ctx.fillStyle = rgba(accent, 0.24 * Math.abs(v) / top);
        ctx.fillRect(cx - cw / 2 + 3, y + 3, cw - 6, g.limbH - 6);
        text(neg(v), cx, yMid, v === 0 ? INK.lo : k === focus ? INK.hi : INK.mid, 'center', 10);
      }
    });
    if (a.limbs.length === 1) {
      const y = g.limb + g.limbH + 2;
      ctx.setLineDash([2, 3]);
      ctx.strokeStyle = rgba(INK.lo, 0.35);
      ctx.strokeRect(crisp(gutL + 1), crisp(y), 8 * cw - 3, 2 * g.limbH - 4);
      ctx.setLineDash([]);
      text(narrow ? 'one int8 each: 7 bits and a sign' : 'one int8 per activation: 7 bits and a sign, nothing below', (gutL + right) / 2, y + g.limbH - 1.5, INK.lo);
    }

    // 5. dp4a: each accumulator takes u0123 with limbs 0..3, then u4567 with limbs 4..7.
    ctx.globalAlpha = A(5);
    text(narrow ? 'Σ u·q' : 'dp4a Σ u·q', right + 8, g.q + 7 + g.stag, st.step === 5 ? accent : INK.lo, 'left');
    const names = a.limbs.length === 3 ? ['ih', 'im', 'il'] : ['I'];
    a.limbs.forEach((limb, i) => {
      const yMid = g.limb + i * g.limbH + g.limbH / 2 + 0.5;
      const p = st.step === 5 ? rev[5] : 1;
      const shown = p < 0.2 ? 0 : p < 0.7 ? r.part[i][0] : r.acc[i];
      text(narrow ? neg(shown) : `${names[i]} ${neg(shown)}`, right + 8, yMid, accent, 'left', narrow ? 10 : 11);
    });

    // 6. Recombine and compare with the signed dot product, integer for integer.
    ctx.globalAlpha = A(6);
    const numX = W - 24;
    const px = narrow ? 10 : 11;
    const same = r.total === r.signed;
    const lineOf = (label, value, y, labelCol, valueCol) => {
      text(label, 10, y, labelCol, 'left', px);
      const x0 = 10 + ctx.measureText(label).width + 8;
      text(value, numX, y, valueCol, 'right', px + 1, 500);
      const x1 = numX - ctx.measureText(value).width - 8;
      ctx.setLineDash([1, 4]);
      if (x1 > x0) seg(x0, crisp(y), x1, crisp(y), rgba(INK.lo, 0.6));
      ctx.setLineDash([]);
    };
    lineOf(a.limbs.length === 3 ? (narrow ? 'ih·16384 + im·128 + il − 8Σq' : 'ih·16384 + im·128 + il − 8·Σq') : 'I − 8·Σq', int(r.total), g.t1 + 8, INK.mid, INK.hi);
    lineOf(narrow ? 'signed reference Σ n·q' : 'signed reference, Σ n·q', int(r.signed), g.t2 + 8, INK.lo, same ? INK.good : INK.bad);
    const tick = same ? INK.good : INK.bad;
    if (same) {
      lighter(() => { ctx.strokeStyle = rgba(INK.good, 0.3); ctx.lineWidth = 5; ctx.beginPath(); ctx.moveTo(numX + 6, g.t2 + 8); ctx.lineTo(numX + 9, g.t2 + 11); ctx.lineTo(numX + 15, g.t2 + 3); ctx.stroke(); });
      ctx.strokeStyle = tick;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(numX + 6, g.t2 + 8);
      ctx.lineTo(numX + 9, g.t2 + 11);
      ctx.lineTo(numX + 15, g.t2 + 3);
      ctx.stroke();
    } else text('≠', numX + 10, g.t2 + 8, tick, 'center', 12);
    ctx.globalAlpha = 1;
  }

  view.onResize = () => {
    place();
    dirty = true;
    if (loop) loop.kick();
  };
  place();
  refresh();
  syncPlay();
  loop = animate(root, (time, dt) => {
    const still = reducedMotion();
    let moving = false;
    for (let s = 0; s < rev.length; s += 1) {
      const target = s <= st.step ? 1 : 0;
      if (rev[s] === target) continue;
      const rate = target ? (s === 5 ? 1 / 1.5 : 1 / 0.7) : 4;
      rev[s] = still ? target : clamp(rev[s] + (target ? dt : -dt) * rate, 0, 1);
      moving = true;
    }
    if (playing && still) { playing = false; syncPlay(); }
    if (playing) {
      moving = true;
      if (rev[st.step] >= 1) hold += dt;
      if (hold > 0.85) {
        if (st.step < LAST) goto(st.step + 1);
        else { playing = false; syncPlay(); }
      }
    }
    for (let k = 0; k < 8; k += 1) {
      if (pulse[k] < 1) {
        pulse[k] = still ? 1 : Math.min(1, pulse[k] + dt / 0.5);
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
