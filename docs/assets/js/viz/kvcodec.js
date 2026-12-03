// Flatten, quantize, pack: one 128-dimensional key/value head vector through the KV-cache codec.
// Follows siliqwen (siliqwen/v3_kv.py, kernels/siliqwen3_arena.hpp):
//   M = (1/sqrt(128)) (H8 (x) I16) diag(s) (I8 (x) G16) diag(d)
// with H8 the Sylvester matrix, G16 the Sloane-library Hadamard matrix Had.16.3 given by its 16
// row sign masks (copied from siliqwen/v2_u1.py), and d, s seeded +-1 diagonals; then a per-vector
// scale as the CUDA kernel computes it (kernels/siliqwen3_kernels_sm86.cu, quantize_pack_3b_128_dev:
// RMS start, two least-squares refits s = sum(y c)/sum(c c); the Python reference path in v3_kv.py
// uses max|y|/2.1519927 instead) and the fixed 3-bit Lloyd-Max levels for a unit Gaussian, chosen by
// the kernel's midpoint thresholds (quant3_index_dev, z >= t); 48 bytes of codes + 1 scale byte =
// 49 bytes = 49/16 bits per number.
// Differences from the engine, stated on screen: the sign diagonals come from this page's seeded
// generator (not the repo's splitmix64 seeds), the scale is kept in float64 (the engine stores it
// as one FP8 byte), and the vectors are synthetic.

import { INK, accentOf, animate, canvas2d, controls, gaussian, mulberry32, readouts, rgba, segmented, button, stage, statusLine } from '../lib/kit.js';

export const D = 128;
export const HAD163_ROW_NEG_MASKS = [0x0000, 0xaaaa, 0xcccc, 0x6666, 0xf0f0, 0x5a5a, 0x3c3c, 0x9696, 0xff00, 0x17e8, 0x8b74, 0x639c, 0x2dd2, 0xc53a, 0x59a6, 0xb14e];
export const G16 = HAD163_ROW_NEG_MASKS.map((mask) => Array.from({ length: 16 }, (_, c) => ((mask >> c) & 1 ? -1 : 1)));
export const LEVELS = [-2.1519927, -1.3439093, -0.7560053, -0.2450942, 0.2450942, 0.7560053, 1.3439093, 2.1519927];
const h8 = (i, j) => {
  let v = i & j;
  let p = 0;
  while (v) {
    p ^= v & 1;
    v >>= 1;
  }
  return p ? -1 : 1;
};

export function makeSigns(seed) {
  const r = mulberry32(seed);
  return { d: Array.from({ length: D }, () => (r() < 0.5 ? -1 : 1)), s: Array.from({ length: D }, () => (r() < 0.5 ? -1 : 1)) };
}

/** y = M x */
export function rotate(x, signs) {
  const a = new Float64Array(D);
  for (let b = 0; b < 8; b += 1) {
    for (let r = 0; r < 16; r += 1) {
      let acc = 0;
      for (let c = 0; c < 16; c += 1) acc += G16[r][c] * signs.d[b * 16 + c] * x[b * 16 + c];
      a[b * 16 + r] = acc * signs.s[b * 16 + r];
    }
  }
  const y = new Float64Array(D);
  const k = 1 / Math.sqrt(D);
  for (let b = 0; b < 8; b += 1) for (let j = 0; j < 16; j += 1) {
    let acc = 0;
    for (let b2 = 0; b2 < 8; b2 += 1) acc += h8(b, b2) * a[b2 * 16 + j];
    y[b * 16 + j] = acc * k;
  }
  return y;
}

/** x = M^T y */
export function unrotate(y, signs) {
  const a = new Float64Array(D);
  const k = 1 / Math.sqrt(D);
  for (let b = 0; b < 8; b += 1) for (let j = 0; j < 16; j += 1) {
    let acc = 0;
    for (let b2 = 0; b2 < 8; b2 += 1) acc += h8(b2, b) * y[b2 * 16 + j];
    a[b * 16 + j] = acc * k * signs.s[b * 16 + j];
  }
  const x = new Float64Array(D);
  for (let b = 0; b < 8; b += 1) for (let c = 0; c < 16; c += 1) {
    let acc = 0;
    for (let r = 0; r < 16; r += 1) acc += G16[r][c] * a[b * 16 + r];
    x[b * 16 + c] = acc * signs.d[b * 16 + c];
  }
  return x;
}

// Midpoints between adjacent levels, compared with >= exactly as quant3_index_dev does (z = 0 -> code 4).
const THRESH = LEVELS.slice(1).map((v, i) => 0.5 * (LEVELS[i] + v));
const nearest = (v) => {
  let k = 0;
  for (const t of THRESH) if (v >= t) k += 1;
  return k;
};

/** Per-vector scale (RMS start, two least-squares refits) and 3-bit codes. Returns { scale, codes, deq }. */
export function quantize(y) {
  let scale = Math.sqrt(y.reduce((a, v) => a + v * v, 0) / y.length) || 1;
  let codes = Array.from(y, (v) => nearest(v / scale));
  for (let pass = 0; pass < 2; pass += 1) {
    let num = 0;
    let den = 0;
    y.forEach((v, i) => {
      num += v * LEVELS[codes[i]];
      den += LEVELS[codes[i]] * LEVELS[codes[i]];
    });
    if (den > 0 && num > 0) scale = num / den;
    codes = Array.from(y, (v) => nearest(v / scale));
  }
  return { scale, codes, deq: Float64Array.from(codes, (c) => LEVELS[c] * scale) };
}

export const crest = (v) => {
  const rms = Math.sqrt(v.reduce((a, x) => a + x * x, 0) / v.length) || 1;
  return Math.max(...Array.from(v, Math.abs)) / rms;
};
export const snrDb = (x, xr) => {
  let sig = 0;
  let err = 0;
  for (let i = 0; i < x.length; i += 1) {
    sig += x[i] * x[i];
    err += (x[i] - xr[i]) * (x[i] - xr[i]);
  }
  return 10 * Math.log10(sig / (err || 1e-300));
};

export function makeInput(kind, seed) {
  const g = gaussian(mulberry32(seed));
  const x = new Float64Array(D);
  if (kind === 'gaussian') for (let i = 0; i < D; i += 1) x[i] = g();
  else if (kind === 'spiky') {
    for (let i = 0; i < D; i += 1) x[i] = 0.25 * g();
    const r = mulberry32(seed ^ 0x9e37);
    for (let k = 0; k < 3; k += 1) x[Math.floor(r() * D)] = (k % 2 ? -1 : 1) * (9 - 2.5 * k);
  } else for (let i = 0; i < D; i += 1) x[i] = 1.6 * Math.sin(i * 0.37) + (i % 16 === 3 ? 4 : 0) + 0.3 * g();
  return x;
}

export default function mount(root) {
  const accent = accentOf(root);
  const signs = makeSigns(2191);
  let kind = 'spiky';
  let seed = 7;
  let state = null;

  const top = controls(root, true);
  segmented(top, {
    label: 'Input vector',
    options: [
      { value: 'spiky', label: 'spiky' },
      { value: 'gaussian', label: 'gaussian' },
      { value: 'structured', label: 'structured' },
    ],
    value: kind,
    onChange: (v) => {
      kind = v;
      compute();
    },
  });
  button(top, { label: 'New vector', onClick: () => { seed += 1; compute(); } });
  const st = stage(root);
  const view = canvas2d(st, {
    aspect: 0.58,
    minHeight: 280,
    maxHeight: 380,
    label:
      'Four rows of 128 bars. Row one: the input vector. Row two: the vector after the orthogonal rotation, flattened. Row three: the 3-bit code of each rotated coordinate as a coloured strip. Row four: the reconstruction after dequantising and rotating back, drawn over the input, with the reconstruction obtained without the rotation shown in amber.',
  });
  const out = readouts(root, [
    { key: 'crest', label: 'crest factor in → rotated' },
    { key: 'snr', label: 'SNR with rotation' },
    { key: 'raw', label: 'SNR without' },
    { key: 'size', label: 'stored' },
  ]);
  const status = statusLine(root);

  function compute() {
    const x = makeInput(kind, seed);
    const y = rotate(x, signs);
    const q = quantize(y);
    const xr = unrotate(q.deq, signs);
    const q0 = quantize(x);
    state = { x, y, q, xr, raw: q0.deq, crestIn: crest(x), crestRot: crest(y), snr: snrDb(x, xr), snrRaw: snrDb(x, q0.deq), roundTrip: snrDb(x, unrotate(y, signs)) };
    out.set('crest', `${state.crestIn.toFixed(2)} → ${state.crestRot.toFixed(2)}`, 'acc');
    out.set('snr', `${state.snr.toFixed(1)} dB`, 'ok');
    out.set('raw', `${state.snrRaw.toFixed(1)} dB`, 'warn');
    out.set('size', '49 B · 3.0625 bits');
    const gain = state.snr - state.snrRaw;
    status.set(
      `Every entry of the rotation has magnitude 1/√128, so each output coordinate is an equal-weight signed sum of all 128 inputs: the peak-to-RMS ratio ${state.crestRot < state.crestIn ? 'falls' : 'goes'} from <span class="acc">${state.crestIn.toFixed(2)}</span> to <span class="acc">${state.crestRot.toFixed(2)}</span>, about what a Gaussian vector shows, so eight Gaussian levels fit. ` +
        (gain > 1
          ? `Rotating first is worth <span class="ok">${gain.toFixed(1)} dB</span> on this vector. `
          : `On an already Gaussian vector the rotation changes little (${gain >= 0 ? '+' : ''}${gain.toFixed(1)} dB). `) +
        `256 bytes of BF16 become 49: 48 bytes of 3-bit codes and one scale byte, 256/49 = 5.22× smaller. Codec arithmetic on a synthetic vector, not model activations; sign diagonals are this page’s, and the scale is not rounded to its storage byte.`,
    );
    loop.kick();
  }

  function draw() {
    if (!state) return;
    const { ctx, width: w, height: h } = view;
    ctx.clearRect(0, 0, w, h);
    const padL = 8;
    const padR = 8;
    const bw = (w - padL - padR) / D;
    const rows = [0.25, 0.25, 0.1, 0.4];
    const gap = 16;
    const usable = h - gap * 4 - 6;
    let y0 = gap;
    ctx.font = '10px "JetBrains Mono", monospace';
    const bars = (vals, top, height, colour, alpha, maxAbs) => {
      const mid = top + height / 2;
      ctx.fillStyle = INK.line;
      ctx.fillRect(padL, mid, w - padL - padR, 1);
      ctx.fillStyle = rgba(colour, alpha);
      for (let i = 0; i < D; i += 1) {
        const v = (vals[i] / maxAbs) * (height / 2 - 1);
        ctx.fillRect(padL + i * bw + 0.5, v >= 0 ? mid - v : mid, Math.max(1, bw - 1), Math.abs(v));
      }
    };
    const label = (text, top, colour = INK.lo) => {
      ctx.fillStyle = colour;
      ctx.textAlign = 'left';
      ctx.fillText(text, padL, top - 4);
    };
    const maxIn = Math.max(...Array.from(state.x, Math.abs));
    // 1 input
    let hh = usable * rows[0];
    label('input x · 128 values', y0);
    bars(state.x, y0, hh, '#e9eef8', 0.8, maxIn);
    y0 += hh + gap;
    // 2 rotated
    hh = usable * rows[1];
    label('rotated y = M x · same energy, peaks spread out', y0, accent);
    bars(state.y, y0, hh, accent, 0.9, Math.max(maxIn * 0.5, ...Array.from(state.y, Math.abs)));
    // level guides
    ctx.strokeStyle = rgba(accent, 0.22);
    const ymax = Math.max(maxIn * 0.5, ...Array.from(state.y, Math.abs));
    for (const lv of LEVELS) {
      const yy = y0 + hh / 2 - ((lv * state.q.scale) / ymax) * (hh / 2 - 1);
      if (yy < y0 || yy > y0 + hh) continue;
      ctx.beginPath();
      ctx.moveTo(padL, yy);
      ctx.lineTo(w - padR, yy);
      ctx.stroke();
    }
    y0 += hh + gap;
    // 3 codes
    hh = usable * rows[2];
    label('3-bit codes · 48 bytes + 1 scale byte', y0);
    for (let i = 0; i < D; i += 1) {
      const c = state.q.codes[i];
      ctx.fillStyle = c >= 4 ? rgba(accent, 0.25 + 0.25 * (c - 3)) : rgba('#e9eef8', 0.12 + 0.2 * (4 - c));
      ctx.fillRect(padL + i * bw + 0.5, y0, Math.max(1, bw - 1), hh);
    }
    y0 += hh + gap;
    // 4 reconstruction
    hh = usable * rows[3];
    label(w < 480 ? 'back: rotated (colour), unrotated (amber)' : 'back: with rotation (colour) vs without (amber), over the input (white)', y0);
    bars(state.x, y0, hh, '#e9eef8', 0.28, maxIn);
    const mid = y0 + hh / 2;
    const dots = (vals, colour, r) => {
      ctx.fillStyle = colour;
      for (let i = 0; i < D; i += 1) {
        const v = (vals[i] / maxIn) * (hh / 2 - 1);
        ctx.fillRect(padL + i * bw + bw / 2 - r / 2, mid - v - r / 2, r, r);
      }
    };
    dots(state.raw, rgba(INK.warn, 0.9), 2.4);
    dots(state.xr, accent, 2.8);
  }

  const loop = animate(root, draw);
  view.onResize = () => loop.kick();
  compute();
  return {
    destroy() {
      loop.stop();
      view.destroy();
    },
  };
}
