// Flagship cards: one card per model in stack_manifest.json. Live from the manifest + editorial.
//
// From the manifest at runtime: display name, architecture family, upstream base model, Hugging
// Face link, the ordered build stages (title, repository, command), the verification contracts,
// and the plan closure + plan SHA-256 (the same planner port the stack map uses).
// Editorial, keyed by model id and written from the component repositories: a short description,
// three measured figures with their conditions (each repository's own misses included), and a
// layer map: one cell per transformer layer, with the arithmetic that follows from it done here.
//
// Layer facts and the files they were followed from:
//   SiliQwen   kernels/siliqwen3_arena.hpp (28 layers, 7 matrices per layer + 1 tied head, dims),
//              siliqwen/_validation.py (first and last layer are the 8.25 bpw MXFP8 tier),
//              siliqwen/v2_u1.py (effective bpw = (4.5 * U-1 params + 8.25 * MXFP8 params) / all),
//              silitrain/valves.py (prefix L0..9 hoisted, valves on L10..26, 5,120 per layer).
//   SiliGemma  kernels/siligemma_arena.hpp (35 layers; full attention when l % 5 == 4, window 512
//              otherwise; L0..14 write KV, L15..34 read the L13 / L14 cache; loop L25..33;
//              276 live matrices = 35 * 7 + 15 * 2 + 1; 60 unused KV tensors = 20 * 3).
//   Silqing    silqing_arena.hpp + silqing_engine.hpp compute_hetero_kv_offsets() (24 layers;
//              loop core L6..17; full attention when l % 6 == 5, window 1,024 otherwise;
//              pass-layers = 24 + 12 (K - 1); a full pass-layer holds T slots, a sliding one
//              min(T, 1024); 784 B per token per pass-layer at 3 bits, 4,096 B as BF16).
//   HoloSphere cuda/v5_silisphere and cuda/v6_silisphere arena headers (6 layers, 16 heads,
//              head width 32 = 8 float4 quads, 9 lattice-coded matrices per layer, rank-4 Woodbury).
// Simplifications: the maps show topology and precision tiers only. Silqing's per-layer expert
// precision split is left out (it depends on the container variant), and the cache size shown is
// the K/V ring alone at batch 1, not the whole arena. Nothing here is a measurement made by the page.

import { LAYER_COLORS, INK, canvas2d, el, rgba, segmented } from '../lib/kit.js';
import { buildModelPlan } from '../stack.js';

const MIB = 1024 * 1024;
const int = (n) => Math.round(n).toLocaleString('en-US');
/** Bytes -> "1,234.56" MiB, rounding half to even as the repositories' Python receipts do. */
export function mibText(bytes) {
  const n = bytes * 100;
  let q = Math.floor(n / MIB);
  const r = n - q * MIB;
  if (r * 2 > MIB || (r * 2 === MIB && q % 2 === 1)) q += 1;
  return `${int(Math.floor(q / 100))}.${String(q % 100).padStart(2, '0')}`;
}

/** "3. Zero-Spill sm_86 Kernels" -> "Zero-Spill sm_86 Kernels" (the list is numbered by CSS). */
export const stripStageNumber = (s) => String(s).replace(/^\s*\d+\s*[.)]\s+/, '');

/** "SiliQwen 1.0 (Qwen2.5-1.5B)" -> ["SiliQwen 1.0", "Qwen2.5-1.5B"]; no parenthesis -> [name, '']. */
export function splitDisplayName(name) {
  const m = /^(.*?)\s*\((.*)\)\s*$/.exec(String(name));
  return m && m[1] ? [m[1], m[2]] : [String(name), ''];
}

// ── Layer tables (pure) ──────────────────────────────────────────────────────────────

/** SiliQwen: precision tier per layer, and the effective bits per weight that follows. */
export function qwenMap() {
  const hidden = 1536;
  const kv = 256;
  const ffn = 8960;
  const vocab = 151936;
  const perLayer = 2 * hidden * hidden + 2 * kv * hidden + 3 * ffn * hidden; // q, o, k, v, gate, up, down
  const layers = Array.from({ length: 28 }, (_, l) => {
    const mx = l === 0 || l === 27;
    return { mx, bpw: mx ? 8.25 : 4.5, hoisted: l < 10, valve: l >= 10 && l <= 26 };
  });
  const nMx = layers.filter((L) => L.mx).length;
  const mxParams = nMx * perLayer;
  const u1Params = (28 - nMx) * perLayer + vocab * hidden; // + the tied embedding / output head
  const valveLayers = layers.filter((L) => L.valve).length;
  return {
    layers,
    matricesU1: (28 - nMx) * 7 + 1,
    matricesMx: nMx * 7,
    effectiveBpw: (4.5 * u1Params + 8.25 * mxParams) / (u1Params + mxParams),
    valveLayers,
    valveParams: valveLayers * (2 * hidden + hidden + kv + kv), // 2 RMSNorm + q, k, v biases
  };
}

/** SiliGemma (Gemma-4 E2B): who writes KV, who reads it, and the optional L25..33 re-run. */
export function gemmaMap(passes = 1) {
  const layers = Array.from({ length: 35 }, (_, l) => ({ full: l % 5 === 4, ownsKV: l < 15, loop: l >= 25 && l <= 33 }));
  const loopLayers = layers.filter((L) => L.loop).length;
  const kvLayers = layers.filter((L) => L.ownsKV).length;
  return {
    layers,
    passes,
    loopLayers,
    kvLayers,
    depth: 35 + loopLayers * (passes - 1),
    extraKvLayers: layers.filter((L) => L.loop && L.ownsKV).length * (passes - 1), // 0: the loop owns no KV
    liveMatrices: 35 * 7 + kvLayers * 2 + 1,
    omittedKvTensors: (35 - kvLayers) * 3,
  };
}

/** Silqing (Inkling-2-Mini): pass-layers and the K/V ring they need, as the engine lays it out. */
export function silqingMap(passes = 3, tokens = 32768, batch = 1) {
  const layers = Array.from({ length: 24 }, (_, l) => ({ full: l % 6 === 5, loop: l >= 6 && l < 18 }));
  const passLayers = 24 + (passes - 1) * 12;
  let full = 0;
  let slots = 0;
  for (let c = 0; c < passLayers; c += 1) {
    const phys = c < 24 ? c : 6 + ((c - 24) % 12);
    const isFull = phys % 6 === 5;
    if (isFull) full += 1;
    slots += isFull ? tokens : Math.min(tokens, 1024);
  }
  const head3 = 128 * 3 / 8 + 1; // 49 B: 48 B of packed 3-bit codes + one FP8 scale
  return {
    layers,
    passes,
    passLayers,
    full,
    sliding: passLayers - full,
    kvBytes3b: batch * slots * 8 * (head3 + head3), // 8 KV heads, K + V: 784 B per slot
    kvBytesBf16: batch * slots * 2 * 1024 * 2, // K + V, 1,024 dims, 2 B each: 4,096 B per slot
  };
}

/** HoloSphere 15M engine: quaternion blocks per head and layer. */
export function holoMap() {
  const layers = 6;
  const heads = 16;
  const quadsPerHead = 32 / 4;
  return { layers, heads, quadsPerHead, quadsPerLayer: heads * quadsPerHead, quads: layers * heads * quadsPerHead, matrices: layers * 9 };
}

// ── Editorial (from the repositories; every figure carries its conditions) ───────────

export const EDITORIAL = {
  siliqwen: {
    release: 'SiliQwen 3.0',
    text: 'A hand-written CUDA engine and quantization recipe for Qwen2.5-1.5B-Instruct: weights at about 4.7 bits each and the attention cache at about 3 bits per number, inside one pre-sized block of memory on a single 8 GiB NVIDIA Ampere laptop GPU.',
    facts: [
      { v: '10.847', k: 'WikiText-2 perplexity with 4.7-bit weights and the 3-bit cache', c: 'The dense BF16 model scores 9.708. Context 2,048, one RTX 3080 Laptop GPU, author-run, not reproduced in CI.', src: 'README.md' },
      { v: '187.90 tok/s', k: 'Batch-1 decode, short of the preregistered 190', c: 'Position 128, 3-bit cache (BF16 cache: 203.01). Batch 16: 1,263.09 against 1,300. Uncontrolled laptop run.', src: 'README.md' },
      { v: '1,686 MiB', k: 'Static arena with room for one 128K-token sequence', c: '3-bit cache; 2,076 MiB of live VRAM in all. At 128K the engine checked only that logits stay finite, not quality.', src: 'README.md' },
    ],
  },
  siligemma: {
    release: 'SiliGemma 2.0',
    text: 'A from-scratch C++/CUDA engine for Google’s Gemma-4 E2B on one NVIDIA RTX 30-series GPU. Batch-1 matrix products are exact integer dot products on 4-bit weights, per-layer embeddings stream from host memory, and layers 25 to 33 can run again for depth at no extra cache.',
    facts: [
      { v: '151.39 tok/s', k: 'Batch-1 decode, one pass, under a 190 floor', c: 'Position 128, uncontrolled RTX 3080 Laptop GPU; the 1.0 build ran 136.22. The first build, at 89.50, was recorded as falsified.', src: [['source', 'README.md'], ['floor', 'docs/ARCHITECTURE_FORMB_SILIGEMMA.md'], ['first build', 'docs/STAGE1_REPORT.md']] },
      { v: '3.042e-4', k: 'Largest logit error vs. FP32 on the same 4-bit file', c: 'Batch 1, one pass, 6 of 6 top-1 tokens matched. Checks the kernels, not the cost of quantizing.', src: 'README.md' },
      { v: '−0.0747 nats', k: 'GSM8K loss when layers 25–33 run twice', c: '2.1174 to 2.0493 on 128 held-out items, with trained loop gates. WikiText-2 and Countdown got slightly worse; three passes were worse than one.', src: 'docs/V2_REPORT.md' },
    ],
  },
  silqing: {
    release: 'Silqing 2.0',
    text: 'A CUDA and AVX-512 engine that fits the 26-billion-parameter Inkling-2-Mini, a mixture-of-experts model with a looping 12-layer core, on an 8 GiB RTX 3080 Laptop GPU with an i9-11900H. Busy experts stay in GPU memory, the rest run on the CPU from host RAM, and the attention cache holds about 3 bits per value.',
    facts: [
      { v: '6.122 GiB', k: 'VRAM in use with a 32,768-token cache, 0 B allocated while decoding', c: 'Three passes; 3-bit cache of 226.62 MiB, as the map computes. A fit and bounds check, not a quality result at 32K.', src: 'README.md' },
      { v: '+0.0258 nats', k: 'GSM8K loss added by the 3-bit cache, over the +0.02 target', c: 'Three passes, 3-bit against FP32 cache on the same weights. WikiText-2 moved +0.0124; passkey retrieval stayed 40 of 40.', src: 'README.md' },
      { v: '36.47 tok/s', k: 'Batch-1 decode, slower than the FP32 cache at 39.34', c: 'Batch 16 is faster, 134.07 against 120.74, yet under its 155 target. Uncontrolled laptop run, short contexts.', src: 'README.md' },
    ],
  },
  holosphere: {
    release: 'SiliSphere-2.0 (HoloSphere-V6 15M)',
    text: 'A 15-million-parameter byte-level model trained from scratch, not a compressed copy. Its position and state updates are unit-quaternion rotations, each filling one 128-bit register quad, run by hand-written kernels for NVIDIA Ampere GPUs. A research model: quality is reported only as bits per byte on its own held-out split.',
    facts: [
      { v: '2.5345 BPB', k: 'Held-out bits per byte', c: 'The V5 release scored 2.7350 on the same split. 1,200 training steps from scratch, context 8,192.', src: 'README.md' },
      { v: '20,235 tok/s', k: 'Batch-16 decode on the bare-metal engine', c: 'Author-reported on one RTX 3080 Laptop GPU; cleared its 16,500 target. Not re-run in CI.', src: 'receipts/v6_silisphere/silisphere_v2_report.md' },
      { v: '4 of 5', k: 'Gate groups passed: the release’s own verdict is overall_pass = false', c: 'Batch-1 decode at 2,634.02 against a 3,500 tok/s target, and training memory at 4.080 against 3.50 GiB.', src: 'receipts/v6_silisphere/silisphere_v2_report.md' },
    ],
  },
};

// ── Canvas drawing ───────────────────────────────────────────────────────────────────

const FONT = '10px "JetBrains Mono", ui-monospace, monospace';

function rowGeom(W, n) {
  const gap = W < 400 ? 1.5 : 3;
  const pitch = (W - 2 + gap) / n;
  return { x: (i) => 1 + i * pitch, w: pitch - gap, pitch, gap };
}

/** Draw the first label that fits in `room` px (labels go from long to short). */
function fitText(c, labels, x, y, room, align = 'left') {
  c.font = FONT;
  c.textAlign = align;
  for (const t of labels) {
    if (c.measureText(t).width <= room) {
      c.fillText(t, x, y);
      return;
    }
  }
}

function drawQwen(c, W, m, col) {
  const g = rowGeom(W, 28);
  const base = 58;
  const perBit = 46 / 8.25;
  const yOf = (bits) => base - bits * perBit;
  c.lineWidth = 1;
  c.setLineDash([2, 4]);
  c.strokeStyle = INK.line;
  for (const bits of [4.5, 8.25]) {
    c.beginPath();
    c.moveTo(0, Math.round(yOf(bits)) + 0.5);
    c.lineTo(W, Math.round(yOf(bits)) + 0.5);
    c.stroke();
  }
  c.setLineDash([]);
  m.layers.forEach((L, i) => {
    const h = L.bpw * perBit;
    if (L.mx) {
      c.shadowColor = col.quant;
      c.shadowBlur = 10;
      c.fillStyle = rgba(col.quant, 0.92);
      c.fillRect(g.x(i), base - h, g.w, h);
      c.shadowBlur = 0;
    } else {
      c.fillStyle = rgba(col.quant, 0.26);
      c.fillRect(g.x(i), base - h, g.w, h);
      c.fillStyle = rgba(col.quant, 0.85);
      c.fillRect(g.x(i), base - h, g.w, 1.5);
    }
  });
  c.fillStyle = INK.lo;
  fitText(c, ['8.25 bits per weight', '8.25 bpw'], g.x(1) + 3, yOf(8.25) + 12, g.pitch * 12);
  fitText(c, ['4.5 bits per weight', '4.5 bpw'], g.x(27) - 4, yOf(4.5) - 5, g.pitch * 12, 'right');
  // Adaptation brackets: the hoisted prefix (dashed) and the valve range (solid).
  const y = 65.5;
  const span = (a, b, dashed, labels) => {
    const x0 = g.x(a);
    const x1 = g.x(b) + g.w;
    c.strokeStyle = rgba(col.train, dashed ? 0.7 : 1);
    c.lineWidth = 1.5;
    c.setLineDash(dashed ? [3, 3] : []);
    c.beginPath();
    c.moveTo(x0, y);
    c.lineTo(x1, y);
    c.stroke();
    c.setLineDash([]);
    c.beginPath();
    c.moveTo(x0 + 0.5, y - 3);
    c.lineTo(x0 + 0.5, y + 1);
    c.moveTo(x1 - 0.5, y - 3);
    c.lineTo(x1 - 0.5, y + 1);
    c.stroke();
    c.fillStyle = rgba(col.train, 0.95);
    fitText(c, labels, (x0 + x1) / 2, y + 14, x1 - x0, 'center');
  };
  span(0, 9, true, ['L0–9 prefix, hoisted', 'L0–9 hoisted', 'L0–9']);
  span(10, 26, false, ['L10–26 valves: norms and biases', 'L10–26 valves', 'valves']);
}

/** Shared drawing for the two looped models: a base row plus one row per extra pass. */
function drawLooped(c, W, m, maxPasses, col, { hollowShared, labelSide, baseY, kvFan = false }) {
  const n = m.layers.length;
  const g = rowGeom(W, n);
  const baseH = 18;
  const step = Math.min(14, (baseY - 4) / (maxPasses - 1));
  const rowH = step - 3;
  const first = m.layers.findIndex((L) => L.loop);
  const last = n - 1 - [...m.layers].reverse().findIndex((L) => L.loop);
  m.layers.forEach((L, i) => {
    const x = g.x(i);
    if (L.loop) {
      c.fillStyle = rgba(col.loop, hollowShared ? 0.3 : 0.55);
      c.fillRect(x, baseY, g.w, baseH);
      c.strokeStyle = rgba(col.loop, 0.95);
      c.lineWidth = 1;
      c.strokeRect(x + 0.5, baseY + 0.5, g.w - 1, baseH - 1);
    } else if (hollowShared && !L.ownsKV) {
      c.fillStyle = rgba(INK.lo, 0.08);
      c.fillRect(x, baseY, g.w, baseH);
      c.strokeStyle = rgba(INK.lo, 0.75);
      c.lineWidth = 1;
      c.strokeRect(x + 0.5, baseY + 0.5, g.w - 1, baseH - 1);
    } else {
      c.fillStyle = rgba(INK.mid, 0.5);
      c.fillRect(x, baseY, g.w, baseH);
    }
    if (L.full) {
      c.fillStyle = INK.hi;
      c.fillRect(x, baseY, g.w, 3);
    }
    for (let p = 2; p <= maxPasses; p += 1) {
      if (!L.loop) continue;
      const y = baseY - (p - 1) * step;
      if (p <= m.passes) {
        c.fillStyle = rgba(col.loop, hollowShared ? 0.3 : 0.55);
        c.fillRect(x, y, g.w, rowH);
        c.strokeStyle = rgba(col.loop, 0.95);
        c.strokeRect(x + 0.5, y + 0.5, g.w - 1, rowH - 1);
        if (L.full) {
          c.fillStyle = INK.hi;
          c.fillRect(x, y, g.w, 2);
        }
      } else {
        c.strokeStyle = rgba(col.loop, 0.2);
        c.strokeRect(x + 0.5, y + 0.5, g.w - 1, rowH - 1);
      }
    }
  });
  // Loop extent under the base row, and the return path beside the stacked passes.
  const x0 = g.x(first);
  const x1 = g.x(last) + g.w;
  let tickY = baseY + baseH + 19;
  if (kvFan) {
    // Who reads whose cache: every layer from 15 up attends over the keys and values written by
    // L13 (sliding-window layers) or L14 (full-attention layers). One arc per reader.
    const yb = baseY + baseH + 2.5;
    const xc = (i) => g.x(i) + g.w / 2;
    c.lineWidth = 1;
    m.layers.forEach((L, i) => {
      if (L.ownsKV) return;
      const src = L.full ? 14 : 13;
      const depth = 5 + 11 * ((i - src) / (n - 1 - 13));
      c.strokeStyle = L.loop ? rgba(col.loop, L.full ? 0.9 : 0.55) : rgba(L.full ? INK.hi : INK.lo, L.full ? 0.75 : 0.5);
      c.beginPath();
      c.moveTo(xc(src), yb);
      c.quadraticCurveTo((xc(src) + xc(i)) / 2, yb + 2 * depth, xc(i), yb);
      c.stroke();
    });
    tickY = baseY + baseH + 30;
  } else {
    c.fillStyle = col.loop;
    c.fillRect(x0, baseY + baseH + 3, x1 - x0, 2);
  }
  if (m.passes > 1) {
    const top = baseY - (m.passes - 1) * step + rowH / 2;
    const xr = labelSide === 'left' ? x0 - 4.5 : x1 + 4.5;
    c.strokeStyle = rgba(col.loop, 0.8);
    c.lineWidth = 1;
    c.beginPath();
    c.moveTo(xr, baseY + baseH / 2);
    c.lineTo(xr, top);
    c.stroke();
  }
  c.fillStyle = col.loop;
  const lx = labelSide === 'left' ? x0 - 12 : x1 + 12;
  const room = labelSide === 'left' ? x0 - 14 : W - x1 - 14;
  const range = `L${first}–${last}`;
  const times = m.passes === 1 ? 'one pass' : `× ${m.passes} passes`;
  fitText(c, [range], lx, baseY - 18, room, labelSide === 'left' ? 'right' : 'left');
  fitText(c, [times, `× ${m.passes}`], lx, baseY - 6, room, labelSide === 'left' ? 'right' : 'left');
  // Index ticks: layer 0 and every full-attention layer.
  c.fillStyle = INK.lo;
  m.layers.forEach((L, i) => {
    if (!(i === 0 || L.full)) return;
    const xc = g.x(i) + g.w / 2;
    if (xc + 8 > W) fitText(c, [String(i)], W, tickY, 40, 'right'); // keep the last index inside the canvas
    else fitText(c, [String(i)], xc, tickY, 40, 'center');
  });
}

function drawHolo(c, W, m, col) {
  const gapB = W < 400 ? 7 : 14;
  const blockW = (W - gapB * (m.layers - 1)) / m.layers;
  const areaW = blockW - 6;
  const areaH = 46;
  // Heads as columns when the block is wide, as rows when it is narrow: whichever gives bigger cells.
  const wide = Math.min(areaW / m.heads, areaH / m.quadsPerHead) >= Math.min(areaW / m.quadsPerHead, areaH / m.heads);
  const cols = wide ? m.heads : m.quadsPerHead;
  const rows = wide ? m.quadsPerHead : m.heads;
  const pitch = Math.min(areaW / cols, areaH / rows);
  const dot = Math.max(1.5, pitch - (pitch > 4 ? 1.5 : 1));
  const latW = cols * pitch;
  const latH = rows * pitch;
  for (let l = 0; l < m.layers; l += 1) {
    const bx = l * (blockW + gapB);
    const ox = bx + (areaW - latW) / 2;
    const oy = 4 + (areaH - latH) / 2;
    for (let r = 0; r < rows; r += 1) {
      for (let q = 0; q < cols; q += 1) {
        const head = wide ? q : r;
        c.fillStyle = rgba(col.loop, head % 2 ? 0.45 : 0.9);
        c.fillRect(ox + q * pitch, oy + r * pitch, dot, dot);
      }
    }
    c.shadowColor = col.kernel;
    c.shadowBlur = 6;
    c.fillStyle = col.kernel;
    c.fillRect(bx + blockW - 2.5, oy, 2, latH - (pitch - dot));
    c.shadowBlur = 0;
    c.fillStyle = INK.lo;
    fitText(c, [`layer ${l}`, `L${l}`], bx + blockW / 2, 68, blockW, 'center');
  }
}

// ── Per-model map specs: legend, live arithmetic, optional pass control ──────────────

function mapSpec(id, col) {
  if (id === 'siliqwen') {
    return {
      title: 'Layer map · 28 layers · bar height = bits per weight',
      height: 86,
      draw: (c, W) => drawQwen(c, W, qwenMap(), col),
      label: () => 'Layer map of SiliQwen: 28 bars, one per transformer layer. Layers 0 and 27 are stored at 8.25 bits per weight, layers 1 to 26 at 4.5. A dashed bracket marks layers 0 to 9 as the hoisted prefix and a solid bracket marks layers 10 to 26 as carrying the tuned valves.',
      legend: [
        { color: rgba(col.quant, 0.92), text: '8.25 bpw (8-bit floats): first and last layer' },
        { color: rgba(col.quant, 0.35), text: '4.5 bpw (4-bit integers + one scale per 32): L1–26' },
        { color: col.train, line: true, text: 'no-backprop training: L0–9 computed once, valves on L10–26' },
      ],
      calc: () => {
        const m = qwenMap();
        return [`${m.matricesU1} matrices × 4.5 + ${m.matricesMx} × 8.25, weighted by size = `, ['b', `${m.effectiveBpw.toFixed(4)} bits per weight`], ` · valves: ${m.valveLayers} layers × 5,120 = `, ['b', int(m.valveParams)], ' tuned parameters'];
      },
    };
  }
  if (id === 'siligemma') {
    const notes = {
      1: 'The throughput and parity figures below use one pass.',
      2: 'Two passes lowered GSM8K loss only.',
      3: 'Three passes scored worse than one on every reported set.',
    };
    return {
      title: 'Layer map · 35 layers',
      height: 90,
      passes: { label: 'Passes over L25–33', options: [1, 2, 3], value: 2 },
      draw: (c, W, K) => drawLooped(c, W, gemmaMap(K), 3, col, { hollowShared: true, labelSide: 'left', baseY: 38, kvFan: true }),
      label: (K) => `Layer map of SiliGemma: 35 cells. Layers 0 to 14 write their own keys and values; layers 15 to 34 read the cache written by layers 13 and 14. Every fifth layer uses full attention. Twenty arcs join each reading layer to the layer whose cache it reads. Layers 25 to 33 are run ${K} time${K > 1 ? 's' : ''}, for ${gemmaMap(K).depth} layers of depth.`,
      legend: [
        { color: rgba(INK.mid, 0.5), text: 'writes its own keys and values (L0–14)' },
        { color: rgba(INK.lo, 0.75), hollow: true, text: 'reads the cache of L13 or L14, one arc each (L15–34)' },
        { color: INK.hi, cap: true, text: 'full attention; the others see a 512-token window' },
        { color: col.loop, text: 'can be run again (L25–33)' },
      ],
      calc: (K) => {
        const m = gemmaMap(K);
        return [`35 + ${m.loopLayers} × ${K - 1} = `, ['b', `${m.depth} layers of depth`], ' · cache layers added: ', ['b', String(m.extraKvLayers)], ` (L25–33 own none) · ${int(m.liveMatrices)} matrices stored, ${m.omittedKvTensors} unused key/value tensors dropped. ${notes[K]}`];
      },
    };
  }
  if (id === 'silqing') {
    return {
      title: 'Layer map · 24 layers',
      height: 88,
      passes: { label: 'Passes over L6–17', options: [1, 2, 3, 4, 5], value: 3 },
      draw: (c, W, K) => drawLooped(c, W, silqingMap(K), 5, col, { hollowShared: false, labelSide: 'right', baseY: 46 }),
      label: (K) => {
        const m = silqingMap(K);
        return `Layer map of Silqing: 24 cells, with the loop core, layers 6 to 17, stacked ${K} time${K > 1 ? 's' : ''}: ${m.passLayers} pass-layers, ${m.full} with full attention and ${m.sliding} with a sliding window.`;
      },
      legend: [
        { color: rgba(INK.mid, 0.5), text: 'stored layer: 128 experts, 8 routed per token' },
        { color: col.loop, text: 'loop core L6–17: every pass keeps its own cache' },
        { color: INK.hi, cap: true, text: 'full attention; the others see 1,024 tokens' },
      ],
      calc: (K) => {
        const m = silqingMap(K);
        return [`24 + 12 × ${K - 1} = `, ['b', `${m.passLayers} pass-layers`], ` (${m.full} full + ${m.sliding} sliding) · cache at 32,768 tokens: `, ['b', `${mibText(m.kvBytes3b)} MiB`], ` at 3 bits, ${mibText(m.kvBytesBf16)} MiB as BF16.${K === 3 ? ' The published setting.' : ' Published figures use 3 passes.'}`];
      },
    };
  }
  if (id === 'holosphere') {
    const m = holoMap();
    return {
      title: `Layer map · ${m.layers} layers × ${m.heads} heads`,
      height: 74,
      draw: (c, W) => drawHolo(c, W, m, col),
      label: () => `Layer map of the HoloSphere 15M engine: ${m.layers} layers, each drawn as ${m.heads} heads of ${m.quadsPerHead} quaternion blocks, and each closed by a rank-4 rotation.`,
      legend: [
        { color: rgba(col.loop, 0.9), text: 'one quaternion block = four floats = one register quad; shading alternates by head' },
        { color: col.kernel, bar: true, text: 'rank-4 Woodbury rotation that closes every layer' },
      ],
      calc: () => [`${m.layers} layers × ${m.heads} heads × ${m.quadsPerHead} = `, ['b', `${int(m.quads)} quaternion blocks`], ` (${m.quadsPerLayer} per layer = 512 dimensions) · ${m.layers} × 9 = `, ['b', `${m.matrices} lattice-coded matrices`]],
    };
  }
  return null;
}

// ── DOM ──────────────────────────────────────────────────────────────────────────────

const safeUrl = (u) => (typeof u === 'string' && /^https:\/\//.test(u) ? u : null);
const label = (text) => el('div', { class: 'viz-label' }, text);

function swatch(item) {
  const s = { display: 'inline-block', verticalAlign: 'baseline', marginRight: '6px', width: '9px', height: '9px', borderRadius: '2px', background: item.color };
  if (item.hollow) Object.assign(s, { background: 'transparent', border: `1px solid ${item.color}` });
  if (item.cap) Object.assign(s, { height: '3px', borderRadius: '0', verticalAlign: 'middle' });
  if (item.line) Object.assign(s, { width: '14px', height: '2px', borderRadius: '0', verticalAlign: 'middle' });
  if (item.bar) Object.assign(s, { width: '3px', height: '11px', borderRadius: '0', verticalAlign: '-1px' });
  return el('span', { style: s, 'aria-hidden': 'true' });
}

function buildMap(id, col, cleanups) {
  const spec = mapSpec(id, col);
  if (!spec) return null;
  let K = spec.passes ? spec.passes.value : 1;
  const head = el('div', { class: 'viz-controls', style: { margin: '0' } }, label(spec.title));
  const holder = el('div', {});
  const legend = el('div', { class: 'arch', style: { marginTop: '0' } }, spec.legend.map((it) => el('span', { style: { display: 'inline-block', marginRight: '16px' } }, swatch(it), it.text)));
  const calc = el('div', { class: 'arch', style: { marginTop: '0', color: INK.mid }, role: 'status', 'aria-live': 'polite' });
  const view = canvas2d(holder, { aspect: 0, minHeight: spec.height, maxHeight: spec.height, className: 'layermap', label: spec.label(K) });
  const draw = () => {
    view.ctx.clearRect(0, 0, view.width, view.height);
    view.ctx.save();
    view.ctx.textBaseline = 'alphabetic';
    spec.draw(view.ctx, view.width, K);
    view.ctx.restore();
  };
  const refresh = () => {
    view.canvas.setAttribute('aria-label', spec.label(K));
    calc.replaceChildren(...spec.calc(K).map((part) => (Array.isArray(part) ? el(part[0], {}, part[1]) : document.createTextNode(part))));
    draw();
  };
  view.onResize = draw;
  if (spec.passes) {
    head.append(el('span', { class: 'spacer' }), label('passes'));
    segmented(head, {
      label: spec.passes.label,
      options: spec.passes.options.map((v) => ({ value: v, label: `${v}×` })),
      value: K,
      onChange: (v) => {
        K = v;
        refresh();
      },
    });
  }
  refresh();
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(draw).catch(() => {});
  cleanups.push(() => view.destroy());
  return el('div', { style: { display: 'grid', gap: '6px' } }, head, holder, legend, calc);
}

function factSources(f, repo) {
  if (!repo || !safeUrl(repo.url)) return [];
  const base = `${repo.url}/blob/${repo.default_branch || 'main'}/`;
  const list = Array.isArray(f.src) ? f.src : [['source', f.src]];
  return list.flatMap(([t, path], i) => [i ? ' · ' : ' ', el('a', { class: 'link ext', href: base + path, rel: 'noopener' }, t)]);
}

function buildFacts(facts, repo) {
  return el(
    'div',
    { class: 'facts', style: { gridTemplateColumns: 'minmax(0, 1fr)', gap: '5px', marginTop: '0' } },
    facts.map((f) =>
      el(
        'div',
        { class: 'fact', style: { display: 'flex', flexWrap: 'wrap', alignItems: 'baseline', gap: '2px 10px', padding: '8px 12px' } },
        el('div', { class: 'fact-v', style: { flex: '0 0 6.9rem', fontSize: '1.05rem' } }, f.v),
        el(
          'div',
          { style: { flex: '1 1 220px', minWidth: '0' } },
          el('div', { class: 'fact-k', style: { marginTop: '0', fontSize: '0.88rem' } }, f.k),
          el('div', { class: 'fact-c', style: { marginTop: '2px', fontSize: '11px', lineHeight: '1.4' } }, f.c, ...factSources(f, repo)),
        ),
      ),
    ),
  );
}

/** Stages, contracts and the plan digest, folded into one <details> so the card stays short. */
function buildBuild(id, spec, doc, byId, colors, accent, runtime) {
  const stages = Array.isArray(spec.layer_stages) ? spec.layer_stages : [];
  const contracts = Array.isArray(spec.verification_contracts) ? spec.verification_contracts : [];
  const repos = new Set(stages.map((st) => st.repo)).size;
  const parts = [];
  if (stages.length) parts.push(`${stages.length} stages, ${repos} repositories`);
  if (contracts.length) parts.push(`${contracts.length} contracts`);
  const body = el('div', { style: { display: 'grid', gap: '10px', marginTop: '10px', overflowWrap: 'anywhere' } });
  if (stages.length) {
    body.append(
      el(
        'ol',
        { class: 'flag-stages' },
        stages.map((st) => {
          const repo = byId.get(st.repo);
          const li = el('li', {});
          li.style.setProperty('--sc', (repo && colors[repo.layer_index]) || accent);
          const tag = repo ? `${st.repo} · layer ${repo.layer}` : String(st.repo || '');
          li.append(
            el(
              'div',
              { style: { minWidth: '0' } },
              el('span', { style: { color: INK.hi } }, stripStageNumber(st.stage || '')),
              ' ',
              repo && safeUrl(repo.url) ? el('a', { class: 'repo', href: repo.url, rel: 'noopener', style: { whiteSpace: 'nowrap' } }, tag) : el('span', { class: 'repo' }, tag),
              st.command ? el('code', {}, el('span', { 'aria-hidden': 'true', style: { userSelect: 'none', opacity: '0.6' } }, '$ '), st.command) : null,
            ),
          );
          return li;
        }),
      ),
    );
  }
  if (contracts.length) body.append(el('ul', { class: 'flag-contracts' }, contracts.map((t) => el('li', {}, String(t)))));

  // Plan closure and digest: the same computation as `silistack plan --model <id>`.
  const cmd = () => el('code', { style: { color: INK.mid } }, `silistack plan --model ${id}`);
  const plan = el('div', { class: 'arch', style: { marginTop: '0' } }, cmd(), ' → computing…');
  body.append(plan);
  buildModelPlan(doc, id)
    .then((p) => {
      plan.replaceChildren(
        cmd(),
        ` → ${p.steps.length} repositories pinned by commit · plan sha256 `,
        el('span', { style: { color: INK.mid }, title: p.plan_sha256 }, `${p.plan_sha256.slice(0, 12)}…`),
        runtime && safeUrl(runtime.url) ? ' · ' : null,
        runtime && safeUrl(runtime.url) ? el('a', { class: 'link ext', href: runtime.url, rel: 'noopener' }, 'runtime repository') : null,
      );
    })
    .catch(() => {
      plan.replaceChildren(cmd(), ' prints this card’s dependency closure and its SHA-256.');
    });

  const summary = el(
    'summary',
    { style: { cursor: 'pointer', fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.1em', textTransform: 'uppercase', color: INK.mid } },
    'Build and verify',
    el('span', { style: { textTransform: 'none', letterSpacing: '0', color: INK.lo } }, parts.length ? ` · ${parts.join(' · ')}` : ''),
  );
  return el('details', { style: { marginTop: 'auto', paddingTop: '10px', borderTop: `1px solid ${INK.line}` } }, summary, body);
}

function buildCard(id, spec, doc, byId, colors, accent, cleanups) {
  const [name, sub] = splitDisplayName(spec.display_name || id);
  const edit = Object.prototype.hasOwnProperty.call(EDITORIAL, id) ? EDITORIAL[id] : null;
  const runtime = byId.get(spec.runtime_repo) || null;
  const hf = safeUrl(spec.huggingface_repo);
  const card = el('article', { class: 'flag reveal', style: { gap: '10px', padding: '20px' } });
  const meta = [spec.architecture_family, spec.upstream_base_model ? `base · ${spec.upstream_base_model}` : null].filter(Boolean);

  card.append(
    el(
      'div',
      {},
      el(
        'div',
        { class: 'flag-top', style: { alignItems: 'center', flexWrap: 'wrap', rowGap: '8px' } },
        el(
          'h3',
          { style: { flex: '1 1 210px', display: 'flex', flexWrap: 'wrap', alignItems: 'baseline', gap: '0 10px', minWidth: '0' } },
          name,
          sub ? el('span', { style: { fontSize: '0.62em', fontWeight: '500', letterSpacing: '0', color: INK.mid } }, sub) : null,
        ),
        hf ? el('a', { class: 'btn btn-sm ext', href: hf, rel: 'noopener', style: { flex: 'none' } }, 'Hugging Face') : null,
      ),
      ...meta.map((t, i) => el('div', { class: 'arch', style: { marginTop: i ? '0' : '4px' } }, t)),
    ),
  );
  if (edit) card.append(el('p', { style: { margin: '0', fontSize: '0.92rem', lineHeight: '1.5' } }, edit.text));

  const col = { quant: colors[2] || accent, kernel: colors[3] || accent, loop: colors[4] || accent, train: colors[5] || accent };
  const map = buildMap(id, col, cleanups);
  if (map) card.append(map);
  if (edit) card.append(el('div', { style: { display: 'grid', gap: '6px' } }, label(edit.release ? `Measured · ${edit.release} release` : 'Measured, with conditions'), buildFacts(edit.facts, runtime)));
  card.append(buildBuild(id, spec, doc, byId, colors, accent, runtime));
  return card;
}

export default function mount(root, ctx = {}) {
  const doc = ctx.doc;
  const colors = ctx.colors || LAYER_COLORS;
  const accentRaw = getComputedStyle(root).getPropertyValue('--accent').trim();
  const accent = /^#[0-9a-f]{6}$/i.test(accentRaw) ? accentRaw : LAYER_COLORS[7];
  const cleanups = [];
  root.replaceChildren();
  root.classList.add('flagships');
  if (!doc || !doc.models) {
    root.append(el('p', { class: 'viz-status' }, 'The manifest has no models to show.'));
    return { destroy() {} };
  }
  const byId = new Map((doc.repositories || []).map((r) => [r.id, r]));
  const cards = Object.entries(doc.models).map(([id, spec]) => buildCard(id, spec || {}, doc, byId, colors, accent, cleanups));
  root.append(
    ...cards,
    el(
      'p',
      { class: 'viz-status', style: { gridColumn: '1 / -1', marginTop: '0' } },
      'Read live from stack_manifest.json: names, architecture lines, links, stages, commands, contracts and plan digests. Written for this page from each repository: the descriptions, the layer maps and the measured figures. Every GPU figure is the authors’ own run on one RTX 3080 Laptop GPU; the repositories tag those runs uncontrolled and claim no power or energy result.',
    ),
  );
  // Cards fade in as they scroll into view (the page's own observer does the same; both are idempotent).
  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (e.isIntersecting) {
          e.target.classList.add('in');
          io.unobserve(e.target);
        }
      }
    },
    { rootMargin: '0px 0px -5% 0px' },
  );
  cards.forEach((c) => io.observe(c));
  return {
    destroy() {
      io.disconnect();
      cleanups.forEach((fn) => fn());
      root.replaceChildren();
    },
  };
}
