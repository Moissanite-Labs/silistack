// Ping-pong staging: the host-resident per-layer embedding (PLE) table and its two-bank
// staging buffer. Port of silitok/cpu_ple.py (PleLayoutSpec, CpuPleHostTable,
// AsyncDoubleBufferedPleStreamer, and the driver order of verify_async_double_buffer_parity):
// same layout arithmetic, same BF16 conversion, same bank = step & 1 rule, same busy-flag
// checks and error codes. The banks here are real 286,720-byte buffers and every layer read
// is compared with a direct table lookup.
// Exact: every byte count, offset and ratio. Illustrated: timing. The repo's streamer is a
// single-threaded pure-Python reference (submit returns before the first layer is read) and
// has no real transfer; the animation spreads each gather across the other bank's read to
// show what the two-bank protocol permits. The microsecond figure is the repo's estimate
// from an assumed 16 GB/s link, not a measurement.
// Demo choices: table rows are synthesised from a seeded hash on demand (the real table
// holds model weights; the repo's sparse reference returns zeros for unset rows), token ids
// are seeded pseudo-random, and the stream of steps is endless.

import { accentOf, animate, button, canvas2d, clamp, controls, INK, mulberry32, readouts, reducedMotion, rgba, slider, stage, statusLine } from '../lib/kit.js';

// GEMMA4_262K_PLE_SPEC
export const SPEC = Object.freeze({ vocab: 262144, layers: 35, dim: 256, maxBatch: 16, dtypeBytes: 2, align: 256, assumedGbPerS: 16.0 });

export class PleError extends Error {
  constructor(code, detail) {
    super(`[${code}] ${detail}`);
    this.code = code;
    this.detail = detail;
  }
}

export function layoutOf(spec = SPEC) {
  const rowElems = spec.layers * spec.dim;
  const bytesPerToken = rowElems * spec.dtypeBytes;
  const bankBytes = Math.ceil((spec.maxBatch * bytesPerToken) / spec.align) * spec.align; // align_up
  return { rowElems, bytesPerToken, tableBytes: spec.vocab * bytesPerToken, bankBytes, stageBytes: 2 * bankBytes, bankOffsets: [0, bankBytes], embedScale: Math.sqrt(spec.dim) };
}

export function transferBytes(batch, spec = SPEC) {
  if (batch <= 0 || batch > spec.maxBatch) throw new PleError('BAD_BATCH', `batch_size=${batch} out of [1, ${spec.maxBatch}]`);
  return batch * layoutOf(spec).bytesPerToken;
}

/** The repo's transfer-time estimate: bytes / (assumed GB/s x 1e9), in microseconds. */
export const dmaTimeUs = (batch, spec = SPEC) => (transferBytes(batch, spec) / (spec.assumedGbPerS * 1e9)) * 1e6;

export function sliceOffset(slot, layer, spec = SPEC) {
  if (slot < 0 || slot >= spec.maxBatch) throw new PleError('BAD_SLOT', `token_slot=${slot} out of [0, ${spec.maxBatch})`);
  if (layer < 0 || layer >= spec.layers) throw new PleError('BAD_LAYER', `layer_idx=${layer} out of [0, ${spec.layers})`);
  return (slot * spec.layers * spec.dim + layer * spec.dim) * spec.dtypeBytes;
}

const F32 = new Float32Array(1);
const U32 = new Uint32Array(F32.buffer);

/** float32 -> bfloat16 bits, round to nearest, ties to even. */
export function bf16BitsFromF32(value) {
  F32[0] = value;
  const u = U32[0];
  if ((u & 0x7fffffff) > 0x7f800000) return ((u >>> 16) | 0x0040) & 0xffff;
  return ((u + 0x7fff + ((u >>> 16) & 1)) >>> 16) & 0xffff;
}

export function f32FromBf16Bits(bits) {
  U32[0] = ((bits & 0xffff) << 16) >>> 0;
  return F32[0];
}

/** Demo stand-in for a weight: a seeded hash of (token, element) mapped to [-0.125, 0.125). */
export function demoWeight(id, i) {
  let h = Math.imul(id ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(i + 1, 0xc2b2ae35);
  h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d);
  return (((h ^ (h >>> 12)) >>> 0) / 4294967296 - 0.5) * 0.25;
}

const u16le = (buf, off) => buf[off] | (buf[off + 1] << 8);

export class HostTable {
  constructor(spec = SPEC, padId = 0) {
    this.spec = spec;
    this.lay = layoutOf(spec);
    this.padId = padId;
    this.rows = new Map();
    this.zero = new Uint8Array(this.lay.bytesPerToken);
  }

  rowBytes(id) {
    if (!Number.isInteger(id)) throw new PleError('BAD_TOKEN_ID', 'token_id must be int');
    if (id < 0 || id >= this.spec.vocab) throw new PleError('TOKEN_OOB', `token_id=${id} out of [0, ${this.spec.vocab})`);
    if (id === this.padId) return this.zero;
    let row = this.rows.get(id);
    if (!row) {
      row = new Uint8Array(this.lay.bytesPerToken);
      for (let i = 0; i < this.lay.rowElems; i += 1) {
        const bits = bf16BitsFromF32(demoWeight(id, i));
        row[2 * i] = bits & 255;
        row[2 * i + 1] = bits >>> 8;
      }
      if (this.rows.size >= 96) this.rows.clear(); // rows are a pure function of id, so eviction is safe
      this.rows.set(id, row);
    }
    return row;
  }

  /** Direct lookup of one layer for a batch, scaled by sqrt(dim): the reference the staged path must match. */
  lookupLayerSync(ids, layer) {
    const { dim } = this.spec;
    if (layer < 0 || layer >= this.spec.layers) throw new PleError('BAD_LAYER', `layer_idx=${layer} out of [0, ${this.spec.layers})`);
    return ids.map((id) => {
      const row = this.rowBytes(id);
      return Float64Array.from({ length: dim }, (_, j) => f32FromBf16Bits(u16le(row, (layer * dim + j) * 2)) * this.lay.embedScale);
    });
  }
}

export class Streamer {
  constructor(table) {
    this.table = table;
    this.spec = table.spec;
    this.lay = table.lay;
    this.banks = [new Uint8Array(this.lay.bankBytes), new Uint8Array(this.lay.bankBytes)];
    this.bankStep = [null, null];
    this.bankBatch = [0, 0];
    this.inFlight = [false, false];
    this.totalBytes = 0;
    this.totalSubmissions = 0;
  }

  owns(step) {
    return this.inFlight[step & 1] && this.bankStep[step & 1] === step;
  }

  submitGather(step, ids) {
    if (step < 0) throw new PleError('BAD_STEP', `step_idx must be >= 0, got ${step}`);
    const n = ids.length;
    if (n <= 0 || n > this.spec.maxBatch) throw new PleError('BAD_BATCH', `batch size ${n} out of [1, ${this.spec.maxBatch}]`);
    const bank = step & 1;
    if (this.inFlight[bank]) throw new PleError('DMA_BANK_HAZARD', `Ping-pong bank ${bank} still busy from step ${this.bankStep[bank]} before step ${step}`);
    ids.forEach((id, b) => this.banks[bank].set(this.table.rowBytes(id), b * this.lay.bytesPerToken));
    this.bankStep[bank] = step;
    this.bankBatch[bank] = n;
    this.inFlight[bank] = true;
    const bytes = transferBytes(n, this.spec);
    this.totalBytes += bytes;
    this.totalSubmissions += 1;
    return { step, bank, batch: n, stageOffset: this.lay.bankOffsets[bank], transferBytes: bytes, estimatedUs: dmaTimeUs(n, this.spec) };
  }

  awaitLayer(step, layer) {
    if (layer < 0 || layer >= this.spec.layers) throw new PleError('BAD_LAYER', `layer_idx=${layer} out of [0, ${this.spec.layers})`);
    const bank = step & 1;
    if (!this.owns(step)) throw new PleError('DMA_STEP_MISSING', `Step ${step} (bank ${bank}) was not submitted or already retired`);
    const buf = this.banks[bank];
    return Array.from({ length: this.bankBatch[bank] }, (_, b) => {
      const base = sliceOffset(b, layer, this.spec);
      return Float64Array.from({ length: this.spec.dim }, (_, j) => f32FromBf16Bits(u16le(buf, base + j * 2)) * this.lay.embedScale);
    });
  }

  releaseStep(step) {
    const bank = step & 1;
    if (!this.owns(step)) throw new PleError('DMA_RELEASE_MISMATCH', `Cannot release unowned step ${step} on bank ${bank}`);
    this.inFlight[bank] = false;
    this.bankStep[bank] = null;
    this.bankBatch[bank] = 0;
  }
}

// Illustrated schedule inside one decode step (fractions of a step). Only the ORDER is the
// repo's: submit(s+1), then layers 0..34 of step s, then release(s).
const READ_FROM = 0.04;
const READ_TO = 0.93;
const RELEASE_AT = 0.95;
const GATHER_SPAN = 0.55; // how long the animation takes to show a gather landing

export function createSim({ seed = 0x51170c, batch = 11, spec = SPEC } = {}) {
  const table = new HostTable(spec);
  const st = new Streamer(table);
  const rand = mulberry32(seed);
  const L = spec.layers;
  const sim = { streamer: st, table, clock: 0, step: 0, ev: 0, n: batch, layer: -1, maxDiff: 0, refused: 0, envelope: null, log: [], faults: [], batches: new Map() };
  // Events of one step: 0 = submit(s+1), 1..L = await_layer(s, ev-1), L+1 = release(s), L+2 = step ends.
  const evTime = (ev) => (ev === 0 ? 0 : ev <= L ? READ_FROM + ((READ_TO - READ_FROM) * (ev - 0.5)) / L : ev === L + 1 ? RELEASE_AT : 1);

  function submit(step) {
    if (!sim.batches.has(step)) sim.batches.set(step, Array.from({ length: sim.n }, () => 1 + Math.floor(rand() * (spec.vocab - 1))));
    const env = st.submitGather(step, sim.batches.get(step)); // throws DMA_BANK_HAZARD on a busy bank
    sim.envelope = env;
    sim.log.push({ step, bank: env.bank, n: env.batch, t0: sim.clock, t1: null });
    if (sim.log.length > 12) sim.log.shift();
  }

  function fire(s, ev) {
    if (ev === 0) {
      if (s === 0 && !st.owns(0)) submit(0); // prime step 0 into bank 0
      if (!st.owns(s + 1)) submit(s + 1); // next step's rows go to the opposite bank
    } else if (ev <= L) {
      const staged = st.awaitLayer(s, ev - 1);
      const direct = table.lookupLayerSync(sim.batches.get(s), ev - 1);
      for (let b = 0; b < staged.length; b += 1) for (let j = 0; j < spec.dim; j += 1) sim.maxDiff = Math.max(sim.maxDiff, Math.abs(staged[b][j] - direct[b][j]));
      sim.layer = ev - 1;
    } else if (ev === L + 1) {
      st.releaseStep(s);
      sim.entryOf(s).t1 = sim.clock;
      sim.batches.delete(s);
      sim.layer = -1;
    }
  }

  sim.entryOf = (step) => sim.log.filter((e) => e.step === step).pop() || null;
  sim.advance = (d) => {
    const target = sim.clock + d;
    for (;;) {
      const t = sim.step + evTime(sim.ev);
      if (t > target) break;
      sim.clock = t;
      fire(sim.step, sim.ev);
      sim.ev += 1;
      if (sim.ev > L + 2) {
        sim.ev = 0;
        sim.step += 1;
      }
    }
    sim.clock = target;
  };
  /**
   * Submit a later step's gather too early, into a bank that is still in flight: step s+2
   * while step s is being read (the repo's negative control: submit 0, 1, 2 with no release),
   * or step s+3 in the short gap after step s has released.
   */
  sim.injectEarlyGather = () => {
    const step = sim.step + (st.owns(sim.step) ? 2 : 3);
    const ids = Array.from({ length: sim.n }, () => 1 + Math.floor(rand() * (spec.vocab - 1)));
    try {
      st.submitGather(step, ids);
      throw new Error('unreachable: the target bank is in flight');
    } catch (err) {
      sim.refused += 1;
      sim.faults.push({ t: sim.clock, step, bank: step & 1, ids, code: err.code, detail: err.detail, holder: st.bankStep[step & 1] });
      if (sim.faults.length > 8) sim.faults.shift();
      return err;
    }
  };
  return sim;
}

const fmtInt = (x) => Math.round(x).toLocaleString('en-US');
const PREROLL = 3.4; // start mid-step so the first frame already shows a gather and a read
const STEP_SECONDS = 3.6; // illustrative pace, not a measured duration
const FAULT_SHOW = 0.7; // steps a refusal stays on screen

export default function mount(root) {
  root.textContent = '';
  const accent = accentOf(root);
  const LAY = layoutOf(SPEC);
  const F10 = '10px "JetBrains Mono", monospace';
  const F11 = '500 11px "JetBrains Mono", monospace';
  const sim = createSim();
  sim.advance(PREROLL);
  let playing = true;
  let stepBudget = 0;
  let faultMuted = false; // a batch change while paused replaces the refusal message

  const bar = controls(root, true);
  const playBtn = button(bar, { label: 'Pause', onClick: () => (reducedMotion() ? nextLayer() : setPlaying(!playing)) });
  button(bar, { label: 'Step', title: 'Advance one decode step', onClick: stepOnce });
  button(bar, { label: 'Reuse busy bank', title: 'Submit the gather for step s+2 now, before step s has released its bank', onClick: injectFault });
  slider(bar, { label: 'batch', min: 1, max: SPEC.maxBatch, value: 11, format: (v) => `${v} row${v === 1 ? '' : 's'}`, onChange: (v) => { sim.n = v; faultMuted = true; loop.kick(); } });
  const view = canvas2d(stage(root), {
    aspect: 0.47,
    minHeight: 300,
    maxHeight: 316,
    label: 'Diagram of ping-pong staging. A strip stands for the 4.375 GiB embedding table in host memory. Below it are two staging banks of 16 slots each, either side of a ruler of 35 layers, and a timeline of each bank’s busy flag. Rows are copied from the table into one bank while the layers read the other bank slice by slice.',
  });
  const out = readouts(root, [
    { key: 'bank', label: 'gather bank' },
    { key: 'moved', label: 'n × 17,920 B' },
    { key: 'ratioStep', label: 'table ÷ step' },
    { key: 'offset', label: 'slice offset' },
    { key: 'parity', label: 'staged − ref' },
  ]);
  out.node.style.gridTemplateColumns = 'repeat(auto-fit, minmax(100px, 1fr))';
  const note = statusLine(root);

  function setPlaying(on) {
    playing = on;
    stepBudget = 0;
    playBtn.textContent = reducedMotion() ? 'Next layer' : on ? 'Pause' : 'Play';
    loop.kick();
  }
  function stepOnce() {
    setPlaying(false);
    if (reducedMotion()) sim.advance(1);
    else stepBudget = 1;
    loop.kick();
  }
  /** Reduced motion: advance to the next layer read (one event of the step's schedule). */
  function nextLayer() {
    setPlaying(false);
    sim.advance((READ_TO - READ_FROM) / SPEC.layers);
    loop.kick();
  }
  function injectFault() {
    faultMuted = false;
    sim.injectEarlyGather();
    loop.kick();
  }

  function text(str, x, y, color, align = 'left', font = F10) {
    const { ctx } = view;
    ctx.font = font;
    ctx.textAlign = align;
    ctx.fillStyle = color;
    ctx.fillText(str, x, y);
  }

  function draw() {
    const { ctx, width: w, height: h } = view;
    const st = sim.streamer;
    const s = sim.step;
    const narrow = w < 460;
    const pad = narrow ? 10 : 14;
    const sx = pad;
    const sw = w - 2 * pad;
    const sy = 33;
    const sh = 18;
    const spineW = narrow ? 32 : 50;
    const bw = (sw - spineW) / 2 - 4;
    const cw = bw / SPEC.maxBatch;
    const by = sy + sh + (narrow ? 36 : 42);
    const tlH = 64;
    const bh = h - by - 32 - tlH;
    const sliceH = bh / SPEC.layers;
    const bankX = [sx, sx + sw - bw];
    const cx = sx + sw / 2;
    const fault = sim.faults.length && sim.clock - sim.faults[sim.faults.length - 1].t < FAULT_SHOW ? sim.faults[sim.faults.length - 1] : null;
    const faultAlpha = fault ? clamp((FAULT_SHOW - (sim.clock - fault.t)) / 0.2, 0, 1) : 0;
    const tokenX = (id) => sx + 1 + (id / SPEC.vocab) * (sw - 2);
    ctx.clearRect(0, 0, w, h);
    ctx.lineWidth = 1;
    ctx.setLineDash([]);

    // Host table strip, and the staging area drawn to the same scale (it is sub-pixel).
    text(narrow ? 'HOST RAM · PLE TABLE' : 'HOST RAM · PLE TABLE · 262,144 rows × 17,920 B', sx, 13, INK.lo);
    text(narrow ? '4.375 GiB' : `${fmtInt(LAY.tableBytes)} B = ${LAY.tableBytes / 2 ** 30} GiB`, sx + sw, 13, INK.mid, 'right');
    const scalePx = (sw * LAY.stageBytes) / LAY.tableBytes;
    ctx.fillStyle = accent;
    ctx.fillRect(sx, 20, 1, 9);
    text(`both banks at this scale: ${scalePx.toFixed(2)} px${narrow ? '' : ' (the tick is drawn 1 px wide)'}`, sx + 6, 28, INK.lo);
    if (!narrow) text(`1 / ${fmtInt(LAY.tableBytes / LAY.stageBytes)} of the table`, sx + sw, 28, INK.lo, 'right');
    ctx.fillStyle = rgba(accent, 0.05);
    ctx.fillRect(sx, sy, sw, sh);
    ctx.strokeStyle = 'rgba(148,163,184,0.11)';
    ctx.beginPath();
    for (let x = sx + 4; x < sx + sw - 1; x += 4) {
      ctx.moveTo(x + 0.5, sy + 3);
      ctx.lineTo(x + 0.5, sy + sh - 3);
    }
    ctx.stroke();
    ctx.strokeStyle = INK.line;
    ctx.strokeRect(sx + 0.5, sy + 0.5, sw - 1, sh - 1);

    // Layer ruler between the banks.
    for (let l = 0; l < SPEC.layers; l += 1) {
      const y = Math.round(by + (l + 0.5) * sliceH) + 0.5;
      const half = (l % 5 === 0 ? 7 : 4) * (narrow ? 0.75 : 1);
      ctx.strokeStyle = l === sim.layer ? accent : l < sim.layer ? rgba(accent, 0.45) : 'rgba(148,163,184,0.34)';
      ctx.lineWidth = l === sim.layer ? 2 : 1;
      ctx.beginPath();
      ctx.moveTo(cx - half, y);
      ctx.lineTo(cx + half, y);
      ctx.stroke();
    }
    ctx.lineWidth = 1;
    text(sim.layer >= 0 ? `L${sim.layer}` : 'L–', cx, by - 6, sim.layer >= 0 ? accent : INK.lo, 'center', F11);
    if (!narrow) text(`of ${SPEC.layers}`, cx, by + bh + 14, INK.lo, 'center');

    for (let b = 0; b < 2; b += 1) {
      const x0 = bankX[b];
      const busy = st.inFlight[b];
      const k = st.bankStep[b];
      const n = st.bankBatch[b];
      const entry = busy ? sim.entryOf(k) : null;
      const gRaw = entry ? (sim.clock - entry.t0) / GATHER_SPAN : 0;
      const g = clamp(gRaw, 0, 1);
      const reading = busy && k === s && sim.layer >= 0;
      const ids = busy ? sim.batches.get(k) : [];
      const sent = (i) => clamp((g - (0.6 * i) / n) / 0.4, 0, 1); // slot i's share of the gather animation

      // Slots: one column per batch slot, 35 layer slices top to bottom (the bank is slot-major).
      for (let i = 0; i < SPEC.maxBatch; i += 1) {
        const x = x0 + i * cw;
        const on = busy && i < n;
        ctx.strokeStyle = on ? rgba(accent, 0.5) : INK.line;
        ctx.strokeRect(Math.round(x) + 1.5, by + 0.5, Math.max(2, Math.round(cw) - 3), bh - 1);
        if (!on) continue;
        const fill = clamp((sent(i) - 0.35) / 0.65, 0, 1);
        const ix = Math.round(x) + 2.5;
        const iw = Math.max(1, Math.round(cw) - 5);
        ctx.fillStyle = rgba(accent, 0.14);
        ctx.fillRect(ix, by + 1, iw, (bh - 2) * fill);
        if (fill > 0 && fill < 1) {
          ctx.fillStyle = rgba(accent, 0.95);
          ctx.fillRect(ix, by + (bh - 2) * fill, iw, 1.5);
        }
        if (reading) {
          ctx.fillStyle = rgba(accent, 0.22);
          ctx.fillRect(ix, by + 1, iw, sim.layer * sliceH);
          ctx.fillStyle = INK.hi;
          ctx.fillRect(ix, by + sim.layer * sliceH, iw, Math.max(2, sliceH));
        }
      }

      ctx.globalCompositeOperation = 'lighter';
      if (reading) {
        // Layer l is the same 512-byte slice of every occupied slot, handed to layer l.
        const y = by + (sim.layer + 0.5) * sliceH;
        const inner = b === 0 ? x0 + bw : x0;
        for (const [lw, a] of [[5, 0.16], [1, 0.85]]) {
          ctx.strokeStyle = rgba(accent, a);
          ctx.lineWidth = lw;
          ctx.beginPath();
          ctx.moveTo(x0 + 2, y);
          ctx.lineTo(x0 + n * cw - 2, y);
          ctx.moveTo(b === 0 ? x0 + n * cw : inner, y);
          ctx.lineTo(b === 0 ? cx - 9 : cx + 9, y);
          ctx.stroke();
        }
        ctx.lineWidth = 1;
      }
      // Gather beams: table row -> slot, for the rows of the step this bank holds.
      const beamAlpha = gRaw < 1 ? 1 : clamp(1 - (gRaw - 1) * 3, 0, 1);
      for (let i = 0; i < n; i += 1) {
        const xa = tokenX(ids[i]);
        const xb = x0 + (i + 0.5) * cw;
        const ya = sy + sh;
        const ym = (ya + by) / 2;
        const p = clamp(sent(i) / 0.4, 0, 1);
        ctx.strokeStyle = rgba(accent, 0.25 + 0.6 * beamAlpha);
        ctx.beginPath();
        ctx.moveTo(xa, sy + 1);
        ctx.lineTo(xa, ya - 1);
        ctx.stroke();
        if (beamAlpha <= 0 || sent(i) <= 0) continue;
        ctx.strokeStyle = rgba(accent, 0.5 * beamAlpha);
        ctx.beginPath();
        ctx.moveTo(xa, ya);
        ctx.bezierCurveTo(xa, ym, xb, ym, xb, by);
        ctx.stroke();
        if (p < 1) {
          const q = 1 - p;
          const hx = q * q * q * xa + 3 * q * q * p * xa + 3 * q * p * p * xb + p * p * p * xb;
          const hy = q * q * q * ya + 3 * q * q * p * ym + 3 * q * p * p * ym + p * p * p * by;
          ctx.fillStyle = rgba(accent, 0.35);
          ctx.fillRect(hx - 3, hy - 3, 6, 6);
          ctx.fillStyle = INK.hi;
          ctx.fillRect(hx - 1, hy - 1, 2, 2);
        }
      }
      ctx.globalCompositeOperation = 'source-over';

      // Bank caption: busy lamp, role, byte offset inside the staging area.
      const hot = fault && fault.bank === b;
      const fy = by + bh + 14;
      ctx.beginPath();
      ctx.arc(x0 + 4, fy - 3.5, 3, 0, Math.PI * 2);
      ctx.fillStyle = hot ? INK.bad : busy ? accent : 'transparent';
      ctx.strokeStyle = hot ? INK.bad : busy ? accent : INK.lo;
      ctx.fill();
      ctx.stroke();
      text(`BANK ${b}`, x0 + 12, fy, INK.mid, 'left', F11);
      const role = !busy ? 'free' : k === s ? `read s${k}` : g < 1 ? `gather s${k}` : `staged s${k}`;
      text(role, x0 + bw, fy, busy ? accent : INK.lo, 'right');
      text(narrow ? `+${fmtInt(LAY.bankOffsets[b])} B` : `offset ${fmtInt(LAY.bankOffsets[b])} B · 16 × 17,920 B`, x0, fy + 13, INK.lo);
      text(`busy=${busy ? 1 : 0}`, x0 + bw, fy + 13, hot ? INK.bad : INK.lo, 'right');
    }

    // A refused gather: the rows never reach the busy bank.
    if (fault) {
      const x0 = bankX[fault.bank];
      ctx.globalAlpha = faultAlpha * 0.75;
      ctx.strokeStyle = INK.bad;
      ctx.setLineDash([3, 3]);
      fault.ids.forEach((id, i) => {
        const xa = tokenX(id);
        const xb = x0 + (i + 0.5) * cw;
        const ym = (sy + sh + by) / 2;
        ctx.beginPath();
        ctx.moveTo(xa, sy + sh);
        ctx.bezierCurveTo(xa, ym, xb, ym, xb, by - 7);
        ctx.stroke();
      });
      ctx.setLineDash([]);
      ctx.globalAlpha = faultAlpha;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x0 - 1.5, by - 3.5, bw + 3, bh + 7);
      ctx.lineWidth = 1;
      const bwid = Math.min(bw - 6, 112);
      ctx.fillStyle = 'rgba(4,6,13,0.9)';
      ctx.fillRect(x0 + bw / 2 - bwid / 2, by + bh / 2 - 19, bwid, 38);
      ctx.strokeRect(x0 + bw / 2 - bwid / 2 + 0.5, by + bh / 2 - 18.5, bwid - 1, 37);
      text('REFUSED', x0 + bw / 2, by + bh / 2 - 3, INK.bad, 'center', F11);
      text(fault.code, x0 + bw / 2, by + bh / 2 + 11, INK.bad, 'center');
      ctx.globalAlpha = 1;
    }

    // Timeline of the two busy flags (from the model's own submit / release log).
    const ty = h - tlH + 12;
    const span = narrow ? 3.3 : 5;
    const tx = sx + 13;
    const tw = sw - 13;
    const t0 = sim.clock - span * 0.84;
    const X = (t) => tx + ((t - t0) / span) * tw;
    const xNow = X(sim.clock);
    text(narrow ? 'BUSY FLAGS OVER TIME · illustrated' : 'BUSY FLAG OF EACH BANK OVER TIME · illustrated timing', sx, ty, INK.lo);
    for (let b = 0; b < 2; b += 1) {
      const ly = ty + 7 + b * 15;
      text(String(b), sx, ly + 9, INK.lo);
      ctx.fillStyle = 'rgba(148,163,184,0.06)';
      ctx.fillRect(tx, ly, tw, 12);
      for (const e of sim.log) {
        if (e.bank !== b) continue;
        const a = Math.max(tx, X(e.t0));
        const z = Math.min(xNow, X(e.t1 === null ? sim.clock : e.t1));
        if (z <= a) continue;
        ctx.fillStyle = rgba(accent, 0.13);
        ctx.fillRect(a, ly, z - a, 12);
        const r = Math.max(a, X(e.step)); // the read of step k starts when step k starts
        if (z > r) {
          ctx.fillStyle = rgba(accent, 0.34);
          ctx.fillRect(r, ly, z - r, 12);
        }
        ctx.strokeStyle = rgba(accent, 0.55);
        ctx.strokeRect(a + 0.5, ly + 0.5, Math.max(1, z - a - 1), 11);
        if (z - a > 30) text(`s${e.step}`, a + 4, ly + 9.5, INK.hi);
      }
      for (const f of sim.faults) {
        const x = X(f.t);
        if (f.bank !== b || x < tx + 4) continue;
        ctx.strokeStyle = INK.bad;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(x - 4, ly + 2);
        ctx.lineTo(x + 4, ly + 10);
        ctx.moveTo(x + 4, ly + 2);
        ctx.lineTo(x - 4, ly + 10);
        ctx.stroke();
        ctx.lineWidth = 1;
      }
    }
    ctx.strokeStyle = INK.hi;
    ctx.beginPath();
    ctx.moveTo(Math.round(xNow) + 0.5, ty + 3);
    ctx.lineTo(Math.round(xNow) + 0.5, ty + 38);
    ctx.stroke();
    text('now', xNow + 5, ty, INK.mid);
    text(narrow ? `n=${sim.n}` : `next: ${sim.n} rows`, xNow + 6, ty + 16.5 + (s & 1) * 15, accent);
    text(narrow ? 'pale: staged · bright: being read' : 'pale: gathered and waiting · bright: being read by the layers · ×: refused gather', sx, ty + 49, INK.lo);
  }

  function report() {
    const st = sim.streamer;
    const env = sim.envelope;
    const s = sim.step;
    const readBank = s & 1;
    out.set('bank', `s${env.step} → ${env.bank}`, 'acc');
    out.set('moved', `${fmtInt(transferBytes(sim.n))} B`); // the next gather, so the slider answers at once
    out.set('ratioStep', `${fmtInt(LAY.tableBytes / transferBytes(sim.n))}×`);
    out.set('offset', sim.layer >= 0 && st.owns(s) ? `${fmtInt(sliceOffset(st.bankBatch[readBank] - 1, sim.layer))} B` : '—');
    out.set('parity', `|Δ| = ${sim.maxDiff}`, sim.maxDiff === 0 ? 'ok' : 'bad');
    if (stepBudget > 0) return; // do not rewrite the live region mid-transition

    const fault = sim.faults[sim.faults.length - 1];
    const bytes = fmtInt(transferBytes(sim.n));
    let html;
    if (fault && !faultMuted && sim.clock - fault.t < FAULT_SHOW) {
      html = `<span class="bad">${fault.code}</span>: “${fault.detail}”. Refused before any byte was copied, so step ${fault.holder}’s rows stay intact.`;
    } else if (playing) {
      html = `Layers read one bank while the next ${sim.n} row${sim.n === 1 ? '' : 's'} (${bytes} B) fill the other: <span class="acc">bank = step mod 2</span>. Pace illustrated; repo estimate ${dmaTimeUs(sim.n).toFixed(2)} µs at an assumed 16 GB/s.`;
    } else {
      const next = st.owns(s + 1) ? `bank ${(s + 1) & 1} holds step ${s + 1} (${st.bankBatch[(s + 1) & 1]} row${st.bankBatch[(s + 1) & 1] === 1 ? '' : 's'})` : `bank ${(s + 1) & 1} is free`;
      const last = st.bankBatch[readBank] - 1;
      const cur = !st.owns(s) ? `bank ${readBank} released` : sim.layer < 0 ? `bank ${readBank} about to be read` : `layer ${sim.layer} reads bank ${readBank}; slot ${last}’s slice is at (${last}·8960 + ${sim.layer}·256)·2 = ${fmtInt(sliceOffset(last, sim.layer))} B`;
      html = `Paused in step <span class="acc">${s}</span>: ${cur}; ${next}. Next gathers take ${sim.n} row${sim.n === 1 ? '' : 's'}.`;
    }
    note.set(html);
  }

  const loop = animate(root, (t, dt) => {
    if (dt > 0 && stepBudget > 0) {
      const d = Math.min(stepBudget, dt / 1.3);
      sim.advance(d);
      stepBudget -= d;
    } else if (dt > 0 && playing) sim.advance(dt / STEP_SECONDS);
    draw();
    report();
  });
  if (reducedMotion()) setPlaying(false);

  return {
    get sim() {
      return sim;
    },
    destroy() {
      loop.stop();
      view.destroy();
    },
  };
}
