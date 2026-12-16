// The canary and the controller: silisense's loop from in-kernel bit-error check to the
// exact-rational three-tier hysteresis controller. Exact controller logic, scripted faults.
//
// Followed from the silisense repository:
//   - silisense/razor.py: a16_secded_syndrome / a16_encode_lsb16 / a16_secded_classify (masks FFFF,
//     AAAA, CCCC, F0F0, FF00; odd syndrome = single error at lane (s >> 1) & 15, even non-zero =
//     double error), a16_inline_secded_step (heal the LSB, then folded parity, rotated plane
//     b = epoch & 3 and CRC-16-CCITT on the healed block, all skipped after a double error),
//     RazorCanary64 ('<16I'), HoloSphereRazorController.step_epoch (Q16-floored EWMA, tiers, hold,
//     warm-up, latch), WeftHolonomyRollbackBuffer + cayley_su2_q (chunk-32 checkpoint, 16-byte
//     snapshot), compare_nvml_vs_razor_latency_q, and the block built in run_razor_selftest().
//   - include/razor_abi_4byte_sys.h: field order and offsets of the 64-byte record, the layout of
//     the diagnostic word, and the emitter that issues bus writes only on fault cycles.
// Chosen for the demo, not taken from the repo: the fault sequence (scripted, plus whatever the
// reader injects), which token / lane / bit each fault hits (seeded), one fault type per epoch, a
// health snapshot that always passes, lane group 0 in the diagnostic word, 8 epochs per second of
// playback, and how the rollback buffer is driven (the repo test's per-token increments; chunk
// commits stop at the first double-bit or upper-bit fault of an epoch until the controller polls).
// Simplified: the rotation state is advanced in float64 here (the repo uses exact rationals and
// packs the checkpoint to four float32), faults do not perturb it, and the scalar accumulator the
// buffer also checkpoints is left out. The four hysteresis words of the record are shown with the
// controller's values; in the repo the controller reports them in its step result.

import { accentOf, animate, button, canvas2d, clamp, controls, el, INK, mulberry32, qmul, reducedMotion, rgba, segmented, stage, statusLine } from '../lib/kit.js';

// ── [16,11,4] check and upper-bit closure (razor.py section 1) ───────────────────────

export const MASKS = [0xffff, 0xaaaa, 0xcccc, 0xf0f0, 0xff00];
export const DATA_POSITIONS = [3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15];

const parity = (v) => {
  let p = 0;
  for (let w = v; w; w &= w - 1) p ^= 1;
  return p;
};

export const syndrome16 = (w16) => MASKS.reduce((s, m, k) => s | (parity(w16 & m) << k), 0);

export function encodeLsb16(data11) {
  let w = 0;
  DATA_POSITIONS.forEach((pos, k) => {
    if ((data11 >> k) & 1) w |= 1 << pos;
  });
  [1, 2, 4, 8].forEach((pos, k) => {
    if (parity(w & MASKS[k + 1])) w |= 1 << pos;
  });
  return parity(w) ? w | 1 : w;
}

export function classify(s) {
  if (s === 0) return { kind: 'CLEAN', lane: null };
  return s & 1 ? { kind: 'SEC', lane: (s >> 1) & 15 } : { kind: 'DED', lane: null };
}

/** Nibbles are kept as unsigned 4-bit patterns of the signed weights in [-8, 7]. */
export const extractPlane = (nibs, p) => nibs.reduce((w, v, lane) => w | ((((v & 15) >> p) & 1) << lane), 0);
export const planeSyndromes4 = (nibs) => [0, 1, 2, 3].map((p) => syndrome16(extractPlane(nibs, p)));
export const foldedUpperParity = (nibs) => nibs.reduce((a, v) => a ^ ((((v & 15) >> 1) ^ ((v & 15) >> 2) ^ ((v & 15) >> 3)) & 1), 0);

export function crc16ccitt(nibs) {
  let crc = 0xffff;
  for (let i = 0; i < 8; i += 1) {
    crc ^= ((((nibs[2 * i] & 15) << 4) | (nibs[2 * i + 1] & 15)) << 8);
    for (let k = 0; k < 8; k += 1) crc = crc & 0x8000 ? ((crc << 1) ^ 0x1021) & 0xffff : (crc << 1) & 0xffff;
  }
  return crc;
}

export const flipBit = (nibs, lane, bit) => nibs.map((v, i) => (i === lane ? (v & 15) ^ (1 << bit) : v & 15));

/** a16_inline_secded_step. `checks` adds each guard's own verdict: true fired, false passed, null not run. */
export function inlineSecdedStep(nibs, { crc = null, fold = null, planeSynds = null, epoch = 0 } = {}) {
  const rotatedPlane = epoch & 3;
  const syndrome = syndrome16(extractPlane(nibs, 0));
  const { kind, lane } = classify(syndrome);
  const healed = nibs.map((v) => v & 15);
  if (kind === 'SEC') healed[lane] ^= 1;
  const secDelta = kind === 'SEC' ? 1 : 0;
  const dedDelta = kind === 'DED' ? 1 : 0;
  const checks = { fold: null, rot: null, crc: null };
  if (!dedDelta) {
    if (fold !== null) checks.fold = foldedUpperParity(healed) !== fold;
    if (planeSynds !== null && rotatedPlane > 0) checks.rot = syndrome16(extractPlane(healed, rotatedPlane)) !== planeSynds[rotatedPlane];
    if (crc !== null) checks.crc = crc16ccitt(healed) !== crc;
  }
  const nonLsbDelta = checks.fold || checks.rot || checks.crc ? 1 : 0;
  return { status: nonLsbDelta ? 'NON_LSB_FAULT' : kind, syndrome, rotatedPlane, fixedLane: lane, healed, secDelta, dedDelta, nonLsbDelta, checks };
}

/** The clean 16-lane block of run_razor_selftest(): LSB plane = encode(0x5A3), upper bits from (i % 7) - 3. */
export function selftestBlock() {
  const lsb = encodeLsb16(0x5a3);
  return Array.from({ length: 16 }, (_, i) => ((((i % 7) - 3) & ~1) | ((lsb >> i) & 1)) & 15);
}

/** The repo's exhaustive enumeration, re-run (used by the Node check; the page shows the fixed numbers). */
export function coverage() {
  const clean = selftestBlock();
  const ref = { crc: crc16ccitt(clean), fold: foldedUpperParity(clean), planeSynds: planeSyndromes4(clean) };
  const out = { sec: 0, ded: 0, lsbMissed: 0, fold: 0, crc: 0, rot: [0, 0, 0, 0], union: new Set() };
  for (let i = 0; i < 16; i += 1) {
    const r = inlineSecdedStep(flipBit(clean, i, 0), { crc: ref.crc });
    if (r.status === 'SEC' && r.fixedLane === i && r.healed.every((v, k) => v === clean[k])) out.sec += 1;
    for (let j = i + 1; j < 16; j += 1) if (inlineSecdedStep(flipBit(flipBit(clean, i, 0), j, 0)).status === 'DED') out.ded += 1;
    for (let bp = 1; bp <= 3; bp += 1) {
      const cu = flipBit(clean, i, bp);
      if (inlineSecdedStep(cu).status === 'CLEAN') out.lsbMissed += 1;
      if (inlineSecdedStep(cu, { fold: ref.fold }).nonLsbDelta) out.fold += 1;
      if (inlineSecdedStep(cu, { crc: ref.crc }).nonLsbDelta) out.crc += 1;
      for (let ep = 0; ep < 4; ep += 1) {
        if (inlineSecdedStep(cu, { planeSynds: ref.planeSynds, epoch: ep }).nonLsbDelta) {
          out.rot[ep] += 1;
          out.union.add(i * 4 + bp);
        }
      }
    }
  }
  return { ...out, union: out.union.size };
}

// ── 64-byte record (razor_abi_4byte_sys.h) ───────────────────────────────────────────

export const FIELDS = ['sec_count', 'ded_count', 'epoch', 'rollback_token', 'non_lsb_canary', 'last_syndrome', 'ewma_ber_q16', 'clean_streak', 'hold_remaining', 'ded_latch_remaining'];
export const KERNEL_WORDS = [0, 1, 4, 5]; // what the kernel's emitter touches, and only on fault cycles
export const diagWord = (plane, laneGrp, isDed, synd) => ((plane << 10) | (laneGrp << 8) | (isDed << 5) | (synd & 0x1f)) >>> 0;

export function packCanary(words) {
  const buf = new Uint8Array(64);
  const dv = new DataView(buf.buffer);
  words.slice(0, 10).forEach((w, i) => dv.setUint32(4 * i, w >>> 0, true));
  return buf;
}

// ── Three-tier epoch controller (HoloSphereRazorController.step_epoch, default parameters) ──

export const CTRL = { epochTokens: 256, thrQ16: 512, secStep: 2, hold: 4, clean: 16, latch: 64, margin0: 40, marginMin: 0, marginMax: 100, cap0: 100, capMin: 70, down: 2, capStep: 1, up1: 12, up2: 25, cool1: 0.5, cool2: 2 };

export const newController = () => ({ prevSec: 0, prevDed: 0, prevNonLsb: 0, epoch: 0, q16: 0, streak: 0, hold: 0, latch: 0, margin: CTRL.margin0, cap: CTRL.cap0 });

/** One epoch poll. `canary` carries the monotonic counters {sec, ded, nonLsb}. */
export function stepEpoch(c, canary, healthy = true) {
  const secDelta = canary.sec - c.prevSec;
  const dedDelta = canary.ded - c.prevDed;
  const nonLsbDelta = canary.nonLsb - c.prevNonLsb;
  if (secDelta < 0 || dedDelta < 0 || nonLsbDelta < 0) throw new Error('canary counter regressed');
  c.prevSec = canary.sec;
  c.prevDed = canary.ded;
  c.prevNonLsb = canary.nonLsb;
  // e <- floor_Q16((31/32) e + (1/32)(sec / 256)), on integers: floor((31 * 256 * q + 65536 * sec) / 8192)
  c.q16 = Math.min(0xffffffff, Math.floor((31 * 256 * c.q16 + 65536 * secDelta) / 8192));
  c.epoch += 1;
  let tier = 0;
  let action;
  let cooldown = CTRL.cool1;
  if (dedDelta > 0 || nonLsbDelta > 0) {
    tier = 2;
    action = 'TIER2_DED_ROLLBACK_LATCH64';
    c.margin = Math.min(CTRL.marginMax, c.margin + CTRL.up2);
    c.cap = Math.max(CTRL.capMin, c.cap - CTRL.capStep);
    c.streak = 0;
    c.hold = Math.max(c.hold, CTRL.hold);
    c.latch = CTRL.latch;
    cooldown = CTRL.cool2;
  } else if (secDelta >= CTRL.secStep || c.q16 >= CTRL.thrQ16) {
    tier = 1;
    action = 'TIER1_SEC_STEP_UP_HOLD4';
    c.margin = Math.min(CTRL.marginMax, c.margin + CTRL.up1);
    c.streak = 0;
    c.hold = CTRL.hold;
    if (c.latch > 0) c.latch = CTRL.latch;
  } else if (secDelta > 0) {
    tier = 1;
    action = 'TIER1_SEC_DEADBAND_HOLD';
    c.streak = 0;
    if (c.latch > 0) c.latch = CTRL.latch;
  } else {
    c.streak += 1;
    if (c.latch > 0) c.latch -= 1;
    if (c.hold > 0) c.hold -= 1;
    if (c.latch > 0) action = 'TIER0_HOLD_DED_LATCH';
    else if (c.hold > 0) action = 'TIER0_HOLD_MIN_DWELL';
    else if (!healthy) action = 'TIER0_NOMINAL_HOLD_HEALTH_GATE';
    else if (c.streak < CTRL.clean) {
      action = 'TIER0_HOLD_CLEAN_WARMUP';
      cooldown = 0;
    } else {
      action = 'TIER0_NOMINAL_RAZOR_DESCENT';
      c.margin = Math.max(CTRL.marginMin, c.margin - CTRL.down);
      c.cap = Math.max(CTRL.capMin, c.cap - CTRL.capStep);
      c.streak = 0;
      c.hold = CTRL.hold;
      cooldown = 0;
    }
  }
  return { tier, action, secDelta, dedDelta, nonLsbDelta, cooldown, margin: c.margin, cap: c.cap, q16: c.q16, streak: c.streak, hold: c.hold, latch: c.latch };
}

// ── Chunk-32 rollback buffer (WeftHolonomyRollbackBuffer) ────────────────────────────

export function cayley(wx, wy, wz) {
  const n2 = wx * wx + wy * wy + wz * wz;
  const d = 1 + n2;
  return [(1 - n2) / d, (2 * wx) / d, (2 * wy) / d, (2 * wz) / d];
}

export const demoIncrement = (t) => [((t % 5) - 2) / 7, ((t % 3) - 1) / 5, 1 / 4]; // the repo test's tokens_w
export const newWeft = () => ({ t: 0, u: [1, 0, 0, 0], ckT: 0, ckU: [1, 0, 0, 0], rollbacks: 0 });

export function weftStep(b, w, commit = true) {
  if (commit && b.t % 32 === 0) {
    b.ckT = b.t;
    b.ckU = b.u;
  }
  b.u = qmul(b.u, cayley(w[0], w[1], w[2]));
  b.t += 1;
}

export function weftRollback(b) {
  const rewound = b.t - b.ckT;
  b.t = b.ckT;
  b.u = b.ckU;
  b.rollbacks += 1;
  return { token: b.ckT, rewound, bytes: 16 };
}

export function packPi16(u) {
  const buf = new Uint8Array(16);
  const dv = new DataView(buf.buffer);
  u.forEach((v, i) => dv.setFloat32(4 * i, v, true));
  return buf;
}

// ── Blind window (compare_nvml_vs_razor_latency_q), in exact fractions [num, den] ────

const gcd = (a, b) => (b ? gcd(b, a % b) : Math.abs(a));
const fr = (n, d) => [n / gcd(n, d), d / gcd(n, d)];
const fdiv = (a, b) => fr(a[0] * b[1], a[1] * b[0]);
export const fstr = ([n, d]) => (d === 1 ? n.toLocaleString('en-US') : `${n}/${d}`);

export function latency() {
  const nvmlUs = fr(100000, 1);
  const razorUs = fr(100, 3);
  const nvmlHz = fdiv([1000000, 1], nvmlUs);
  const razorHz = fdiv([1000000, 1], razorUs);
  return { nvmlUs, razorUs, speedup: fdiv(nvmlUs, razorUs), nvmlHz, razorHz, nvmlLoopHz: fdiv(nvmlHz, [6, 1]), razorLoopHz: fdiv(razorHz, [6, 1]) };
}

// ── The scripted loop: kernel check -> record -> controller, one 256-token epoch at a time ──

const KEEP = 144;

export function newSim(closure = true) {
  const block = selftestBlock();
  return {
    closure,
    block,
    ref: { crc: crc16ccitt(block), fold: foldedUpperParity(block), planeSynds: planeSyndromes4(block) },
    ctrl: newController(),
    canary: { sec: 0, ded: 0, nonLsb: 0, lastSynd: 0 },
    weft: newWeft(),
    hist: [],
    lastFault: null,
  };
}

/** Which tokens of epoch `e` carry a fault, and which bits flip. Seeded: the same for every visitor. */
export function faultTokens(e, fault) {
  const rnd = mulberry32((0x51ce5e ^ Math.imul(e + 1, 0x9e3779b1)) >>> 0);
  const pick = (n) => Math.floor(rnd() * n);
  if (fault.type === 'sec') {
    const toks = Array.from({ length: 256 }, (_, i) => i);
    const out = [];
    for (let i = 0; i < fault.count; i += 1) {
      const j = i + pick(256 - i);
      [toks[i], toks[j]] = [toks[j], toks[i]];
      out.push({ token: toks[i], flips: [[pick(16), 0]] });
    }
    return out.sort((a, b) => a.token - b.token);
  }
  const token = pick(256);
  const lane = pick(16);
  if (fault.type === 'ded') return [{ token, flips: [[lane, 0], [(lane + 1 + pick(15)) % 16, 0]] }];
  return [{ token, flips: [[lane, 1 + pick(3)]] }];
}

export const recordWords = (sim) => [sim.canary.sec, sim.canary.ded, sim.ctrl.epoch, sim.weft.ckT, sim.canary.nonLsb, sim.canary.lastSynd, sim.ctrl.q16, sim.ctrl.streak, sim.ctrl.hold, sim.ctrl.latch, 0, 0, 0, 0, 0, 0];

export function simEpoch(sim, fault = null) {
  const e = sim.ctrl.epoch;
  const guards = sim.closure ? { ...sim.ref, epoch: e } : { epoch: e };
  let busWrites = 0;
  let tier2At = -1;
  let shown = null;
  for (const t of fault ? faultTokens(e, fault) : []) {
    const faulty = t.flips.reduce((blk, [lane, bit]) => flipBit(blk, lane, bit), sim.block);
    const res = inlineSecdedStep(faulty, guards);
    const adds = res.secDelta + res.dedDelta + res.nonLsbDelta;
    sim.canary.sec += res.secDelta;
    sim.canary.ded += res.dedDelta;
    sim.canary.nonLsb += res.nonLsbDelta;
    if (adds) {
      // header emitter: one atomic add per non-zero counter, then one store of the diagnostic word
      sim.canary.lastSynd = diagWord(res.rotatedPlane, 0, res.dedDelta, res.syndrome);
      busWrites += adds + 1;
    }
    if ((res.dedDelta || res.nonLsbDelta) && tier2At < 0) tier2At = t.token;
    shown = { e, type: fault.type, count: fault.count, token: t.token, flips: t.flips, faulty, res };
  }
  for (let k = 0; k < CTRL.epochTokens; k += 1) weftStep(sim.weft, demoIncrement(sim.weft.t), tier2At < 0 || k <= tier2At);
  const out = stepEpoch(sim.ctrl, sim.canary);
  const rollback = out.tier === 2 ? weftRollback(sim.weft) : null;
  const rec = { e, fault: shown, busWrites, rollback, ckT: sim.weft.ckT, silent: !!shown && fault.type === 'upper' && !out.nonLsbDelta, ...out };
  sim.hist.push(rec);
  if (sim.hist.length > KEEP) sim.hist.shift();
  if (shown) sim.lastFault = shown;
  return rec;
}

// ── Instrument ───────────────────────────────────────────────────────────────────────

const WINDOW = 96; // epochs across the strip chart: a full 64-epoch latch fits
const RATE = 8; // playback speed, epochs per second (demo choice)
const QUIET_STOP = 192; // auto-pause after this many epochs without input
const PREROLL = 92;
const SCRIPT = [[26, 'sec', 1], [36, 'sec', 2], [60, 'upper', 1]];
const START = { margin: CTRL.margin0, cap: CTRL.cap0, q16: 0, streak: 0, hold: 0, latch: 0 };
const SHORT = {
  TIER2_DED_ROLLBACK_LATCH64: ['T2 rollback', 'bad'],
  TIER1_SEC_STEP_UP_HOLD4: ['T1 step-up', 'warn'],
  TIER1_SEC_DEADBAND_HOLD: ['T1 deadband', 'warn'],
  TIER0_HOLD_DED_LATCH: ['T0 latch hold', ''],
  TIER0_HOLD_MIN_DWELL: ['T0 dwell hold', ''],
  TIER0_NOMINAL_HOLD_HEALTH_GATE: ['T0 health gate', ''],
  TIER0_HOLD_CLEAN_WARMUP: ['T0 warm-up', ''],
  TIER0_NOMINAL_RAZOR_DESCENT: ['T0 descent', 'acc'],
};
const TAGS_WIDE = ['sec_cnt', 'ded_cnt', 'epoch', 'rb_tok', 'non_lsb', 'synd', 'ewma16', 'streak', 'hold', 'latch'];
const TAGS_NARROW = ['sec', 'ded', 'epoch', 'rbtok', 'nlsb', 'synd', 'ewma', 'strk', 'hold', 'latch'];

const font = (px) => `${px}px "JetBrains Mono", monospace`;
const crisp = (v) => Math.round(v) + 0.5;
const b5 = (s) => s.toString(2).padStart(5, '0');
const num = (n) => n.toLocaleString('en-US');
const hex2 = (b) => b.toString(16).toUpperCase().padStart(2, '0');

export default function mount(root) {
  root.textContent = '';
  const accent = accentOf(root);
  const lat = latency();
  const st = { events: new Map(), closure: true, run: !reducedMotion(), phase: 0, jump: 0, quietFrom: PREROLL };
  const wordPulse = new Float32Array(16).fill(1);
  let faultPulse = 1;
  let snapPulse = 1;
  let sim = null;
  let dirty = true;
  let loop = null;
  let msgAt = -1e9;
  let msgSticky = false;

  const top = controls(root, true);
  top.append(el('span', { class: 'viz-label' }, 'inject'));
  const inject = (type, count) => () => change(() => userEpochs(1, { type, count }));
  button(top, { label: '1-bit LSB', title: 'One token of the next epoch reads the block with one LSB flipped', onClick: inject('sec', 1) });
  button(top, { label: '1-bit ×2', title: 'Two tokens of the next epoch each carry one LSB flip', onClick: inject('sec', 2) });
  button(top, { label: '1-bit ×72', title: '72 of the 256 tokens in the next epoch each carry one LSB flip', onClick: inject('sec', 72) });
  button(top, { label: '2-bit LSB', title: 'One token reads the block with two LSBs flipped', onClick: inject('ded', 1) });
  button(top, { label: 'upper bit', title: 'One token reads the block with one of bits 1..3 flipped', onClick: inject('upper', 1) });

  const stageNode = stage(root);
  const view = canvas2d(stageNode, {
    fill: true,
    label: 'Top: the 16-lane block of 4-bit weights as last checked, with the flipped bit, its syndrome and verdict, and a scrolling lane of injected faults per 256-token epoch. Middle: the 64-byte record as sixteen little-endian 32-bit words. Bottom: the controller over the same epochs, margin as a step plot with the smoothed error rate, clean streak, hold and latch counters, then the 16-byte rollback snapshot and a strip comparing a 100 ms NVML hold with the per-token canary cadence.',
  });
  view.canvas.style.height = '100%';

  const bar = controls(root);
  const runBtn = button(bar, { label: 'Pause', onClick: () => change(() => {
    if (reducedMotion()) userEpochs(1, null);
    else {
      st.run = !st.run;
      st.quietFrom = sim.ctrl.epoch;
      say(st.run ? 'Running at 8 epochs per second (demo speed). Inject a fault any time.' : 'Paused. Each inject button still advances one epoch; “clean ×16” advances sixteen.', false);
    }
  }) });
  button(bar, { label: 'clean ×16', title: 'Advance 16 fault-free epochs (4,096 tokens)', onClick: () => change(() => userEpochs(16, null)) });
  button(bar, { label: 'Reset', title: 'Replay the scripted sequence', onClick: () => change(reset) });
  bar.append(el('span', { class: 'viz-label' }, 'upper-bit checks'));
  segmented(bar, {
    label: 'Folded parity, rotated plane and CRC checks on bits 1 to 3',
    value: 'on',
    options: [{ value: 'on', label: 'on' }, { value: 'off', label: 'off' }],
    onChange: (v) => change(() => {
      st.closure = v === 'on';
      const n = sim.ctrl.epoch;
      replay(n);
      const hit = [...st.events].filter(([e, f]) => e < n && f.type === 'upper').length;
      say(st.closure
        ? `Checks on: the same ${n} epochs replayed with folded parity, rotated plane and CRC-16 armed. ${hit ? `${hit} upper-bit flip${hit > 1 ? 's' : ''} now trip${hit > 1 ? '' : 's'} Tier 2.` : 'No upper-bit flip in this history yet.'}`
        : `Checks off: the same ${n} epochs replayed with the LSB code only. ${hit ? `<span class="bad">${hit} upper-bit flip${hit > 1 ? 's pass' : ' passes'} unseen</span>: no write, no step, booked as clean epochs.` : 'Inject an upper-bit flip to see what it misses.'}`, true);
    }),
  });
  const note = statusLine(root);

  function say(html, sticky) {
    note.set(html);
    msgAt = sim ? sim.ctrl.epoch : 0;
    msgSticky = sticky;
  }

  function replay(n) {
    sim = newSim(st.closure);
    for (let e = 0; e < n; e += 1) simEpoch(sim, st.events.get(e) || null);
  }

  function reset() {
    st.events = new Map(SCRIPT.map(([e, type, count]) => [e, { type, count }]));
    st.phase = 0;
    st.jump = 0;
    st.quietFrom = PREROLL;
    st.run = !reducedMotion();
    replay(PREROLL);
    say('Scripted faults through the repo’s controller logic, not a hardware run. Epoch 26: one healed flip, deadband. Epoch 36: two, so +12 mV. Epoch 60: an upper-bit flip trips Tier 2, +25 mV and a 64-epoch latch.', true);
  }

  /** Run one epoch and return its record; pulses the words the kernel wrote. */
  function epoch(fault) {
    const before = recordWords(sim);
    const rec = simEpoch(sim, fault);
    const after = recordWords(sim);
    KERNEL_WORDS.forEach((i) => { if (after[i] !== before[i]) wordPulse[i] = 0; });
    if (rec.fault) faultPulse = 0;
    if (rec.rollback) {
      snapPulse = 0;
      wordPulse[3] = 0;
    }
    return rec;
  }

  const tier2Tail = (r) => `Tier 2: +${CTRL.up2} mV to ${r.margin}, ${CTRL.latch}-epoch latch, 2 ms cooldown; rotation state restored from the 16-byte snapshot at token ${num(r.rollback.token)} (${r.rollback.rewound} rewound).`;

  function explain(r) {
    const f = r.fault;
    const id = `<span class="acc">${r.action}</span>`;
    if (f && f.type === 'sec') {
      const lane = f.flips[0][0];
      const heal = f.count === 1
        ? `Epoch ${r.e}, token ${f.token}: lane ${lane} LSB flipped; odd syndrome ${b5(f.res.syndrome)} names lane ${f.res.fixedLane}, healed in place, sec_count +1.`
        : `Epoch ${r.e}: ${f.count} of 256 tokens each healed one LSB flip, sec_count +${f.count}.`;
      if (r.action === 'TIER1_SEC_DEADBAND_HOLD') return `${heal} <span class="warn">One isolated correction is deadband</span>: margin holds, streak resets${r.latch ? ', latch re-arms' : ''}. ${id}`;
      const why = r.secDelta >= CTRL.secStep ? `${r.secDelta} corrections in one epoch (step-up at ${CTRL.secStep})` : `e = ${r.q16}/65536 ≥ 2/256`;
      const also = r.q16 >= CTRL.thrQ16 && r.secDelta >= CTRL.secStep ? ` and e = ${r.q16}/65536 ≥ 2/256` : '';
      return `${heal} ${why}${also}: <span class="warn">+${CTRL.up1} mV to ${r.margin}</span>, 4-epoch hold. ${id}`;
    }
    if (f && f.type === 'ded') return `Epoch ${r.e}, token ${f.token}: LSBs of lanes ${f.flips[0][0]} and ${f.flips[1][0]} flipped. Syndrome ${b5(f.res.syndrome)} is even, non-zero: <span class="bad">flagged, never “corrected”</span>. ${tier2Tail(r)} ${id}`;
    if (f && f.type === 'upper') {
      const [lane, bit] = f.flips[0];
      const head = `Epoch ${r.e}, token ${f.token}: bit ${bit} of lane ${lane} flipped; LSB syndrome 00000, so the code sees nothing.`;
      if (r.silent) return `${head} <span class="bad">No other check is armed</span>: no write, no step, a “clean” epoch. Alone, the LSB code sees 0 of 48 such flips.`;
      return `${head} <span class="bad">Folded parity and CRC-16 fire</span>${f.res.checks.rot ? ', rotated plane too' : ''}. ${tier2Tail(r)} ${id}`;
    }
    if (r.action === 'TIER1_SEC_STEP_UP_HOLD4') return `Epoch ${r.e} is clean, but e = ${r.q16}/65536 is still ≥ 2/256: <span class="warn">+${CTRL.up1} mV to ${r.margin}</span>. e decays by 31/32 per clean epoch. ${id}`;
    if (r.action === 'TIER0_NOMINAL_RAZOR_DESCENT') return `Epoch ${r.e}: ${CTRL.clean} clean epochs (4,096 tokens), hold and latch at 0: margin −${CTRL.down} mV to ${r.margin}, new 4-epoch hold. Up 12 or 25, down 2. ${id}`;
    return `Epoch ${r.e} clean, 0 bus writes. Streak ${r.streak}${r.latch ? `, latch ${r.latch}/${CTRL.latch} left` : r.hold ? `, hold ${r.hold}/${CTRL.hold}` : ` of ${CTRL.clean} before margin may step down`}. ${id}`;
  }

  const notable = (r) => !!r.fault || r.action === 'TIER1_SEC_STEP_UP_HOLD4' || r.action === 'TIER0_NOMINAL_RAZOR_DESCENT';

  /** Epochs triggered by a button: explained in full, whatever happened. */
  function userEpochs(k, fault) {
    let last = null;
    let key = null;
    if (fault) st.events.set(sim.ctrl.epoch, fault);
    for (let i = 0; i < k; i += 1) {
      last = epoch(i === 0 ? fault : st.events.get(sim.ctrl.epoch) || null);
      if (notable(last)) key = last;
    }
    st.jump += k - st.phase;
    st.phase = 0;
    st.quietFrom = sim.ctrl.epoch;
    if (!reducedMotion() && fault) st.run = true;
    if (k === 1) say(explain(last), !!fault);
    else say(`${k} clean epochs (${num(k * CTRL.epochTokens)} tokens), 0 bus writes. ${key ? explain(key) : `Streak ${last.streak}, hold ${last.hold}, latch ${last.latch}: margin stays ${last.margin} mV.`}`, false);
  }

  /** One epoch of free-running playback: only notable events reach the status line. */
  function tick() {
    const r = epoch(st.events.get(sim.ctrl.epoch) || null);
    if (notable(r) && (!msgSticky || r.fault || r.e - msgAt >= 40)) say(explain(r), !!r.fault);
    if (sim.ctrl.epoch - st.quietFrom >= QUIET_STOP) {
      st.run = false;
      st.phase = 0;
      say(`Paused after ${QUIET_STOP} quiet epochs, margin ${r.margin} mV. Scripted logic, not a measurement: no stability or energy claim. Inject a fault or press Run.`, false);
    }
    refresh();
  }

  function refresh() {
    const still = reducedMotion();
    runBtn.textContent = still ? 'Step ×1' : st.run ? 'Pause' : 'Run';
    if (still) runBtn.removeAttribute('aria-pressed');
    else runBtn.setAttribute('aria-pressed', String(st.run));
    dirty = true;
  }

  function change(fn) {
    fn();
    refresh();
    loop.kick();
  }

  function geom() {
    const W = view.width;
    const cols = W >= 590 ? 3 : W >= 440 ? 2 : 1;
    const wide = cols === 3;
    const x0 = wide ? 52 : 44;
    const x1 = W - (wide ? 46 : 38);
    let y = 5;
    const row = (h, gap = 0) => { const at = y; y += h + gap; return at; };
    const g = { W, cols, wide, x0, x1, pp: (x1 - x0) / WINDOW, cs: 9 };
    g.kLab = row(13, 3);
    g.grid = row(wide ? 48 : 36, 3);
    if (cols === 1) g.kText = row(39, 2);
    if (cols < 3) g.kCov = row(39, 2);
    g.fLane = row(18, 5);
    g.rLab = row(13, 1);
    g.recRows = wide ? 1 : 2;
    g.rH = 40;
    g.rec = row(g.recRows * g.rH, 4);
    g.cLab = row(13, 3);
    g.tier = row(5, 3);
    g.mH = wide ? 62 : 58;
    g.mTop = row(g.mH, 4);
    g.eH = 24;
    g.eTop = row(g.eH, 4);
    g.sH = 18;
    g.sTop = row(g.sH, 6);
    g.hTop = row(5, 6);
    g.lTop = row(5, 3);
    g.axis = row(12, 4);
    g.snap = row(wide ? 14 : 30, 4);
    g.bLab = row(13, 2);
    g.bRow = wide ? 14 : 27;
    g.b1 = row(g.bRow, 2);
    g.b2 = row(g.bRow, 2);
    g.H = y;
    return g;
  }

  function place() {
    stageNode.style.height = `${geom().H + 2}px`;
  }

  function draw() {
    const { ctx } = view;
    const g = geom();
    const { W, x0, x1, pp, wide } = g;
    const n = sim.ctrl.epoch;
    const pos = n + st.phase - st.jump;
    const hist = sim.hist;
    const rec = (e) => hist[e - hist[0].e] || null;
    const before = (c) => (c > 0 ? rec(c - 1) : START); // state in force while epoch c is decoded
    const X = (e) => x1 - (pos - e) * pp; // left edge of epoch e
    const first = Math.max(hist[0].e + 1, Math.floor(pos - WINDOW) - 1, 0);
    const T = (s, x, y, color, align = 'left', px = 10) => {
      ctx.font = font(px);
      ctx.fillStyle = color;
      ctx.textAlign = align;
      ctx.fillText(s, x, y);
      return ctx.measureText(s).width;
    };
    const seg = (xa, ya, xb, yb, color, lw = 1) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.beginPath();
      ctx.moveTo(xa, ya);
      ctx.lineTo(xb, yb);
      ctx.stroke();
    };
    const lighter = (fn) => {
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      fn();
      ctx.restore();
    };
    const glyph = (kind, x, y, r, color, hollow = false) => {
      ctx.beginPath();
      if (kind === 'sec') ctx.arc(x, y, r, 0, 7);
      else if (kind === 'ded') { ctx.moveTo(x, y - r - 1); ctx.lineTo(x + r + 1, y); ctx.lineTo(x, y + r + 1); ctx.lineTo(x - r - 1, y); ctx.closePath(); }
      else { ctx.moveTo(x, y - r - 1); ctx.lineTo(x + r + 1, y + r); ctx.lineTo(x - r - 1, y + r); ctx.closePath(); }
      if (hollow) { ctx.strokeStyle = color; ctx.lineWidth = 1.2; ctx.stroke(); } else { ctx.fillStyle = color; ctx.fill(); }
    };
    const clipLanes = (top, h, fn) => {
      ctx.save();
      ctx.beginPath();
      ctx.rect(x0, top, x1 - x0, h);
      ctx.clip();
      fn();
      ctx.restore();
    };
    const faultColor = (r) => (r.fault.type === 'sec' ? INK.warn : r.silent ? INK.hi : INK.bad);

    ctx.clearRect(0, 0, W, view.height);
    ctx.textBaseline = 'middle';
    ctx.lineCap = 'butt';
    ctx.lineJoin = 'round';

    // 1. Kernel canary: the block as last checked, its syndrome and verdict, fixed coverage facts.
    const f = sim.lastFault;
    T(wide ? 'kernel canary · [16,11,4] check on every token' : 'kernel canary · every token', 8, g.kLab + 6, INK.mid);
    if (wide) T('coverage: exhaustive, in software', W - 8, g.kLab + 6, INK.lo, 'right');
    const gy = g.grid + (wide ? 6 : 0);
    const blk = f ? f.faulty : sim.block;
    const flipped = new Map((f ? f.flips : []).map(([lane, bit]) => [lane * 4 + bit, true]));
    const rotRow = f ? f.res.rotatedPlane : -1;
    for (let bit = 3; bit >= 0; bit -= 1) {
      const cy = gy + (3 - bit) * g.cs;
      const isRot = st.closure && bit === rotRow && bit > 0;
      T(isRot && wide ? `rot b${bit}` : `b${bit}`, x0 - 6, cy + 4.5, bit === 0 ? accent : isRot ? INK.hi : INK.lo, 'right');
      for (let lane = 0; lane < 16; lane += 1) {
        const on = (blk[lane] >> bit) & 1;
        const hot = flipped.has(lane * 4 + bit);
        const cx = x0 + lane * g.cs;
        const col = hot ? (f.type === 'sec' ? INK.warn : INK.bad) : bit === 0 ? accent : INK.mid;
        ctx.fillStyle = hot ? col : rgba(col, on ? (bit === 0 ? 0.7 : 0.38) : 0.07);
        ctx.fillRect(cx, cy, g.cs - 1, g.cs - 1);
        if (hot) {
          lighter(() => { ctx.fillStyle = rgba(col, 0.35); ctx.fillRect(cx - 2, cy - 2, g.cs + 3, g.cs + 3); });
          if (faultPulse < 1) lighter(() => { ctx.strokeStyle = rgba(col, 0.9 * (1 - faultPulse)); ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(cx + 4, cy + 4, 6 + 22 * faultPulse, 0, 7); ctx.stroke(); });
        }
      }
    }
    const tx = g.cols === 1 ? x0 : x0 + 16 * g.cs + 16;
    const ty = g.cols === 1 ? g.kText + 6 : gy + (wide ? 5 : 4);
    if (!f) {
      T('no fault yet', tx, ty, INK.mid);
      T('s = 00000 → clean', tx, ty + 13, INK.good);
      T('0 bus writes on clean cycles', tx, ty + 26, INK.lo);
    } else {
      const r = f.res;
      T(`epoch ${f.e} · token ${f.token} · b = ${r.rotatedPlane}`, tx, ty, INK.mid);
      const sx = tx + T(`s = ${b5(r.syndrome)} `, tx, ty + 13, INK.hi);
      if (f.type === 'sec') T(`odd → heal lane ${r.fixedLane}`, sx, ty + 13, INK.warn);
      else if (f.type === 'ded') T('even, ≠ 0 → flagged', sx, ty + 13, INK.bad);
      else T('→ LSB code is blind', sx, ty + 13, INK.bad);
      if (f.type === 'sec') T(f.count > 1 ? `${f.count} tokens healed · sec_count +${f.count}` : `sec_count +1${st.closure ? ' · upper checks pass' : ''}`, tx, ty + 26, INK.mid);
      else if (f.type === 'ded') T(`ded_count +1${st.closure ? ' · rest skipped' : ''}`, tx, ty + 26, INK.mid);
      else if (r.checks.fold === null && r.checks.crc === null) T('fold, rot, crc not armed → silent', tx, ty + 26, INK.hi);
      else {
        let lx = tx;
        for (const [name, v] of [['fold', r.checks.fold], [`rot b${r.rotatedPlane}`, r.checks.rot], ['crc', r.checks.crc]]) {
          lx += T(name, lx, ty + 26, v ? INK.hi : INK.lo) + 6;
          if (v) lighter(() => { ctx.fillStyle = rgba(INK.bad, 0.4); ctx.beginPath(); ctx.arc(lx, ty + 26, 5.5, 0, 7); ctx.fill(); });
          ctx.beginPath();
          ctx.arc(lx, ty + 26, 3, 0, 7);
          if (v) { ctx.fillStyle = INK.bad; ctx.fill(); } else { ctx.strokeStyle = rgba(INK.lo, 0.8); ctx.lineWidth = 1; ctx.stroke(); }
          lx += 10;
        }
        T(r.nonLsbDelta ? '→ non_lsb +1' : '→ silent', lx, ty + 26, r.nonLsbDelta ? INK.bad : INK.hi);
      }
    }
    const cov = wide
      ? [['sec', '1-bit LSB   16/16 healed'], ['ded', '2-bit LSB 120/120 flagged'], ['up', 'upper bit    0/48 LSB code'], ['up', '+ 3 checks  48/48']]
      : [['sec', '1-bit LSB 16/16 healed'], ['ded', '2-bit LSB 120/120 flagged'], ['up', 'upper bit 0/48 → 48/48 with checks']];
    const cvx = wide ? W - 8 - 166 : x0;
    const cvy = wide ? g.grid + 5 : g.kCov + 6;
    cov.forEach(([kind, s], i) => {
      const cyy = cvy + i * (wide ? 12.5 : 13);
      glyph(kind, cvx + 3, cyy, 2.6, kind === 'sec' ? INK.warn : INK.bad, wide && i === 2);
      T(s, cvx + 12, cyy, INK.mid);
    });

    // Fault lane: what was injected in each epoch (same time axis as the controller below).
    const fy = g.fLane + 9;
    T('faults', x0 - 6, fy, INK.lo, 'right');
    seg(x0, crisp(fy), x1, crisp(fy), INK.line);
    clipLanes(g.fLane - 2, 22, () => {
      for (let e = first - 1; e < n; e += 1) {
        const r = rec(e);
        if (!r || !r.fault) continue;
        const cx = X(e) + pp / 2;
        const col = faultColor(r);
        if (r.fault.type === 'sec') {
          if (r.fault.count > 2) { seg(cx, fy - 8, cx, fy + 8, col, 2.5); lighter(() => seg(cx, fy - 8, cx, fy + 8, rgba(col, 0.35), 6)); } else if (r.fault.count === 2) { glyph('sec', cx, fy - 4, 2.4, col); glyph('sec', cx, fy + 4, 2.4, col); } else glyph('sec', cx, fy, 2.8, col);
        } else {
          lighter(() => glyph(r.fault.type, cx, fy, 6, rgba(col, 0.25)));
          glyph(r.fault.type, cx, fy, 3.2, col, r.silent);
        }
      }
    });

    // 2. The 64-byte record: sixteen little-endian uint32 words.
    const words = recordWords(sim);
    const last = hist[hist.length - 1];
    T(wide ? '64-byte record · 16 × uint32, little-endian' : '64-byte record · 16 × u32 LE', 8, g.rLab + 6, INK.mid);
    T(`${wide ? 'bus writes last epoch' : 'bus writes'}: ${last.busWrites}`, W - 8, g.rLab + 6, last.busWrites ? INK.warn : INK.good, 'right');
    const per = wide ? 16 : 8;
    const wR = wide ? 18 : (W - 16) / 8;
    const wN = wide ? (W - 16 - 6 * wR) / 10 : wR;
    const tags = wN >= 44 ? TAGS_WIDE : TAGS_NARROW;
    let cx = 8;
    for (let i = 0; i < 16; i += 1) {
      if (i % per === 0) cx = 8;
      const ry = g.rec + Math.floor(i / per) * g.rH;
      const w = i < 10 ? wN : wR;
      const kern = KERNEL_WORDS.includes(i);
      const v = words[i];
      const p = wordPulse[i];
      const mid = cx + w / 2;
      if (i < 10) T(tags[i], mid, ry + 5, kern ? accent : INK.lo, 'center');
      else if (i === 10) T('reserved', cx + 3 * wR, ry + 5, INK.lo, 'center');
      if (p < 1) lighter(() => { ctx.fillStyle = rgba(kern ? accent : INK.hi, 0.45 * (1 - p)); ctx.fillRect(cx, ry + 11, w - 2, 20); });
      ctx.strokeStyle = kern ? rgba(accent, v ? 0.85 : 0.45) : rgba(INK.lo, i < 10 ? 0.45 : 0.22);
      ctx.lineWidth = 1;
      ctx.strokeRect(crisp(cx), crisp(ry + 11), Math.round(w) - 3, 19);
      let s = i === 5 ? `0x${v.toString(16).toUpperCase().padStart(3, '0')}` : String(v);
      if (i === 5 && s.length * 6 > w - 5) s = v.toString(16).toUpperCase().padStart(3, '0');
      else if (s.length * 6 > w - 5) s = v >= 1e6 ? `${(v / 1e6).toFixed(1)}M` : `${Math.round(v / 1000)}k`;
      T(s, mid, ry + 21, v ? (kern ? INK.hi : INK.mid) : rgba(INK.lo, 0.7), 'center');
      if (!wide || i < 11 || i === 15) T(String(4 * i), mid, ry + 35, rgba(INK.lo, 0.8), 'center');
      cx += w;
    }

    // 3. Controller over the same epochs.
    const cNow = before(n);
    const [actName, actCls] = SHORT[last.action];
    const actCol = actCls === 'bad' ? INK.bad : actCls === 'warn' ? INK.warn : actCls === 'acc' ? accent : INK.hi;
    const cx0 = 8 + T(wide ? 'controller · per 256-token epoch · ' : 'ctrl · ', 8, g.cLab + 6, INK.mid);
    T(actName, cx0, g.cLab + 6, actCol);
    T(`cap ${cNow.cap} W · emits ${wide ? 'cooldown ' : ''}${last.cooldown} ms`, W - 8, g.cLab + 6, INK.lo, 'right');
    const lanesTop = g.tier;
    const lanesH = g.lTop + 5 - g.tier;
    const my = (m) => g.mTop + 3 + (1 - m / 100) * (g.mH - 6);
    const ey = (q) => g.eTop + g.eH - 1 - clamp(q / 1024, 0, 1) * (g.eH - 3);
    const sy = (s) => g.sTop + g.sH - 1 - clamp(s / CTRL.clean, 0, 1) * (g.sH - 3);
    for (const [top, h] of [[g.mTop, g.mH], [g.eTop, g.eH], [g.sTop, g.sH]]) {
      ctx.fillStyle = rgba(INK.bg, 0.35);
      ctx.fillRect(x0, top, x1 - x0, h);
      seg(x0, crisp(top + h), x1, crisp(top + h), INK.line);
    }
    T('100', x0 - 6, g.mTop + 6, INK.lo, 'right');
    T('0', x0 - 6, g.mTop + g.mH - 5, INK.lo, 'right');
    T(wide ? '2/256' : 'thr', x0 - 6, ey(CTRL.thrQ16), INK.lo, 'right');
    T('16', x0 - 6, sy(CTRL.clean) + 2, INK.lo, 'right');
    T('hold', x0 - 6, g.hTop + 2.5, INK.lo, 'right');
    T('latch', x0 - 6, g.lTop + 2.5, INK.lo, 'right');
    clipLanes(lanesTop - 1, lanesH + 2, () => {
      // epoch grid every 16, latch shading, fault drop lines
      for (let e = Math.ceil(first / 16) * 16; e <= n + 1; e += 16) seg(crisp(X(e)), g.mTop, crisp(X(e)), g.lTop + 5, rgba(INK.lo, 0.1));
      for (let c = first; c <= n; c += 1) {
        const b = before(c);
        const r = rec(c);
        const xa = X(c);
        if (b.latch > 0) { ctx.fillStyle = rgba(INK.bad, 0.07); ctx.fillRect(xa, g.mTop, pp + 0.5, g.mH); }
        if (b.hold > 0) { ctx.fillStyle = rgba(INK.warn, 0.25 + 0.6 * (b.hold / CTRL.hold)); ctx.fillRect(xa, g.hTop, pp + 0.5, 5); }
        if (b.latch > 0) { ctx.fillStyle = rgba(INK.bad, 0.2 + 0.7 * (b.latch / CTRL.latch)); ctx.fillRect(xa, g.lTop, pp + 0.5, 5); }
        if (!r) continue;
        ctx.fillStyle = r.tier === 2 ? INK.bad : r.tier === 1 ? rgba(INK.warn, r.action === 'TIER1_SEC_STEP_UP_HOLD4' ? 1 : 0.5) : r.action === 'TIER0_NOMINAL_RAZOR_DESCENT' ? accent : rgba(INK.lo, 0.22);
        ctx.fillRect(xa, g.tier, pp + 0.5, 5);
        if (r.fault) seg(xa + pp / 2, g.mTop, xa + pp / 2, g.lTop + 5, rgba(faultColor(r), 0.22));
      }
      seg(x0, crisp(my(CTRL.margin0)), x1, crisp(my(CTRL.margin0)), rgba(INK.lo, 0.16));
      ctx.setLineDash([3, 4]);
      seg(x0, crisp(ey(CTRL.thrQ16)), x1, crisp(ey(CTRL.thrQ16)), rgba(INK.warn, 0.55));
      seg(x0, crisp(sy(CTRL.clean)), x1, crisp(sy(CTRL.clean)), rgba(INK.lo, 0.5));
      ctx.setLineDash([]);
      // step traces: the value decided at the end of epoch c-1 holds while epoch c is decoded
      const trace = (key, yOf, color, lw, ramp = false) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        ctx.beginPath();
        for (let c = first; c <= n; c += 1) {
          const yv = yOf(before(c)[key]);
          const xa = X(c);
          if (c === first) ctx.moveTo(xa, yv);
          else ctx.lineTo(xa, yv);
          if (!ramp) ctx.lineTo(Math.min(xa + pp, x1 + 2), yv);
        }
        if (ramp) ctx.lineTo(Math.min(X(n) + pp, x1 + 2), yOf(before(n)[key]));
        ctx.stroke();
      };
      lighter(() => trace('margin', my, rgba(accent, 0.22), 6));
      trace('margin', my, accent, 1.8);
      trace('q16', ey, cNow.q16 >= CTRL.thrQ16 ? INK.warn : INK.hi, 1.3);
      trace('streak', sy, rgba(INK.mid, 0.9), 1.2, true);
      // step labels, skipped where they would collide
      let lastLabel = -1e9;
      for (let c = first + 1; c <= n; c += 1) {
        const d = before(c).margin - before(c - 1).margin;
        const xa = X(c);
        if (!d || xa - lastLabel < 30 || xa < x0 + 16 || xa > x1 - 4) continue;
        lastLabel = xa;
        const yv = my(before(c).margin);
        const up = d > 0;
        T(`${up ? '+' : '−'}${Math.abs(d)}`, xa + (up ? -3 : 3), yv + (yv < g.mTop + 16 ? 9 : up ? -7 : 8), up ? (d >= CTRL.up2 ? INK.bad : INK.warn) : accent, up ? 'right' : 'left');
      }
    });
    const tag = (s, y) => {
      ctx.font = font(10);
      ctx.fillStyle = rgba(INK.bg, 0.78);
      ctx.fillRect(x0 + 2, y - 6, ctx.measureText(s).width + 6, 12);
      T(s, x0 + 5, y, INK.mid);
    };
    tag('margin mV', g.mTop + 8);
    tag(wide ? 'EWMA e of corrected-error rate' : 'EWMA e', g.eTop + 7);
    tag('clean streak', g.sTop + 7);
    seg(crisp(x1), g.fLane, crisp(x1), g.fLane + 18, rgba(INK.hi, 0.5));
    seg(crisp(x1), lanesTop, crisp(x1), g.lTop + 5, rgba(INK.hi, 0.5));
    T(`${cNow.margin}${wide ? ' mV' : ''}`, x1 + 5, clamp(my(cNow.margin), g.mTop + 5, g.mTop + g.mH - 5), accent, 'left', 11);
    T(String(cNow.q16), x1 + 5, clamp(ey(cNow.q16), g.eTop + 5, g.eTop + g.eH - 5), cNow.q16 >= CTRL.thrQ16 ? INK.warn : INK.mid);
    T(`${cNow.streak}`, x1 + 5, clamp(sy(cNow.streak), g.sTop + 5, g.sTop + g.sH - 4), INK.mid);
    T(String(cNow.hold), x1 + 5, g.hTop + 2.5, cNow.hold ? INK.warn : INK.lo);
    T(String(cNow.latch), x1 + 5, g.lTop + 2.5, cNow.latch ? INK.bad : INK.lo);
    const every = pp * 16 >= 60 ? 16 : 32;
    for (let e = Math.ceil(first / every) * every; e <= n; e += every) {
      const xa = X(e);
      if (xa > x0 + 10 && xa < x1 - 30) T(String(e), xa, g.axis + 6, INK.lo, 'center');
    }
    T('epoch', x0 - 6, g.axis + 6, INK.lo, 'right');
    T(String(n), x1, g.axis + 6, INK.hi, 'center');

    // 4. Rollback snapshot: the last chunk-32 checkpoint as four little-endian float32.
    const bytes = packPi16(sim.weft.ckU);
    const sp = snapPulse;
    const head = wide ? 'rollback snapshot · 4 × f32 LE · 16 B' : 'rollback snapshot · 16 B';
    T(head, 8, g.snap + 7, sp < 1 ? INK.bad : INK.mid);
    T(`t₀ = ${num(sim.weft.ckT)}`, W - 8, g.snap + 7, INK.lo, 'right');
    const bx0 = wide ? 244 : Math.max(8, (W - 16 * 14.5 - 18) / 2);
    const by = wide ? g.snap + 7 : g.snap + 22;
    bytes.forEach((b, i) => {
      const xb = bx0 + i * 14.5 + Math.floor(i / 4) * 6;
      T(hex2(b), xb, by, sp < 1 ? INK.hi : Math.floor(i / 4) % 2 ? INK.lo : INK.mid);
    });
    if (sp < 1) lighter(() => { ctx.fillStyle = rgba(INK.bad, 0.3 * (1 - sp)); ctx.fillRect(bx0 - 4, by - 8, 16 * 14.5 + 22, 16); });

    // 5. Blind window: one held NVML reading against the per-token canary cadence (static, exact).
    T(wide ? 'blind window · design cadence in exact fractions, not a measured latency' : 'blind window · design cadence', 8, g.bLab + 6, INK.mid);
    if (!wide) T('loop ≤ rate / 6', W - 8, g.bLab + 6, INK.lo, 'right');
    const rows = [
      [`NVML held ${fstr([lat.nvmlUs[0] / 1000, 1])} ms`, `loop ≤ ${fstr(lat.nvmlLoopHz)} Hz`, false],
      [`canary ${fstr(lat.razorUs)} µs`, `loop ≤ ${fstr(lat.razorLoopHz)} Hz`, true],
    ];
    rows.forEach(([left, right, fine], i) => {
      const top = i ? g.b2 : g.b1;
      const ly = top + 6;
      const bxa = wide ? 124 : 8;
      const bxb = wide ? W - 8 - 104 : W - 8;
      const byy = wide ? top + 1 : top + 14;
      const bh = wide ? 10 : 8;
      T(left, 8, ly, fine ? accent : INK.mid);
      T(right, W - 8, ly, fine ? accent : INK.mid, 'right');
      if (!fine) {
        ctx.fillStyle = rgba(INK.mid, 0.32);
        ctx.fillRect(bxa, byy, bxb - bxa, bh);
        T('one reading: up to 3,000 tokens unseen', (bxa + bxb) / 2, byy + bh / 2 + 0.5, INK.hi, 'center');
      } else {
        ctx.strokeStyle = rgba(accent, 0.55);
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let xx = bxa + 0.5; xx <= bxb; xx += 2) { ctx.moveTo(xx, byy); ctx.lineTo(xx, byy + bh); }
        ctx.stroke();
        const label = `${fstr(lat.speedup)} checks in the same 100 ms`;
        ctx.font = font(10);
        const tw = ctx.measureText(label).width + 10;
        ctx.fillStyle = rgba(INK.bg, 0.86);
        ctx.fillRect((bxa + bxb - tw) / 2, byy, tw, bh);
        T(label, (bxa + bxb) / 2, byy + bh / 2 + 0.5, accent, 'center');
      }
    });
  }

  view.onResize = () => {
    place();
    dirty = true;
    if (loop) loop.kick();
  };
  reset();
  place();
  refresh();
  loop = animate(root, (time, dt) => {
    const still = reducedMotion();
    let moving = false;
    if (st.run && !still) {
      st.phase += dt * RATE;
      while (st.phase >= 1) {
        st.phase -= 1;
        tick();
      }
      moving = true;
    }
    if (st.jump !== 0) {
      st.jump = still || Math.abs(st.jump) < 0.02 ? 0 : st.jump * Math.exp(-dt * 9);
      moving = true;
    }
    for (let i = 0; i < 16; i += 1) {
      if (wordPulse[i] < 1) {
        wordPulse[i] = still ? 1 : Math.min(1, wordPulse[i] + dt / 0.9);
        moving = true;
      }
    }
    if (faultPulse < 1) { faultPulse = still ? 1 : Math.min(1, faultPulse + dt / 0.7); moving = true; }
    if (snapPulse < 1) { snapPulse = still ? 1 : Math.min(1, snapPulse + dt / 1.4); moving = true; }
    if (!dirty && !moving) return;
    dirty = false;
    draw();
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
