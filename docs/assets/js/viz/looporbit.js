// Loop orbit: sililoop's loop guards running on a toy loop map. Exact guard logic, toy map.
//
// Ported from sililoop, in float32 with the repo's fixed summation tree as its Python does:
//   - tree_reduce.py: f32() and canonical_tree_sum_block128() (128 lanes folded pairwise in 7 stages).
//   - riccati.py: orthonormalize_double_gs(), project_out_keep_subspace_dgs(), measure_subspace_leak()
//     and riccati_cayley_damp() without its optional low-rank (8x8 Woodbury) correction, run with the
//     constants sililoop's own self-test passes (cli.py, tests/test_sililoop_cpu.py): eta_p 0.35,
//     rho_guard 0.58, contract_keep_scale 0.55, rho_total_guard 0.56. The function's bare defaults
//     differ (0.25 / 0.60 / 1.0 / total cap off).
//   - halting.py: evaluate_norm_gated_halt(). rho_hat >= 0.618034, a relative step >= 1.5 or a cosine
//     under 0.75 raise a contraction error (fail closed). Otherwise the loop halts at K_max, or at any
//     pass from 1 once the outlier-cleaned step is under tau_res and the cosine is at least tau_cos.
//   - loopcd.py: detect_outlier_channels() and loopcd_hidden_extrap() (h' = h_R + omega (h_R - h_b),
//     channels above 8 x rms passed through).
// Chosen for the demo, not taken from the repo: the map F(h) = h* + rho U T U^T (h - h*) on 128
// channels (T a seeded 6x6 real Schur form whose largest eigenvalue modulus is exactly 1, so the
// slider is the spectral radius), the start state, the spike on one channel, the keep columns, and one
// tau_res for every pass on a slider (sililoop's defaults, 0.85 on pass 1 and 1.15 after, are
// placeholders that are calibrated per model). tau_cos = 0.35 is sililoop's default. Here each pass
// applies the map to the previous exit state; sililoop's loop_core re-runs the block from the
// pre-loop state with gated messages from the last pass. The guards see only successive exit states
// either way. A raised error is drawn as a refusal instead of being thrown.

import { INK, TAU, accentOf, animate, button, canvas2d, clamp, controls, gaussian, mulberry32, readouts, reducedMotion, rgba, segmented, slider, stage, statusLine } from '../lib/kit.js';

export const PHI_INV = (Math.sqrt(5) - 1) / 2;
export const RICCATI_RHO_MAX = 0.618034;
export const STEP_RATIO_MAX = 1.5;
export const EXIT_COS_MIN = 0.75;
export const DAMPER = { etaP: 0.35, rhoGuard: 0.58, keepScale: 0.55, rhoTotalGuard: 0.56 };
export const HALT_DEFAULTS = { kMin: 1, kMax: 5, tauResK1: 0.85, tauResK2: 1.15, tauCosK1: 0.35, tauCosK2: 0.35, outlierRmsThresh: 8.0, rhoMax: RICCATI_RHO_MAX, stepRatioMax: STEP_RATIO_MAX, exitCosMin: EXIT_COS_MIN };
export const K_MAX = 5;
export const DIM = 128;
export const RANK = 6;
export const SPIKE = 77;
const EXTRA = 9; // passes drawn beyond K_max, never run by the loop
const SEEDS = [12, 5, 1, 4, 9, 7];

export const f32 = Math.fround;
export const dot = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) s += a[i] * b[i];
  return s;
};
export const norm = (a) => Math.sqrt(dot(a, a));
export const sub = (a, b) => a.map((v, i) => v - b[i]);

/** Fixed-shape 7-stage pairwise float32 reduction over 128 lanes. */
export function treeReduce128(tile) {
  const buf = Array.from(tile, f32);
  for (let half = 64; half >= 1; half >>= 1) for (let t = 0; t < half; t += 1) buf[t] = f32(buf[t] + buf[t + half]);
  return buf[0];
}

/** Block-128 hierarchical float32 sum: each block by the tree, then the block sums by the same tree. */
export function treeSum(vals) {
  const n = vals.length;
  if (!n) return 0;
  const outer = new Array(128).fill(0);
  for (let b = 0; b * 128 < n; b += 1) {
    const tile = new Array(128).fill(0);
    for (let t = 0; t < 128 && b * 128 + t < n; t += 1) tile[t] = f32(vals[b * 128 + t]);
    outer[b] = treeReduce128(tile);
  }
  return treeReduce128(outer);
}
const treeNorm = (v) => Math.sqrt(treeSum(v.map((x) => f32(x * x))));

/** Orthonormal basis by two modified Gram-Schmidt sweeps per column (float64); a collapsed column throws. */
export function doubleGsBasis(cols) {
  const q = [];
  for (const raw of cols) {
    let v = raw.map(Number);
    for (let sweep = 0; sweep < 2; sweep += 1) {
      for (const u of q) {
        const d = dot(u, v);
        v = v.map((x, i) => x - d * u[i]);
      }
    }
    const n = norm(v);
    if (n <= 1e-12) throw new Error('RANK_DEFICIENT_BASIS');
    q.push(v.map((x) => x / n));
  }
  return q;
}

/** v <- (I - Q Q^T)^2 v: all coefficients of a sweep first, then the subtraction, twice. */
export function doubleGsProject(vec, q) {
  const out = vec.map(Number);
  if (!q || !q.length) return out;
  for (let sweep = 0; sweep < 2; sweep += 1) {
    const c = q.map((u) => dot(u, out));
    for (let i = 0; i < out.length; i += 1) {
      let s = 0;
      for (let k = 0; k < q.length; k += 1) s += q[k][i] * c[k];
      out[i] -= s;
    }
  }
  return out;
}

/** ||Q^T v|| / ||v||: what is left of v inside the keep subspace. */
export function subspaceLeak(vec, q) {
  if (!q || !q.length) return 0;
  const n = norm(vec);
  if (n <= 1e-12) return 0;
  return Math.sqrt(q.reduce((s, u) => s + dot(u, vec) ** 2, 0)) / n;
}

/** riccati_cayley_damp(): keep / orthogonal split plus two norm caps against the previous step. */
export function dampedStep(hPrev, fRaw, prevDelta, qKeep, { etaP, rhoGuard, keepScale, rhoTotalGuard } = DAMPER, maxLeak = 1e-7) {
  if (rhoTotalGuard >= RICCATI_RHO_MAX) return { error: 'RHO_GUARD_EXCEEDS_PHI_INV' };
  const delta = fRaw.map((b, i) => b - hPrev[i]);
  const projRaw = doubleGsProject(delta, qKeep);
  const dKeep = delta.map((d, i) => d - projRaw[i]);
  const nProj = treeNorm(projRaw);
  const nPd = prevDelta ? treeNorm(prevDelta) : 0;
  let scale = etaP;
  if (prevDelta && rhoGuard > 0 && nProj > 1e-12 && scale * nProj > rhoGuard * nPd) scale = (rhoGuard * nPd) / nProj;
  const candPerp = doubleGsProject(projRaw.map((p) => scale * p), qKeep);
  const leak = subspaceLeak(candPerp, qKeep);
  if (qKeep && qKeep.length && leak > maxLeak) return { error: 'SUBSPACE_LEAK_EXCEEDED', leak };
  const stepVec = dKeep.map((dk, i) => keepScale * dk + candPerp[i]);
  let totalScale = 1;
  if (prevDelta && rhoTotalGuard > 0) {
    const nStep = treeNorm(stepVec);
    if (nStep > 1e-12 && nStep > rhoTotalGuard * nPd) totalScale = (rhoTotalGuard * nPd) / nStep;
  }
  const finalStep = stepVec.map((x) => totalScale * x);
  const hNext = hPrev.map((a, i) => f32(a + finalStep[i]));
  const rhoHat = prevDelta && nPd > 1e-12 ? norm(finalStep) / nPd : 0;
  if (prevDelta && rhoTotalGuard > 0 && rhoHat >= RICCATI_RHO_MAX) return { error: 'RHO_EXCEEDED', rhoHat };
  return { hNext, leak, rhoHat, g3: 1 + rhoHat + rhoHat * rhoHat, scale, totalScale };
}

/** detect_outlier_channels(): channels with |h_i| > thresh * rms(h), in float32. */
export function detectOutliers(h, thresh = 8.0, eps = 1e-6) {
  const ss = treeSum(h.map((v) => f32(f32(v) * f32(v))));
  const rms = f32(Math.sqrt(f32(ss / f32(h.length) + f32(eps))));
  const limit = f32(f32(thresh) * rms);
  const indices = [];
  let peakIndex = 0;
  let peakAbs = -1;
  h.forEach((v, i) => {
    const a = Math.abs(f32(v));
    if (a > peakAbs) { peakAbs = a; peakIndex = i; }
    if (a > limit) indices.push(i);
  });
  return { rms, limit, indices, peakIndex, peakAbs, peakRatio: rms > 0 ? peakAbs / rms : 0 };
}

/** loopcd_hidden_extrap(): h' = h_R + omega (h_R - h_b) per channel, outlier channels passed through. */
export function loopcdExtrapolate(hBase, hRec, omega, thresh = HALT_DEFAULTS.outlierRmsThresh) {
  const rep = thresh > 0 ? detectOutliers(hRec, thresh) : { rms: 0, limit: 1e30, indices: [] };
  const om = f32(omega);
  if (om === 0) return { hOut: hRec.map(f32), rep };
  const lim = f32(rep.limit);
  const hOut = hRec.map((v, i) => {
    const a = f32(hBase[i]);
    const b = f32(v);
    const d = Math.abs(b) > lim ? 0 : f32(b - a);
    return f32(b + f32(om * d));
  });
  return { hOut, rep };
}

/**
 * evaluate_norm_gated_halt() for one pass. Returns the metrics and a code: HALT_MAX_K, HALT_NORM_GATE,
 * CONTINUE, or the error the library would raise (RICCATI_RHO_GE_LIMIT, RICCATI_STEP_DIVERGENCE,
 * RHO_INFINITE), in that order of checks.
 */
export function normGatedHalt(prevExit, curExit, prevDelta, passIdx, cfg = HALT_DEFAULTS) {
  const c = { ...HALT_DEFAULTS, ...cfg };
  const rep = detectOutliers(curExit, c.outlierRmsThresh > 0 ? c.outlierRmsThresh : 1e20);
  const lim = c.outlierRmsThresh > 0 ? f32(rep.limit) : f32(1e30);
  const n = prevExit.length;
  const sqPrev = new Array(n);
  const sqCur = new Array(n);
  const sqDiff = new Array(n);
  const dotPc = new Array(n);
  const sqPCln = new Array(n);
  const sqDCln = new Array(n);
  for (let i = 0; i < n; i += 1) {
    const a = f32(prevExit[i]);
    const b = f32(curExit[i]);
    const d = f32(b - a);
    sqPrev[i] = f32(a * a);
    sqCur[i] = f32(b * b);
    sqDiff[i] = f32(d * d);
    dotPc[i] = f32(a * b);
    const keep = Math.abs(b) <= lim;
    sqPCln[i] = keep ? sqPrev[i] : 0;
    sqDCln[i] = keep ? sqDiff[i] : 0;
  }
  const nPrev = f32(Math.sqrt(treeSum(sqPrev)));
  const nCur = f32(Math.sqrt(treeSum(sqCur)));
  const nDiff = f32(Math.sqrt(treeSum(sqDiff)));
  const dotVal = treeSum(dotPc);
  const nPCln = f32(Math.sqrt(treeSum(sqPCln)));
  const nDCln = f32(Math.sqrt(treeSum(sqDCln)));
  const stepRatio = f32(nDiff / f32(nPrev + f32(1e-6)));
  const srClean = f32(nDCln / f32(nPCln + f32(1e-6)));
  let exitCos;
  if (nPrev > 0 && nCur > 0) exitCos = f32(Math.max(-1, Math.min(1, dotVal / (nPrev * nCur))));
  else exitCos = nPrev === 0 && nCur === 0 ? 1 : 0;
  const out = { passIdx, stepRatio, srClean, exitCos, rhoHat: 0, outliers: rep.indices, shouldHalt: false, raised: false };
  if (prevDelta) {
    const nPd = f32(Math.sqrt(treeSum(prevDelta.map((x) => f32(f32(x) * f32(x))))));
    if (nPd > 1e-12) out.rhoHat = nDiff / nPd;
    else if (nDiff > 1e-12) return { ...out, rhoHat: Infinity, raised: true, code: 'RHO_INFINITE' };
    if (!Number.isFinite(out.rhoHat) || out.rhoHat >= c.rhoMax) return { ...out, raised: true, code: 'RICCATI_RHO_GE_LIMIT' };
  }
  if (!Number.isFinite(exitCos) || !Number.isFinite(stepRatio) || stepRatio >= c.stepRatioMax || exitCos < c.exitCosMin) return { ...out, raised: true, code: 'RICCATI_STEP_DIVERGENCE' };
  const tauR = passIdx <= 1 ? c.tauResK1 : c.tauResK2;
  const tauC = passIdx <= 1 ? c.tauCosK1 : c.tauCosK2;
  const srEff = c.outlierRmsThresh > 0 ? srClean : stepRatio;
  if (passIdx >= c.kMax) return { ...out, shouldHalt: true, code: 'HALT_MAX_K' };
  if (passIdx >= c.kMin && srEff < tauR && exitCos >= tauC) return { ...out, shouldHalt: true, code: 'HALT_NORM_GATE' };
  return { ...out, code: 'CONTINUE' };
}

/**
 * The toy loop map. F(h) = h* + rho U T U^T (h - h*): U has 6 orthonormal columns in 128 channels,
 * T is block upper triangular with scaled-rotation blocks of modulus 1, m2, m3 on the diagonal, so
 * the eigenvalues of the linear part are rho m_k exp(+-i theta_k) and its spectral radius is rho.
 * The blocks above the diagonal make it non-normal: single steps may grow more than rho suggests.
 */
export function makeLoopMap(seed = SEEDS[0]) {
  const rand = mulberry32(0x100b + seed * 7919);
  const g = gaussian(rand);
  const U = doubleGsBasis(Array.from({ length: RANK }, () => Array.from({ length: DIM }, g)));
  const theta = [0.5 + 0.45 * rand(), 1.5 + 1.2 * rand(), 0.4 + 2.2 * rand()];
  const mod = [1, 0.6 + 0.25 * rand(), 0.3 + 0.25 * rand()];
  const couple = 0.1 + 0.45 * rand();
  const T = Array.from({ length: RANK }, () => new Array(RANK).fill(0));
  for (let k = 0; k < 3; k += 1) {
    const c = mod[k] * Math.cos(theta[k]);
    const s = mod[k] * Math.sin(theta[k]);
    T[2 * k][2 * k] = c;
    T[2 * k][2 * k + 1] = -s;
    T[2 * k + 1][2 * k] = s;
    T[2 * k + 1][2 * k + 1] = c;
    for (let j = 2 * k + 2; j < RANK; j += 1) {
      T[2 * k][j] = couple * g();
      T[2 * k + 1][j] = couple * g();
    }
  }
  const r0 = 4.4;
  const phi = 6.283 * rand();
  const z0 = [r0 * Math.cos(phi), r0 * Math.sin(phi), 0.4 * r0 * g(), 0.4 * r0 * g(), 0.25 * r0 * g(), 0.25 * r0 * g()];
  const hStar = Array.from({ length: DIM }, (_, i) => (i === SPIKE ? 9 : 0.5 * g()));
  const lift = (z) => {
    const v = new Array(DIM).fill(0);
    for (let k = 0; k < RANK; k += 1) for (let i = 0; i < DIM; i += 1) v[i] += z[k] * U[k][i];
    return v;
  };
  const coords = (h) => {
    const e = sub(h, hStar);
    return U.map((u) => dot(u, e));
  };
  const h0 = lift(z0).map((v, i) => v + hStar[i]);
  // Two nearly parallel keep columns: the case two Gram-Schmidt sweeps are there for.
  const a = 6.283 * rand();
  const c1 = lift([Math.cos(a), Math.sin(a), 0.35 * g(), 0.35 * g(), 0, 0]).map((v) => v + 0.02 * g());
  const c2raw = lift([0, 0, g(), g(), g(), g()]).map((v) => v + 0.05 * g());
  const qKeep = doubleGsBasis([c1, c1.map((v, i) => v + 2e-3 * c2raw[i])]);
  const apply = (h, rho) => {
    const z = coords(h);
    const up = lift(T.map((row) => dot(row, z)));
    return hStar.map((v, i) => v + rho * up[i]);
  };
  return { seed, U, T, theta, mod, couple, hStar, h0, qKeep, apply, coords };
}

/** Run K_max passes (plus `extra` for drawing), then apply sililoop's halting rule pass by pass. */
export function runLoop(map, { rho, damped = false, tauRes = 0.3, tauCos = HALT_DEFAULTS.tauCosK1, kMax = K_MAX, extra = 0 }) {
  const states = [map.h0];
  const raws = [null];
  const damp = [null];
  for (let p = 1; p <= kMax + extra; p += 1) {
    const prev = states[p - 1];
    const f = map.apply(prev, rho);
    raws.push(f);
    const r = damped ? dampedStep(prev, f, p >= 2 ? sub(prev, states[p - 2]) : null, map.qKeep) : null;
    damp.push(r);
    states.push(r && r.hNext ? r.hNext : f);
  }
  const cfg = { tauResK1: tauRes, tauResK2: tauRes, tauCosK1: tauCos, tauCosK2: tauCos, kMax };
  const passes = [null];
  for (let p = 1; p <= kMax; p += 1) passes.push(normGatedHalt(states[p - 1], states[p], p >= 2 ? sub(states[p - 1], states[p - 2]) : null, p, cfg));
  let halt = kMax;
  for (let p = 1; p <= kMax; p += 1) {
    if (passes[p].raised || passes[p].shouldHalt) { halt = p; break; }
  }
  const code = passes[halt].code;
  const ran = passes.slice(1, halt + 1);
  return {
    states, raws, damp, passes, halt, code,
    raised: passes[halt].raised,
    maxRho: Math.max(...ran.map((v) => v.rhoHat)),
    minCos: Math.min(...ran.map((v) => v.exitCos)),
    dist: states.map((h) => norm(sub(h, map.hStar))),
  };
}

const f2 = (x) => x.toFixed(2);
const f3 = (x) => x.toFixed(3);
const font = (px, weight = 400) => `${weight} ${px}px "JetBrains Mono", monospace`;
const niceStep = (x) => {
  const e = 10 ** Math.floor(Math.log10(x));
  const m = x / e;
  return (m >= 5 ? 5 : m >= 2 ? 2 : 1) * e;
};
const WHY = { HALT_NORM_GATE: 'norm gate', HALT_MAX_K: 'K_max', RICCATI_RHO_GE_LIMIT: 'ratio guard', RHO_INFINITE: 'ratio guard', RICCATI_STEP_DIVERGENCE: 'step guard' };

export default function mount(root) {
  root.textContent = '';
  const accent = accentOf(root);
  const st = { map: 0, rho: 0.5, damped: false, tau: 0.2, omega: 0 };
  const maps = new Map();
  const REVEAL_END = K_MAX + 1;
  let sim = null;
  let reveal = 0;
  let fitR = 0;
  let dirty = true;
  let loop = null;

  const top = controls(root, true);
  segmented(top, {
    label: 'Loop step',
    value: 'raw',
    options: [
      { value: 'raw', label: 'raw step F(h)' },
      { value: 'damped', label: 'damped step' },
    ],
    onChange: (v) => change(() => { st.damped = v === 'damped'; }, true),
  });
  button(top, { label: 'New map', title: 'Next seeded toy map', onClick: () => change(() => { st.map = (st.map + 1) % SEEDS.length; }, true) });
  button(top, { label: 'Replay', title: 'Replay the five passes', onClick: () => change(() => {}, true) });

  const stageNode = stage(root);
  const view = canvas2d(stageNode, {
    fill: true,
    label: 'Orbit of the loop state over five passes of a toy map, drawn as a path around its fixed point with each step coloured by its length ratio to the step before; a chart of that ratio per pass against the 0.618 limit; a table of ratio, relative step, outlier-cleaned step and cosine per pass with the stopping pass marked; and the 128 channels of the state with the one above eight times the root mean square marked.',
  });
  view.canvas.style.height = '100%';

  const bar = controls(root);
  const tight = (s, name) => { s.input.style.width = '88px'; s.input.setAttribute('aria-label', name); return s; };
  tight(slider(bar, { label: 'ρ(A)', min: 0.2, max: 1.4, step: 0.01, value: st.rho, format: f2, onChange: (v) => change(() => { st.rho = v; }) }), 'Spectral radius of the toy loop map');
  tight(slider(bar, { label: 'halt τ', min: 0.05, max: 1.2, step: 0.01, value: st.tau, format: f2, onChange: (v) => change(() => { st.tau = v; }) }), 'Halting threshold on the outlier-cleaned relative step');
  tight(slider(bar, { label: 'blend ω', min: -1, max: 1.5, step: 0.05, value: st.omega, format: (v) => (v === 0 ? 'off' : (v > 0 ? '+' : '−') + f2(Math.abs(v))), onChange: (v) => change(() => { st.omega = v; }) }), 'Extrapolation weight omega; zero is off');
  const out = readouts(root, [
    { key: 'halt', label: 'stops at' },
    { key: 'why', label: 'decided by' },
    { key: 'saved', label: 'passes saved' },
    { key: 'rho', label: 'max ratio' },
  ]);
  const note = statusLine(root);

  function compute() {
    if (!maps.has(st.map)) maps.set(st.map, makeLoopMap(SEEDS[st.map]));
    const map = maps.get(st.map);
    const run = runLoop(map, { rho: st.rho, damped: st.damped, tauRes: st.tau, extra: EXTRA });
    const K = run.halt;
    const shadow = (h) => map.coords(h).slice(0, 2);
    const pts = run.states.map(shadow);
    const targets = run.raws.map((f) => (f ? shadow(f) : null));
    const ghost = st.damped ? runLoop(map, { rho: st.rho, tauRes: st.tau }).states.map(shadow) : null;
    const ext = !run.raised && st.omega !== 0 ? loopcdExtrapolate(run.states[K - 1], run.states[K], st.omega) : null;
    const hPrime = ext ? shadow(ext.hOut) : null;
    let fit = 0;
    const grow = (p) => { if (p) fit = Math.max(fit, Math.hypot(p[0], p[1])); };
    pts.slice(0, K_MAX + 1).forEach(grow);
    if (st.damped) targets.slice(1, K + 1).forEach(grow);
    grow(hPrime);
    sim = {
      map, run, K, pts, targets, ghost, ext, hPrime,
      fit: fit * 1.12,
      keep2: [dot(map.U[0], map.qKeep[0]), dot(map.U[1], map.qKeep[0])],
      residual: norm(sub(map.apply(run.states[K], st.rho), run.states[K])),
      distPrime: ext ? norm(sub(ext.hOut, map.hStar)) : null,
    };
  }

  function explain() {
    const { run, K, ext } = sim;
    const v = run.passes[K];
    const rho = f2(st.rho);
    let s;
    if (run.code === 'RICCATI_RHO_GE_LIMIT' || run.code === 'RHO_INFINITE') {
      s = `Pass ${K}: this step is ${f3(v.rhoHat)} of the one before, not under 0.618034. <span class="bad">sililoop raises a contraction error: the loop is refused.</span> `;
      s += st.rho < PHI_INV
        ? `The spectral radius is only ${rho}, but this map is not normal: single steps can outgrow its eigenvalues. The guard reads measured steps.`
        : `Spectral radius ${rho}: ${st.rho >= 1 ? 'the raw map expands' : 'the raw map contracts too slowly'}. Try the damped step.`;
    } else if (run.code === 'RICCATI_STEP_DIVERGENCE') {
      s = `Pass ${K}: ${v.stepRatio >= STEP_RATIO_MAX ? `relative step ${f2(v.stepRatio)} is not under 1.5` : `cosine ${f3(v.exitCos)} is under 0.75`}. <span class="bad">sililoop raises: the loop is refused.</span> Try the damped step.`;
    } else if (st.damped) {
      s = ext ? `Damped step, spectral radius ${rho}: stops at pass ${K}, ${f2(run.dist[K])} from h*.` : `Damped: keep part × 0.55, the rest × 0.35 (at most 0.58 of the last step), total capped at 0.56 of the last step, at spectral radius ${rho}. Stops at pass ${K}. <span class="warn">Steps are bounded, the map is not:</span> h${K} is ${f2(run.dist[K])} from h*, and F would still move it ${f2(sim.residual)}.`;
    } else if (run.code === 'HALT_NORM_GATE') {
      s = `Pass ${K}: cleaned step ${f3(v.srClean)} &lt; τ ${f2(st.tau)}, cos ${f3(v.exitCos)} ≥ 0.35: <span class="ok">the norm gate halts</span>, saving ${K_MAX - K} of ${K_MAX} passes.`;
      if (v.outliers.length && !ext) s += ` Channel ${v.outliers.join(', ')} is left out of the cleaned step (raw step ${f3(v.stepRatio)}).`;
    } else {
      s = `The guards hold, but the cleaned step is still ${f3(v.srClean)} at pass ${K_MAX}, not under τ ${f2(st.tau)}: the loop runs all ${K_MAX} passes.`;
    }
    if (ext) {
      const g = ext.rep.indices;
      s += ` <span class="acc">h′ = h${K} ${st.omega > 0 ? '+' : '−'} ${f2(Math.abs(st.omega))}·(h${K} − h${K - 1})</span>${g.length ? `, channel ${g.join(', ')} (above 8 × rms) passed through` : ''}: distance to h* ${f2(run.dist[K])} → ${f2(sim.distPrime)}.`;
      return `${s} On SiliGemma E2B a blend of this form (ω = −0.6, layers 25–33 run twice) lowered GSM8K loss from 2.1174 to 2.0493 nats on 128 held-out items; WikiText-2 and Countdown did not improve, and three passes were worse than one on all three.`;
    }
    if (run.raised || st.damped) return `${s} Toy map; sililoop tests these guards on synthetic CPU states, not on a model.`;
    return `${s} Toy map; Silqing's published benchmarks used a fixed 3 passes.`;
  }

  function refresh() {
    compute();
    const { run, K } = sim;
    const cls = run.raised ? 'bad' : run.code === 'HALT_NORM_GATE' ? 'ok' : '';
    out.set('halt', `pass ${K} of ${K_MAX}`, cls);
    out.set('why', WHY[run.code], cls);
    out.set('saved', run.raised ? 'refused' : `${K_MAX - K} of ${K_MAX}`, run.raised ? 'bad' : K < K_MAX ? 'acc' : '');
    out.set('rho', K >= 2 ? f3(run.maxRho) : '– (pass 1)', run.maxRho >= RICCATI_RHO_MAX ? 'bad' : '');
    note.set(explain());
    dirty = true;
  }

  function change(fn, replay = false) {
    fn();
    refresh();
    if (replay && !reducedMotion()) reveal = 0;
    loop.kick();
  }

  const ROW = 14;
  const ROWS = 5;
  function geom() {
    const W = view.width;
    const wide = W >= 520;
    const tableH = ROWS * ROW + 2;
    const g = { W, wide };
    if (wide) {
      const S = Math.round(clamp(W * 0.42, 236, 262));
      g.orbit = { x: 0, y: 0, w: S, h: S };
      g.chart = { x: S + 12, y: 8, w: W - S - 22, h: S - tableH - 22 };
      g.strip = { x: 10, y: S + 8, w: W - 20 };
    } else {
      const oh = Math.round(W * 0.74);
      g.orbit = { x: 0, y: 0, w: W, h: oh };
      g.chart = { x: 8, y: oh + 8, w: W - 16, h: 104 };
      g.strip = { x: 8, y: oh + 8 + 104 + 6 + tableH + 12, w: W - 16 };
    }
    g.table = { x: g.chart.x, y: g.chart.y + g.chart.h + 6, w: g.chart.w, h: tableH };
    g.gut = 44;
    g.strip.h = 54;
    g.H = g.strip.y + g.strip.h + 4;
    return g;
  }

  function place() {
    stageNode.style.height = `${geom().H + 2}px`;
  }

  const rhoColor = (v) => (v >= RICCATI_RHO_MAX ? INK.bad : accent);

  function draw() {
    const { ctx } = view;
    const g = geom();
    const { run, K, pts } = sim;
    const P5 = run.passes;
    const shown = Math.floor(reveal + 1e-9);
    ctx.clearRect(0, 0, view.width, view.height);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    const text = (s, x, y, color, align = 'left', px = 10, weight = 400) => {
      ctx.font = font(px, weight);
      ctx.fillStyle = color;
      ctx.textAlign = align;
      ctx.fillText(s, x, y);
    };
    const line = (x1, y1, x2, y2, color, lw = 1, dash = null) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.setLineDash(dash || []);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.setLineDash([]);
    };
    const ring = (x, y, r, color, lw = 1, fill = null) => {
      ctx.beginPath();
      ctx.arc(x, y, r, 0, TAU);
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.stroke();
    };
    // rho with a hat, drawn by hand: a combining circumflex lands beside the glyph in mono fonts.
    const rhoHatLabel = (x, y, color) => {
      text('ρ', x, y, color);
      const w = ctx.measureText('ρ').width;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x + w * 0.15, y - 7.5);
      ctx.lineTo(x + w * 0.5, y - 10);
      ctx.lineTo(x + w * 0.85, y - 7.5);
      ctx.stroke();
    };
    const segColor = (p) => (p === 1 ? INK.hi : rhoColor(P5[p].rhoHat));

    // ── orbit ────────────────────────────────────────────────────────────────────
    const o = g.orbit;
    ctx.save();
    ctx.beginPath();
    ctx.rect(o.x, o.y, o.w, o.h);
    ctx.clip();
    const cx = o.x + o.w / 2;
    const cy = o.y + o.h / 2 + 6;
    const k = (Math.min(o.w, o.h) / 2 - 22) / fitR;
    const P = (v) => [cx + v[0] * k, cy - v[1] * k];
    const unit = niceStep(fitR / 2.4);
    for (let r = unit; r * k < Math.max(o.w, o.h) * 0.75; r += unit) ring(cx, cy, r * k, INK.line, 1);
    line(o.x, cy, o.x + o.w, cy, INK.line);
    line(cx, o.y, cx, o.y + o.h, INK.line);
    if (st.damped) {
      const [kx, ky] = sim.keep2;
      const n = Math.hypot(kx, ky) || 1;
      const [ax, ay] = P(pts[0]);
      const L = o.w;
      line(ax - (kx / n) * L, ay + (ky / n) * L, ax + (kx / n) * L, ay - (ky / n) * L, rgba(accent, 0.22), 1, [2, 5]);
      const gh = sim.ghost.slice(0, K_MAX + 1).map(P);
      ctx.strokeStyle = rgba(INK.lo, 0.45);
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 4]);
      ctx.beginPath();
      gh.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.stroke();
      ctx.setLineDash([]);
      gh.slice(1).forEach(([x, y]) => ring(x, y, 1.6, rgba(INK.lo, 0.6), 1));
    }
    // continuation past K_max: where this step rule would go, never run
    const tail = clamp(reveal - K_MAX, 0, 1);
    if (tail > 0) {
      ctx.strokeStyle = rgba(INK.lo, 0.5 * tail);
      ctx.lineWidth = 1;
      ctx.setLineDash([1, 4]);
      ctx.beginPath();
      pts.slice(K_MAX).forEach((v, i) => { const [x, y] = P(v); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
      ctx.stroke();
      ctx.setLineDash([]);
    }
    for (let p = 1; p <= K_MAX; p += 1) {
      const t = clamp(reveal - (p - 1), 0, 1);
      if (t <= 0) break;
      const [x1, y1] = P(pts[p - 1]);
      const [xe, ye] = P(pts[p]);
      const x2 = x1 + (xe - x1) * t;
      const y2 = y1 + (ye - y1) * t;
      if (p > K) {
        line(x1, y1, x2, y2, rgba(INK.lo, 0.55), 1, [3, 3]);
        continue;
      }
      if (st.damped && sim.targets[p]) {
        const [tx, ty] = P(sim.targets[p]);
        line(x1, y1, tx, ty, rgba(INK.mid, 0.35 * t), 1, [1, 3]);
        ctx.strokeStyle = rgba(INK.mid, 0.6 * t);
        ctx.lineWidth = 1;
        ctx.strokeRect(tx - 2.5, ty - 2.5, 5, 5);
      }
      const col = segColor(p);
      ctx.globalCompositeOperation = 'lighter';
      line(x1, y1, x2, y2, rgba(col, 0.2), 6);
      ctx.globalCompositeOperation = 'source-over';
      line(x1, y1, x2, y2, col, 1.8);
      const len = Math.hypot(x2 - x1, y2 - y1);
      if (len > 12) {
        const ux = (x2 - x1) / len;
        const uy = (y2 - y1) / len;
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.moveTo(x2 - ux * 2, y2 - uy * 2);
        ctx.lineTo(x2 - ux * 9 - uy * 3.2, y2 - uy * 9 + ux * 3.2);
        ctx.lineTo(x2 - ux * 9 + uy * 3.2, y2 - uy * 9 - ux * 3.2);
        ctx.fill();
      }
    }
    ring(cx, cy, 4, INK.mid, 1);
    line(cx - 7, cy, cx + 7, cy, INK.mid);
    line(cx, cy - 7, cx, cy + 7, INK.mid);
    text('h*', cx - 8, cy - 8, INK.mid, 'right', 10);
    let lastLab = null;
    for (let p = 0; p <= Math.min(shown, K_MAX); p += 1) {
      const [x, y] = P(pts[p]);
      const ran = p <= K;
      ring(x, y, p === 0 ? 3.2 : 2.6, ran ? INK.hi : rgba(INK.lo, 0.7), 1, ran ? INK.bg : null);
      if (ran) ring(x, y, 1.2, INK.hi, 1, INK.hi);
      const r = Math.hypot(x - cx, y - cy) || 1;
      const lx = x + ((x - cx) / r) * 11;
      const ly = y + ((y - cy) / r) * 11 + 3.5;
      if (r > 14 && (!lastLab || Math.hypot(lx - lastLab[0], ly - lastLab[1]) > 13)) {
        text(p === 0 ? 'h0' : String(p), lx, ly, ran ? INK.mid : rgba(INK.lo, 0.7), 'center', 10);
        lastLab = [lx, ly];
      }
    }
    const haltCol = run.raised ? INK.bad : run.code === 'HALT_NORM_GATE' ? accent : INK.mid;
    const haltLab = run.raised ? 'refused' : run.code === 'HALT_NORM_GATE' ? 'halt' : 'K_max';
    if (reveal >= K) {
      const [x, y] = P(pts[K]);
      const burst = clamp(reveal - K, 0, 1);
      if (burst < 1) ring(x, y, 6 + burst * 16, rgba(haltCol, 0.7 * (1 - burst)), 1.5);
      ring(x, y, 6.5, haltCol, 1.5);
      if (run.raised) {
        line(x - 4, y - 4, x + 4, y + 4, haltCol, 1.6);
        line(x - 4, y + 4, x + 4, y - 4, haltCol, 1.6);
      }
      let up = y > o.y + 44;
      // Keep the halt label off the last pass label.
      if (lastLab && Math.hypot(lastLab[0] - x, lastLab[1] - (up ? y - 11 : y + 19)) < 16) up = !up;
      text(haltLab, clamp(x, o.x + 26, o.x + o.w - 26), up ? y - 11 : y + 19, haltCol, 'center', 10, 500);
      if (sim.hPrime) {
        const [hx, hy] = P(sim.hPrime);
        line(x, y, hx, hy, accent, 1.2, [4, 3]);
        ctx.fillStyle = accent;
        ctx.beginPath();
        ctx.moveTo(hx, hy - 5);
        ctx.lineTo(hx + 5, hy);
        ctx.lineTo(hx, hy + 5);
        ctx.lineTo(hx - 5, hy);
        ctx.fill();
        text('h′', hx + 8, hy + 4, accent, 'left', 11, 500);
      }
    }
    text('orbit of the loop state, toy map', o.x + 10, o.y + 15, INK.lo);
    text(st.damped ? 'dashed: raw F · line: keep axis' : '2-D shadow of 128 channels', o.x + 10, o.y + 28, INK.lo);
    const dl = `‖h${K} − h*‖ = ${f2(run.dist[K])}${sim.distPrime !== null ? ` · h′ ${f2(sim.distPrime)}` : ''}`;
    text(dl, o.x + 10, o.y + o.h - 8, INK.mid);
    ctx.restore();
    if (g.wide) line(o.w + 0.5, 8, o.w + 0.5, o.h - 8, INK.line);
    else line(8, o.h + 0.5, g.W - 8, o.h + 0.5, INK.line);

    // ── step-length ratio per pass ───────────────────────────────────────────────
    const c = g.chart;
    const YMAX = 1.2;
    const x0 = c.x + g.gut;
    const x1 = c.x + c.w;
    const yT = c.y + 18;
    const yB = c.y + c.h;
    const cw = (x1 - x0) / K_MAX;
    const colX = (p) => x0 + (p - 0.5) * cw;
    const Y = (v) => yB - (Math.min(v, YMAX) / YMAX) * (yB - yT);
    const t = g.table;
    if (reveal >= K) {
      ctx.fillStyle = rgba(haltCol, 0.09);
      ctx.fillRect(colX(K) - cw / 2 + 1, yT, cw - 2, t.y + t.h - yT);
    }
    ctx.fillStyle = rgba(INK.bad, 0.07);
    ctx.fillRect(x0, yT, x1 - x0, Y(RICCATI_RHO_MAX) - yT);
    const title = g.wide || c.w > 360 ? 'step-length ratio per pass' : 'step ratio';
    text(title, c.x, c.y + 8, INK.lo);
    const titleEnd = c.x + ctx.measureText(title).width;
    for (const v of [0, 0.5, 1]) {
      line(x0, Y(v), x1, Y(v), INK.line);
      text(v.toFixed(1), x0 - 6, Y(v) + 3.5, INK.lo, 'right');
    }
    if (st.rho <= YMAX) {
      line(x0, Y(st.rho), x1, Y(st.rho), rgba(INK.mid, 0.5), 1, [1, 4]);
      const clash = Math.abs(st.rho - RICCATI_RHO_MAX) < 0.1 || (st.damped && Math.abs(st.rho - DAMPER.rhoTotalGuard) < 0.12);
      if (!clash) text('ρ(A)', x0 + 4, Y(st.rho) - 3, INK.mid);
    } else text(`ρ(A) ${f2(st.rho)} ▲`, x0 + 4, yT + 11, INK.mid);
    line(x0, Y(RICCATI_RHO_MAX), x1, Y(RICCATI_RHO_MAX), INK.bad, 1, [5, 4]);
    const tag = (str, y, color) => {
      ctx.font = font(10);
      const w = ctx.measureText(str).width;
      ctx.fillStyle = rgba(INK.bg, 0.75);
      ctx.fillRect(x1 - w - 4, y - 9, w + 4, 12);
      text(str, x1 - 2, y, color, 'right');
    };
    tag('refuse ≥ 0.618', Y(RICCATI_RHO_MAX) - 4, INK.bad);
    if (st.damped) {
      line(x0, Y(DAMPER.rhoTotalGuard), x1, Y(DAMPER.rhoTotalGuard), rgba(accent, 0.75), 1, [2, 3]);
      tag('damper cap 0.56', Y(DAMPER.rhoTotalGuard) + 11, accent);
    }
    if (reveal >= 1) text('–', colX(1), yB - 5, INK.lo, 'center');
    for (let p = 2; p <= Math.min(shown, K_MAX); p += 1) {
      const v = P5[p].rhoHat;
      const dim = p > K ? 0.35 : 1;
      const col = rhoColor(v);
      const x = colX(p);
      line(x, yB, x, Y(v), rgba(col, 0.9 * dim), 2);
      if (v > YMAX) {
        text(`▲ ${f2(v)}`, x, yT + 11, rgba(col, dim), 'center');
      } else {
        ctx.globalCompositeOperation = 'lighter';
        ring(x, Y(v), 6, rgba(col, 0), 0, rgba(col, 0.18 * dim));
        ctx.globalCompositeOperation = 'source-over';
        ring(x, Y(v), 3.2, rgba(col, dim), 1.5, INK.bg);
      }
    }
    if (reveal >= K) {
      ctx.font = font(10, 500);
      const half = ctx.measureText(haltLab).width / 2;
      const lx = Math.max(colX(K), titleEnd + 8 + half);
      text(haltLab, Math.min(lx, x1 - half), c.y + 8, haltCol, 'center', 10, 500);
    }

    // ── per-pass table: what evaluate_norm_gated_halt measures ───────────────────
    const rows = [
      ['pass', (p) => String(p), () => INK.mid],
      ['ρ̂', (p) => (p >= 2 ? f3(P5[p].rhoHat) : '–'), (p) => (p >= 2 ? rhoColor(P5[p].rhoHat) : INK.lo)],
      ['step', (p) => f3(P5[p].stepRatio), (p) => (P5[p].stepRatio >= STEP_RATIO_MAX ? INK.bad : INK.mid)],
      ['clean', (p) => f3(P5[p].srClean), (p) => (P5[p].srClean < st.tau ? accent : INK.mid)],
      ['cos', (p) => f3(P5[p].exitCos), (p) => (P5[p].exitCos < EXIT_COS_MIN ? INK.bad : INK.mid)],
    ];
    rows.forEach(([name, val, colr], r) => {
      const y = t.y + 11 + r * ROW;
      if (name === 'ρ̂') rhoHatLabel(t.x, y, INK.lo);
      else text(name, t.x, y, INK.lo);
      for (let p = 1; p <= Math.min(shown, K_MAX); p += 1) {
        text(val(p), colX(p), y, p > K ? rgba(INK.lo, 0.6) : colr(p), 'center', 10, r === 0 ? 500 : 400);
      }
    });

    // ── 128 channels: the outlier guard and the extrapolation step ───────────────
    const s = g.strip;
    line(s.x, s.y - 4.5, s.x + s.w, s.y - 4.5, INK.line);
    const kp = clamp(Math.min(shown, K), 1, K_MAX);
    const h = run.states[kp];
    const hb = run.states[kp - 1];
    const rep = detectOutliers(h, HALT_DEFAULTS.outlierRmsThresh);
    const bw = s.w / DIM;
    const hA = 16;
    const yA = s.y + 10 + hA;
    const CAP = 12;
    text(s.w > 400 ? `|h${kp}| / rms per channel` : `|h${kp}| / rms`, s.x, s.y + 7, INK.lo);
    text(`- - 8 × rms${rep.indices.length ? `: ch ${rep.indices.join(', ')}` : ''}`, s.x + s.w, s.y + 7, INK.warn, 'right');
    for (let i = 0; i < DIM; i += 1) {
      const ratio = Math.abs(h[i]) / rep.rms;
      const bh = Math.sqrt(Math.min(ratio, CAP) / CAP) * hA;
      ctx.fillStyle = ratio > HALT_DEFAULTS.outlierRmsThresh ? INK.warn : rgba(INK.mid, 0.55);
      ctx.fillRect(s.x + i * bw + 0.25, yA - bh, Math.max(1, bw - 0.6), bh);
    }
    const yLim = yA - Math.sqrt(HALT_DEFAULTS.outlierRmsThresh / CAP) * hA;
    line(s.x, yLim, s.x + s.w, yLim, rgba(INK.warn, 0.7), 1, [3, 3]);
    const on = !!sim.ext && kp === K;
    const hB = 8;
    const yM = yA + 12 + hB;
    let dMax = 1e-9;
    for (let i = 0; i < DIM; i += 1) dMax = Math.max(dMax, Math.abs(h[i] - hb[i]));
    text(on ? `ω·(h${kp} − h${kp - 1}) added` : `step h${kp} − h${kp - 1}`, s.x, yA + 10, on ? accent : INK.lo);
    if (on && sim.ext.rep.indices.length) text(`ch ${sim.ext.rep.indices.join(', ')} passed through`, s.x + s.w, yA + 10, INK.warn, 'right');
    line(s.x, yM, s.x + s.w, yM, INK.line);
    for (let i = 0; i < DIM; i += 1) {
      const v = ((h[i] - hb[i]) / dMax) * hB * (on && st.omega < 0 ? -1 : 1);
      const x = s.x + i * bw + 0.25;
      const w = Math.max(1, bw - 0.6);
      if (on && sim.ext.rep.indices.includes(i)) {
        ctx.strokeStyle = INK.warn;
        ctx.lineWidth = 1;
        ctx.strokeRect(x - 0.5, yM - hB, w + 1, 2 * hB);
      } else {
        ctx.fillStyle = on ? rgba(accent, 0.85) : rgba(INK.lo, 0.7);
        ctx.fillRect(x, v > 0 ? yM - v : yM, w, Math.abs(v));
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
  fitR = sim.fit;
  loop = animate(root, (time, dt) => {
    const still = reducedMotion();
    let moving = false;
    if (reveal < REVEAL_END) {
      reveal = still ? REVEAL_END : Math.min(REVEAL_END, reveal + dt / 0.55);
      moving = true;
    }
    if (Math.abs(fitR - sim.fit) > sim.fit * 0.002) {
      fitR = still ? sim.fit : fitR + (sim.fit - fitR) * (1 - Math.exp(-dt * 9));
      moving = true;
    } else fitR = sim.fit;
    if (!dirty && !moving) return;
    dirty = false;
    draw();
  });
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { dirty = true; if (loop) loop.kick(); });

  return {
    destroy() {
      loop.stop();
      view.destroy();
      root.textContent = '';
    },
  };
}
