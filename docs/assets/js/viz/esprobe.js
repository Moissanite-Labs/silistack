// Learning with forward passes only: silitrain's probe-direction families and its seeded
// antithetic-ES commit/rollback loop, run live. Exact estimator, toy objective.
//
// Followed from the silitrain repository, silitrain/es_core.py:
//   - plastic_ratio(), plastic_phid_alphas(), ndtri_acklam(), gram_schmidt_orthonormal_cols() and
//     plastic_phid_qmc_pairs(): phi solves x^(d+1) = x + 1 by safeguarded Newton, alpha_j =
//     frac(phi^-(j+1)), u_k = (u0 + k*alpha) mod 1 clamped to [1e-6, 1 - 1e-6], inverse normal CDF,
//     one random orthogonal turn, each block of 64 rescaled to L2 = sqrt(64).
//   - rademacher_antithetic_pairs(), gaussian_antithetic_pairs(), d4_24cell_pairs().
//   - antithetic_es_gradient(), loo_roll_gradient(), eta_cosine_schedule().
//   - run_seeded_es_optimization(): step_seed = seed*1000003 + step*9176 + 17, probes at
//     theta +/- sigma*eps, candidate theta + eta*g, ROLLBACK to the best snapshot when the
//     candidate reward is below the best reward, otherwise COMMIT. It accepts the kinds
//     plastic_qmc, rademacher and gaussian only, and always uses the antithetic estimator.
// The library draws from Python's random.Random. pyRandom() ports that generator (MT19937 with
// CPython's seeding, random() and gauss()), so a seed gives the same directions here as there;
// checked against the Python functions to about 1e-13 (the remaining gap is libm rounding).
// Chosen for the demo, not taken from the repo: the objective (a rotated quadratic in d = 64 with
// condition number 30 plus a small cosine ripple, seeded), theta0 = 0, the 1,200-pass budget that
// fixes the step count T, the pair slider, and two things the bundled loop does not do: running
// LOO-ROLL inside the loop (2P one-sided probes, the + half of 2P generated pairs) and the 4-D
// linear-reward check shown for the 24-cell. sigma = 0.05, eta 0.4 -> 0.05 and seed 202611 are the
// repo self-test's values. Snapshot SHA-256 digests and input validation are left out.

import { accentOf, animate, button, canvas2d, clamp, controls, el, gaussian, INK, mulberry32, project, readouts, reducedMotion, rgba, rotX, rotY, sci, segmented, slider, stage, statusLine } from '../lib/kit.js';

export const QMC_BLOCK_DIM = 64;
export const DIM = 64;
export const BUDGET = 1200;
export const SEED = 202611;
export const ETA_MAX = 0.4;
export const ETA_MIN = 0.05;
const SIGMAS = [0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5];
const RUN_SECONDS = 8;

/** Python's random.Random(seed) for a non-negative integer seed below 2^53: random() and gauss(). */
export function pyRandom(seed) {
  const N = 624;
  const mt = new Uint32Array(N);
  const key = [];
  let n = Math.abs(seed);
  do { key.push(n % 4294967296 >>> 0); n = Math.floor(n / 4294967296); } while (n > 0);
  mt[0] = 19650218;
  for (let i = 1; i < N; i += 1) mt[i] = (Math.imul(1812433253, mt[i - 1] ^ (mt[i - 1] >>> 30)) + i) >>> 0;
  let i = 1;
  let j = 0;
  for (let k = Math.max(N, key.length); k > 0; k -= 1) {
    mt[i] = ((mt[i] ^ Math.imul(mt[i - 1] ^ (mt[i - 1] >>> 30), 1664525)) + key[j] + j) >>> 0;
    i += 1;
    j += 1;
    if (i >= N) { mt[0] = mt[N - 1]; i = 1; }
    if (j >= key.length) j = 0;
  }
  for (let k = N - 1; k > 0; k -= 1) {
    mt[i] = ((mt[i] ^ Math.imul(mt[i - 1] ^ (mt[i - 1] >>> 30), 1566083941)) - i) >>> 0;
    i += 1;
    if (i >= N) { mt[0] = mt[N - 1]; i = 1; }
  }
  mt[0] = 0x80000000;
  let idx = N;
  const u32 = () => {
    if (idx >= N) {
      for (let k = 0; k < N; k += 1) {
        const y = (mt[k] & 0x80000000) | (mt[(k + 1) % N] & 0x7fffffff);
        mt[k] = mt[(k + 397) % N] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
      }
      idx = 0;
    }
    let y = mt[idx];
    idx += 1;
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= y >>> 18;
    return y >>> 0;
  };
  const random = () => ((u32() >>> 5) * 67108864 + (u32() >>> 6)) / 9007199254740992;
  let spare = null;
  const gauss = () => {
    let z = spare;
    spare = null;
    if (z === null) {
      const x2pi = random() * 2 * Math.PI;
      const g2rad = Math.sqrt(-2 * Math.log(1 - random()));
      z = Math.cos(x2pi) * g2rad;
      spare = Math.sin(x2pi) * g2rad;
    }
    return z;
  };
  return { random, gauss };
}

/** Acklam's rational approximation to the standard normal inverse CDF, p in (0, 1). */
export function ndtriAcklam(p) {
  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
  const tail = (q) => (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  if (p < 0.02425) return tail(Math.sqrt(-2 * Math.log(p)));
  if (p > 1 - 0.02425) return -tail(Math.sqrt(-2 * Math.log(1 - p)));
  const q = p - 0.5;
  const r = q * q;
  return ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

/** Root > 1 of x^(dim+1) = x + 1: the golden ratio for dim 1, the plastic ratio for dim 2. */
export function plasticRatio(dim = QMC_BLOCK_DIM) {
  let x = 1 + 1 / dim;
  for (let it = 0; it < 80; it += 1) {
    const xp = x ** dim;
    const step = (xp * x - x - 1) / ((dim + 1) * xp - 1);
    let xn = x - step;
    if (xn <= 1) xn = 0.5 * (1 + x);
    x = xn;
    if (Math.abs(step) < 1e-15) break;
  }
  return x;
}

/** Kronecker multipliers frac(phi^-(j+1)), j = 0..dim-1. */
export function plasticAlphas(dim = QMC_BLOCK_DIM) {
  const phi = plasticRatio(dim);
  const out = [];
  let cur = 1 / phi;
  for (let j = 0; j < dim; j += 1) {
    out.push(cur - Math.floor(cur));
    cur /= phi;
  }
  return out;
}

/** Double-pass modified Gram-Schmidt on the columns of a square matrix. Returns q[row][col]. */
export function gramSchmidtCols(mat, tol = 1e-12) {
  const n = mat.length;
  const cols = [];
  for (let c = 0; c < mat[0].length; c += 1) {
    const v = new Float64Array(n);
    for (let r = 0; r < n; r += 1) v[r] = mat[r][c];
    for (let pass = 0; pass < 2; pass += 1) {
      for (const prev of cols) {
        let dot = 0;
        for (let r = 0; r < n; r += 1) dot += v[r] * prev[r];
        for (let r = 0; r < n; r += 1) v[r] -= dot * prev[r];
      }
    }
    let s = 0;
    for (let r = 0; r < n; r += 1) s += v[r] * v[r];
    const norm = Math.sqrt(s);
    if (norm > tol) cols.push(v.map((x) => x / norm));
  }
  return Array.from({ length: n }, (_, r) => cols.map((col) => col[r]));
}

export function rademacherPairs(dim, nPairs, seed) {
  const rng = pyRandom(seed);
  const out = [];
  for (let p = 0; p < nPairs; p += 1) {
    const v = Array.from({ length: dim }, () => (rng.random() >= 0.5 ? 1 : -1));
    out.push(v, v.map((x) => -x));
  }
  return out;
}

export function gaussianPairs(dim, nPairs, seed) {
  const rng = pyRandom(seed);
  const out = [];
  for (let p = 0; p < nPairs; p += 1) {
    const v = Array.from({ length: dim }, () => rng.gauss());
    out.push(v, v.map((x) => -x));
  }
  return out;
}

/** Block-64 plastic-ratio Kronecker directions. `detail.torus` receives block 0's torus points u_k. */
export function plasticQmcPairs(numel, nPairs, seed, detail = null, blockDim = QMC_BLOCK_DIM) {
  const rng = pyRandom(seed % 2147483648); // seed & 0x7FFFFFFF for a non-negative seed
  const alphas = plasticAlphas(blockDim);
  const nBlocks = Math.floor((numel + blockDim - 1) / blockDim);
  const u0 = Array.from({ length: nBlocks }, () => Array.from({ length: blockDim }, () => rng.random()));
  const q = gramSchmidtCols(Array.from({ length: blockDim }, () => Array.from({ length: blockDim }, () => rng.gauss())));
  const target = Math.sqrt(blockDim);
  const out = [];
  if (detail) detail.torus = [];
  for (let k = 1; k <= nPairs; k += 1) {
    const flat = [];
    for (let b = 0; b < nBlocks; b += 1) {
      const u = alphas.map((al, j) => Math.min(1 - 1e-6, Math.max(1e-6, (u0[b][j] + k * al) % 1)));
      if (detail && b === 0) detail.torus.push(u);
      const z0 = u.map(ndtriAcklam);
      const z = new Array(blockDim);
      let s = 0;
      for (let c = 0; c < blockDim; c += 1) {
        let acc = 0;
        for (let i = 0; i < blockDim; i += 1) acc += z0[i] * q[i][c];
        z[c] = acc;
        s += acc * acc;
      }
      const scale = target / Math.max(Math.sqrt(s), 1e-12);
      for (let c = 0; c < blockDim; c += 1) flat.push(z[c] * scale);
    }
    const pos = flat.slice(0, numel);
    out.push(pos, pos.map((x) => -x));
  }
  return out;
}

/** The 24 vertices of the 24-cell as 12 antithetic pairs: +/-e_i and (+/-1/2)^4. */
export function d4Pairs() {
  const pos = [];
  for (let a = 0; a < 4; a += 1) pos.push([0, 1, 2, 3].map((i) => (i === a ? 1 : 0)));
  for (const s1 of [-0.5, 0.5]) for (const s2 of [-0.5, 0.5]) for (const s3 of [-0.5, 0.5]) pos.push([0.5, s1, s2, s3]);
  const out = [];
  for (const v of pos) out.push(v.slice(), v.map((x) => -x + 0));
  return out;
}

/** g = 1/(2 sigma P) * sum_p (r_p+ - r_p-) eps_p */
export function antitheticGradient(posR, negR, dirs, sigma) {
  const scale = 1 / (2 * sigma * posR.length);
  const grad = new Array(dirs[0].length).fill(0);
  for (let p = 0; p < posR.length; p += 1) {
    const coeff = (posR[p] - negR[p]) * scale;
    for (let j = 0; j < grad.length; j += 1) grad[j] += coeff * dirs[p][j];
  }
  return grad;
}

/** A_i = r_i - mean of the other rewards (needs n >= 3). */
export function looRollAdvantages(rewards) {
  let tot = 0;
  for (const r of rewards) tot += r;
  return rewards.map((r) => r - (tot - r) / (rewards.length - 1));
}

/** g = 1/(sigma n) * sum_i A_i eps_i */
export function looRollGradient(rewards, dirs, sigma) {
  const advs = looRollAdvantages(rewards);
  const scale = 1 / (sigma * advs.length);
  const grad = new Array(dirs[0].length).fill(0);
  for (let i = 0; i < advs.length; i += 1) {
    const coeff = advs[i] * scale;
    for (let j = 0; j < grad.length; j += 1) grad[j] += coeff * dirs[i][j];
  }
  return grad;
}

export function etaCosine(step, nSteps, etaMax, etaMin) {
  if (nSteps === 1) return etaMin;
  const t = Math.max(0, Math.min(step, nSteps - 1));
  return etaMin + 0.5 * (etaMax - etaMin) * (1 + Math.cos((Math.PI * t) / (nSteps - 1)));
}

export const PAIR_GENERATORS = { plastic_qmc: plasticQmcPairs, rademacher: rademacherPairs, gaussian: gaussianPairs };
export const stepSeedOf = (seed, step) => seed * 1000003 + step * 9176 + 17;
export const stepsFor = (nPairs) => Math.floor((BUDGET - 1) / (2 * nPairs + 1));

/** The probe directions of one step. Antithetic: the + member of P pairs. LOO-ROLL: of 2P pairs. */
export function probeSet(kind, dim, nPairs, stepSeed, estimator = 'antithetic') {
  const gen = PAIR_GENERATORS[kind];
  if (!gen) throw new Error(`Unsupported perturbation_kind=${kind}`);
  const detail = {};
  const count = estimator === 'loo' ? 2 * nPairs : nPairs;
  const raw = gen(dim, count, stepSeed, detail);
  return { dirs: raw.filter((_, i) => i % 2 === 0), torus: detail.torus || null };
}

export function esInit(initial, rewardFn) {
  return { params: initial.slice(), bestParams: initial.slice(), bestReward: rewardFn(initial), step: 0, commits: 0, rollbacks: 0 };
}

/** One iteration of run_seeded_es_optimization (estimator 'loo' is this demo's variant). */
export function esStep(run, cfg) {
  const { rewardFn, nSteps, nPairs, sigma, etaMax, etaMin, seed, kind, estimator = 'antithetic' } = cfg;
  const { dirs, torus } = probeSet(kind, run.params.length, nPairs, stepSeedOf(seed, run.step), estimator);
  const at = (eps, sign) => rewardFn(run.params.map((v, j) => v + sign * sigma * eps[j]));
  let grad;
  let weights;
  if (estimator === 'loo') {
    const rewards = dirs.map((eps) => at(eps, 1));
    weights = looRollAdvantages(rewards);
    grad = looRollGradient(rewards, dirs, sigma);
  } else {
    const posR = dirs.map((eps) => at(eps, 1));
    const negR = dirs.map((eps) => at(eps, -1));
    weights = posR.map((r, p) => r - negR[p]);
    grad = antitheticGradient(posR, negR, dirs, sigma);
  }
  const eta = etaCosine(run.step, nSteps, etaMax, etaMin);
  const candidate = run.params.map((v, j) => v + eta * grad[j]);
  const candReward = rewardFn(candidate);
  const prevBest = run.bestReward;
  let action;
  if (candReward < run.bestReward) {
    run.params = run.bestParams.slice();
    run.rollbacks += 1;
    action = 'ROLLBACK';
  } else {
    run.params = candidate;
    run.bestReward = candReward;
    run.bestParams = candidate.slice();
    run.commits += 1;
    action = 'COMMIT';
  }
  run.step += 1;
  return { action, eta, candReward, prevBest, bestReward: run.bestReward, dirs, weights, grad, torus };
}

/** Toy objective: loss = sum_i lam_i x_i^2 / 2 + ripple (1 - cos(omega x_i)), x = Q (theta - theta*). */
export function makeToy({ dim = DIM, kappa = 30, ripple = 0.01, omega = 12, seed = 0x5171 } = {}) {
  const g = gaussian(mulberry32(seed));
  const q = gramSchmidtCols(Array.from({ length: dim }, () => Array.from({ length: dim }, () => g())));
  const lam = Array.from({ length: dim }, (_, i) => kappa ** (-i / (dim - 1)));
  const star = Array.from({ length: dim }, () => g());
  const coords = (theta) => q.map((row) => {
    let x = 0;
    for (let j = 0; j < dim; j += 1) x += row[j] * (theta[j] - star[j]);
    return x;
  });
  const loss = (theta) => coords(theta).reduce((s, x, i) => s + 0.5 * lam[i] * x * x + ripple * (1 - Math.cos(omega * x)), 0);
  const rewardGrad = (theta) => {
    const x = coords(theta);
    const out = new Array(dim).fill(0);
    for (let i = 0; i < dim; i += 1) {
      const d = -(lam[i] * x[i] + ripple * omega * Math.sin(omega * x[i]));
      for (let j = 0; j < dim; j += 1) out[j] += q[i][j] * d;
    }
    return out;
  };
  return { dim, loss, reward: (theta) => -loss(theta), rewardGrad, lam, star, q };
}

export const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
export const norm = (a) => Math.sqrt(dot(a, a));
export const cosine = (a, b) => dot(a, b) / (norm(a) * norm(b) || 1);

/**
 * The 24-cell fed to the repo's estimators on a linear reward R = a.theta in 4-D, next to the
 * three loop kinds truncated to 4 coordinates with the same 24 forward passes.
 */
export function d4Check(a, sigma, seed, estimator = 'antithetic') {
  const all = d4Pairs();
  const plus = all.filter((_, i) => i % 2 === 0);
  const frame = [0, 1, 2, 3].map((r) => [0, 1, 2, 3].map((c) => plus.reduce((s, v) => s + v[r] * v[c], 0)));
  const estimate = (dirs, members) => {
    if (estimator === 'loo') return looRollGradient(members.map((v) => sigma * dot(a, v)), members, sigma);
    return antitheticGradient(dirs.map((v) => sigma * dot(a, v)), dirs.map((v) => -sigma * dot(a, v)), dirs, sigma);
  };
  const g = estimate(plus, all);
  const scale = estimator === 'loo' ? (4 * 23) / 24 : 4;
  const rows = [{ key: 'd4', g, cos: cosine(g, a) }];
  for (const kind of ['gaussian', 'rademacher', 'plastic_qmc']) {
    const dirs = probeSet(kind, 4, 12, seed, 'antithetic').dirs;
    const members = probeSet(kind, 4, 12, seed, 'loo').dirs;
    const gk = estimate(dirs, members);
    rows.push({ key: kind, g: gk, cos: cosine(gk, a) });
  }
  return { rows, frame, scale, maxErr: Math.max(...g.map((v, i) => Math.abs(scale * v - a[i]))) };
}

// ── rendering ────────────────────────────────────────────────────────────────────────

const KINDS = {
  gaussian: { label: 'Gaussian', short: 'Gauss', name: 'Gaussian pairs', dash: [] },
  rademacher: { label: 'Rademacher', short: 'Radem', name: 'Rademacher pairs', dash: [5, 3] },
  plastic_qmc: { label: 'Plastic QMC', short: 'QMC', name: 'Plastic-ratio QMC', dash: [1.5, 3] },
  d4: { label: '24-cell', short: '24-cell', name: 'The 24-cell' },
};
const LOOP_KINDS = ['gaussian', 'rademacher', 'plastic_qmc'];
const QMC_AXES = [[0, 1], [25, 51]];
const font = (px) => `${px}px "JetBrains Mono", monospace`;
const crisp = (v) => Math.round(v) + 0.5;
const int = (n) => n.toLocaleString('en-US');
const f2 = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));
const rot4 = ([x, y, z, w], a, b) => [Math.cos(a) * x - Math.sin(a) * w, Math.cos(b) * y - Math.sin(b) * z, Math.sin(b) * y + Math.cos(b) * z, Math.sin(a) * x + Math.cos(a) * w];

export default function mount(root) {
  root.textContent = '';
  const accent = accentOf(root);
  const toy = makeToy();
  const theta0 = new Array(DIM).fill(0);
  const L0 = toy.loss(theta0);
  const alphas = plasticAlphas();
  const alphas2 = plasticAlphas(2);
  const cell = d4Pairs();
  const cellEdges = [];
  for (let i = 0; i < 24; i += 1) for (let j = i + 1; j < 24; j += 1) if (Math.abs(dot(cell[i], cell[j]) - 0.5) < 1e-9) cellEdges.push([i, j]);

  const st = { kind: 'plastic_qmc', pairs: 6, sig: 3, est: 'antithetic', running: true, grad: 0 };
  let run = null;
  let hist = null;
  let last = null;
  let trail = [];
  let curves = {};
  let check = null;
  let acc = 0;
  let dirty = true;
  let loop = null;

  const isLoop = () => st.kind !== 'd4';
  const sigma = () => SIGMAS[st.sig];
  const steps = () => stepsFor(st.pairs);
  const config = () => ({ rewardFn: toy.reward, nSteps: steps(), nPairs: st.pairs, sigma: sigma(), etaMax: ETA_MAX, etaMin: ETA_MIN, seed: SEED, kind: st.kind, estimator: st.est });

  // ── controls ──
  const top = controls(root, true);
  const compact = (root.clientWidth || 640) < 440;
  segmented(top, {
    label: 'Probe-direction family',
    value: st.kind,
    options: Object.entries(KINDS).map(([value, k]) => ({ value, label: compact ? k.short : k.label })),
    onChange: (v) => { st.kind = v; restart(true); },
  });

  const stageNode = stage(root);
  const view = canvas2d(stageNode, {
    fill: true,
    label: 'Left: where the selected family places its probe directions, as a two-dimensional view of 64-dimensional vectors (or the rotating 24-cell). Right: toy loss on a log scale against forward passes for the seeded commit and rollback loop, with rejected candidates marked above the curve.',
  });
  view.canvas.style.height = '100%';

  segmented(top, {
    label: 'Gradient estimator',
    value: st.est,
    options: [{ value: 'antithetic', label: 'antithetic' }, { value: 'loo', label: 'LOO-ROLL' }],
    onChange: (v) => { st.est = v; curves = {}; restart(true); },
  });

  const bar = controls(root);
  const pairSlider = slider(bar, { label: 'pairs n', min: 2, max: 24, step: 1, value: st.pairs, format: (v) => String(v), onChange: (v) => { st.pairs = v; curves = {}; restart(true); } });
  const sigSlider = slider(bar, { label: 'σ', min: 0, max: SIGMAS.length - 1, step: 1, value: st.sig, format: (v) => SIGMAS[v].toFixed(2), onChange: (v) => { st.sig = v; curves = {}; restart(true); } });
  for (const s of [pairSlider, sigSlider]) s.input.style.width = compact ? '120px' : '100px';
  const stepBtn = button(bar, { label: 'Step', onClick: () => {
    if (!isLoop()) { st.grad += 1; restart(false); return; }
    st.running = false;
    if (run.step >= steps()) reset();
    doStep();
    sync();
    note.set(`${tag()} ${stepText()}`);
    loop.kick();
  } });
  const runBtn = button(bar, { label: 'Pause', onClick: () => {
    if (st.running) { st.running = false; note.set(`${tag()} Paused. ${summary()}`); } else { if (run.step >= steps()) reset(); st.running = true; note.set(`${tag()} ${familyNote()}`); }
    sync();
    loop.kick();
  } });
  const resetBtn = button(bar, { label: 'Reset', onClick: () => restart(false) });

  const out = readouts(root, [
    { key: 'fwd', label: 'forward passes' },
    { key: 'bwd', label: 'backward passes' },
    { key: 'acts', label: 'commit/rollback' },
    { key: 'loss', label: 'toy loss' },
  ]);
  const note = statusLine(root);

  // ── model ──
  function reset() {
    run = esInit(theta0, toy.reward);
    hist = { x: [1], y: [L0], cand: [], ok: [] };
    curves[st.kind] = hist;
    trail = [];
    acc = 0;
    last = { ...probeSet(st.kind, DIM, st.pairs, stepSeedOf(SEED, 0), st.est), weights: null };
  }

  function doStep() {
    const truth = toy.rewardGrad(run.params);
    const r = esStep(run, config());
    hist.x.push(1 + run.step * (2 * st.pairs + 1));
    hist.y.push(-run.bestReward);
    hist.cand.push(-r.candReward);
    hist.ok.push(r.action === 'COMMIT');
    if (last && last.weights) trail = [last, ...trail].slice(0, 4);
    last = { ...r, cos: cosine(r.grad, truth) };
    dirty = true;
  }

  function restart(autorun) {
    if (isLoop()) {
      reset();
      st.running = autorun;
      note.set(`${tag()} ${familyNote()}${autorun ? '' : ` ${summary()}`}`);
    } else {
      st.running = false;
      const g = gaussian(mulberry32(0xd4 + st.grad * 977));
      const a = [g(), g(), g(), g()];
      check = { a, ...d4Check(a, sigma(), stepSeedOf(SEED, st.grad), st.est) };
      note.set(`${tag()} ${cellText()}`);
    }
    sync();
    dirty = true;
    if (loop) loop.kick();
  }

  const tag = () => (isLoop() ? '<span class="ok">Loop kind.</span>' : '<span class="warn">Generator only.</span>');
  const members = () => (st.est === 'loo' ? `${2 * st.pairs}\u00a0one-sided probes` : `${st.pairs}\u00a0±\u00a0pairs`);

  function familyNote() {
    const loo = st.est === 'loo' ? ' LOO-ROLL: one-sided probes, each baselined by the mean of the others. The repo’s loop always uses the antithetic estimate; this pairing is the demo’s.' : '';
    if (st.kind === 'gaussian') return `Each ε is 64 independent N(0, 1) draws, so lengths wander around 8 and points can clump.${loo}`;
    if (st.kind === 'rademacher') return `Each ε is a corner of {−1, +1}^64, length exactly 8; the cube counts probes per corner on coordinates 0, 1, 2.${loo}`;
    return `The loop’s default. Kronecker steps α_j = frac(φ^−(j+1)), φ = ${plasticRatio().toFixed(6)}: axes 0, 1 creep; axes 25, 51 step ${alphas[25].toFixed(3)}, ${alphas[51].toFixed(3)}, close to the 2-D plastic pair ${alphas2[0].toFixed(3)}, ${alphas2[1].toFixed(3)}.${loo}`;
  }

  function summary() {
    if (!run.step) return `Ready: T = ${steps()} steps of ${2 * st.pairs + 1} forward passes fit the ${int(BUDGET)}-pass budget.`;
    const done = run.step >= steps();
    return `${done ? 'Done' : 'So far'}: ${run.step} of ${steps()} steps, ${members()}, ${int(hist.x[run.step])} forward passes, 0 backward; ${run.commits} commit${run.commits === 1 ? '' : 's'}, ${run.rollbacks} rollback${run.rollbacks === 1 ? '' : 's'}; toy loss ${f2(L0)} → <span class="acc">${(-run.bestReward).toFixed(3)}</span>. One seeded toy run, not a benchmark.`;
  }

  function stepText() {
    const n = 2 * st.pairs;
    const cand = -last.candReward;
    const best = -last.prevBest;
    const verdict = last.action === 'COMMIT'
      ? `Candidate loss ${cand.toFixed(3)} ≤ best ${best.toFixed(3)}: <span class="acc">COMMIT</span>, the snapshot is replaced.`
      : `Candidate loss ${cand.toFixed(3)} > best ${best.toFixed(3)}: <span class="bad">ROLLBACK</span>, θ is restored from the best snapshot.`;
    return `Step ${run.step} of ${steps()}: ${n} probes + 1 candidate = ${n + 1} forward passes, η = ${last.eta.toFixed(3)}, cos(ĝ, ∇R) = ${last.cos.toFixed(2)}. ${verdict}`;
  }

  function cellText() {
    const ok = check.frame.every((row, r) => row.every((v, c) => Math.abs(v - (r === c ? 3 : 0)) < 1e-12));
    const others = check.rows.slice(1).map((r) => `${KINDS[r.key].short} ${r.cos.toFixed(3)}`).join(', ');
    const scale = st.est === 'loo' ? '(23/6)·ĝ' : '4·ĝ';
    return `The bundled loop takes only gaussian, rademacher and plastic_qmc; this 4-D set is a standalone generator. Its 12 ± pairs give Σ\u00a0v\u00a0vᵀ\u00a0=\u00a0${ok ? '3·I' : 'not 3·I'}, so on a linear reward ${scale} = ∇R to ${sci(check.maxErr, 1)} from 24 forward passes. Loop kinds cut to 4-D, same 24 passes, cos: ${others}.`;
  }

  function sync() {
    const loopKind = isLoop();
    stepBtn.textContent = loopKind ? 'Step' : 'New ∇R';
    stepBtn.title = loopKind ? 'Run one ES step: 2n probes, one candidate, commit or roll back' : 'Draw a new linear reward R = a·θ and re-run the estimator check';
    runBtn.textContent = st.running ? 'Pause' : run && run.step >= steps() ? 'Rerun' : 'Run';
    for (const node of [runBtn, resetBtn, pairSlider.input, sigSlider.input]) node.disabled = !loopKind;
    for (const node of [pairSlider.node, sigSlider.node]) node.style.opacity = loopKind ? '' : '0.45';
    runBtn.style.display = loopKind ? '' : 'none';
    resetBtn.style.display = loopKind ? '' : 'none';
    if (!loopKind) {
      out.set('fwd', '24 per check');
      out.set('bwd', '0', 'ok');
      out.set('acts', 'not in loop', 'warn');
      out.set('loss', '—');
      return;
    }
    out.set('fwd', `${int(hist.x[run.step])} / ${int(BUDGET)}`);
    out.set('bwd', '0', 'ok');
    out.set('acts', `${run.commits} · ${run.rollbacks}`, run.rollbacks ? '' : 'acc');
    out.set('loss', (-run.bestReward).toFixed(4), 'acc');
  }

  // ── drawing ──
  function layout() {
    const W = view.width;
    if (W >= 520) {
      const H = 240;
      const sw = Math.min(270, Math.round(W * 0.44));
      return { W, H, scope: { x: 0, y: 0, w: sw, h: H }, plot: { x: sw, y: 0, w: W - sw, h: H }, wide: true };
    }
    return { W, H: 384, scope: { x: 0, y: 0, w: W, h: 196 }, plot: { x: 0, y: 196, w: W, h: 188 }, wide: false };
  }

  function draw(time) {
    const { ctx } = view;
    const g = layout();
    const still = reducedMotion();
    const text = (s, x, y, color = INK.lo, align = 'left', px = 10) => {
      ctx.font = font(px);
      ctx.fillStyle = color;
      ctx.textAlign = align;
      ctx.fillText(s, x, y);
    };
    const line = (x1, y1, x2, y2, color, lw = 1) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    };
    const disc = (x, y, r, color) => {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, 7);
      ctx.fill();
    };
    const ring = (x, y, r, color, lw = 1) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, 7);
      ctx.stroke();
    };
    const glow = (x, y, r, a) => {
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      disc(x, y, r, rgba(accent, a));
      ctx.restore();
    };
    ctx.clearRect(0, 0, g.W, view.height);
    ctx.textBaseline = 'middle';
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // Probe scope.
    const s = g.scope;
    const boxTop = s.y + 24;
    const boxH = s.h - 46;
    const cx = s.x + s.w / 2;
    const cy = boxTop + boxH / 2;
    const half = Math.min(boxH, s.w - 24) / 2;
    const wMax = last && last.weights ? Math.max(...last.weights.map(Math.abs), 1e-12) : 1;
    // A probe end: bright where the reward was higher (or the LOO advantage positive).
    const mark = (x, y, w, plusEnd) => {
      if (w === null) return plusEnd ? disc(x, y, 2.2, INK.mid) : ring(x, y, 2.2, rgba(INK.lo, 0.8));
      const won = plusEnd ? w > 0 : w < 0;
      if (!won) return ring(x, y, 2.1, rgba(INK.lo, 0.75));
      const k = Math.abs(w) / wMax;
      glow(x, y, 4 + 5 * k, 0.16 + 0.2 * k);
      return disc(x, y, 2 + 1.6 * k, accent);
    };
    const wOf = (i) => (last.weights ? last.weights[i] : null);
    const paired = st.est !== 'loo';
    let head = '';
    if (st.kind === 'gaussian') {
      head = 'coordinates ε₀, ε₁ of 64';
      const sc = half / 3.3;
      for (const r of [1, 2, 3]) ring(cx, cy, r * sc, INK.line);
      line(cx - half, crisp(cy), cx + half, crisp(cy), INK.line);
      line(crisp(cx), cy - half, crisp(cx), cy + half, INK.line);
      text('1', cx + sc + 3, cy + 7);
      text('2', cx + 2 * sc + 3, cy + 7);
      text('3', cx + 3 * sc + 3, cy + 7);
      ctx.save();
      ctx.beginPath();
      ctx.rect(s.x + 2, boxTop - 4, s.w - 4, boxH + 8);
      ctx.clip();
      trail.forEach((set, age) => set.dirs.forEach((e) => disc(cx + e[0] * sc, cy - e[1] * sc, 1.3, rgba(INK.lo, 0.34 - age * 0.07))));
      last.dirs.forEach((e, i) => {
        const x = e[0] * sc;
        const y = e[1] * sc;
        if (paired) line(cx - x, cy + y, cx + x, cy - y, rgba(INK.lo, 0.3));
        mark(cx + x, cy - y, wOf(i), true);
        if (paired) mark(cx - x, cy + y, wOf(i), false);
      });
      ctx.restore();
    } else if (st.kind === 'rademacher') {
      head = 'cube corners · coordinates 0, 1, 2 of 64';
      const ang = still ? 0.6 : 0.6 + time * 0.3;
      const P3 = (v) => project(rotX(rotY(v, ang), 0.42), cx, cy, half * 0.5, 6);
      const corner = (i) => [i & 1 ? 1 : -1, i & 2 ? 1 : -1, i & 4 ? 1 : -1];
      const idx = (e, sgn) => (sgn * e[0] > 0 ? 1 : 0) | (sgn * e[1] > 0 ? 2 : 0) | (sgn * e[2] > 0 ? 4 : 0);
      const count = new Array(8).fill(0);
      const diag = new Array(8).fill(0);
      last.dirs.forEach((e) => {
        count[idx(e, 1)] += 1;
        if (paired) { count[idx(e, -1)] += 1; diag[Math.min(idx(e, 1), idx(e, -1))] += 1; }
      });
      for (let i = 0; i < 8; i += 1) for (const bit of [1, 2, 4]) if (!(i & bit)) { const a = P3(corner(i)); const b = P3(corner(i | bit)); line(a[0], a[1], b[0], b[1], rgba(INK.lo, 0.3)); }
      for (let i = 0; i < 4; i += 1) if (diag[i]) { const a = P3(corner(i)); const b = P3(corner(7 - i)); line(a[0], a[1], b[0], b[1], rgba(accent, 0.25 + 0.5 * diag[i] / last.dirs.length), 1 + (2.5 * diag[i]) / last.dirs.length); }
      for (let i = 0; i < 8; i += 1) {
        const p = P3(corner(i));
        if (!count[i]) { ring(p[0], p[1], 2.2, rgba(INK.lo, 0.7)); continue; }
        const r = 2 + 1.5 * Math.sqrt(count[i]);
        glow(p[0], p[1], r + 4, 0.2);
        disc(p[0], p[1], r, accent);
        text(String(count[i]), p[0] + r + 4, p[1] - 7, INK.hi);
      }
    } else if (st.kind === 'plastic_qmc') {
      head = 'torus points · 2 of 64 axes';
      const side = Math.floor(Math.min((s.w - 38) / 2, boxH - 30));
      const yTop = Math.round(boxTop + (boxH - 30 - side) / 2);
      QMC_AXES.forEach(([a, b], n) => {
        const x0 = Math.round(cx + (n ? 7 : -7 - side));
        const X = (u) => x0 + u * side;
        const Y = (u) => yTop + (1 - u) * side;
        ctx.strokeStyle = rgba(INK.lo, 0.45);
        ctx.lineWidth = 1;
        ctx.strokeRect(x0 + 0.5, yTop + 0.5, side, side);
        line(crisp(X(0.5)), yTop, crisp(X(0.5)), yTop + side, INK.line);
        line(x0, crisp(Y(0.5)), x0 + side, crisp(Y(0.5)), INK.line);
        trail.forEach((set, age) => set.torus.forEach((u) => disc(X(u[a]), Y(u[b]), 1.2, rgba(INK.lo, 0.34 - age * 0.07))));
        const pts = last.torus;
        ctx.strokeStyle = rgba(accent, 0.4);
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let k = 1; k < pts.length; k += 1) {
          if (Math.abs(pts[k][a] - pts[k - 1][a]) > 0.5 || Math.abs(pts[k][b] - pts[k - 1][b]) > 0.5) continue; // wrapped
          ctx.moveTo(X(pts[k - 1][a]), Y(pts[k - 1][b]));
          ctx.lineTo(X(pts[k][a]), Y(pts[k][b]));
        }
        ctx.stroke();
        pts.forEach((u, i) => {
          if (paired) mark(X(1 - u[a]), Y(1 - u[b]), wOf(i), false); // -eps is the mirror image 1 - u
          mark(X(u[a]), Y(u[b]), wOf(i), true);
        });
        ring(X(pts[0][a]), Y(pts[0][b]), 5.5, rgba(INK.hi, 0.7));
        text(`axes ${a}, ${b}`, x0 + side / 2, yTop + side + 10, INK.mid, 'center');
        text(`α ${alphas[a].toFixed(3)} ${alphas[b].toFixed(3)}`, x0 + side / 2, yTop + side + 23, INK.lo, 'center');
      });
    } else {
      head = `24 vertices in 4-D${still ? '' : ' · turning'}`;
      const t = still ? 2.2 : 2.2 + time;
      const pts = cell.map((v) => {
        const r = rot4(v, t * 0.23, t * 0.31);
        const k4 = 1.7 / (2.5 - r[3]);
        return project(rotX([r[0] * k4, r[1] * k4, r[2] * k4], 0.5), cx, cy, half * 0.98, 5);
      });
      for (const [i, j] of cellEdges) line(pts[i][0], pts[i][1], pts[j][0], pts[j][1], rgba(accent, 0.1 + 0.16 * clamp((pts[i][2] + pts[j][2]) / 2 - 0.6, 0, 1)), 0.8);
      pts.forEach((p, i) => {
        if (i % 2) { ring(p[0], p[1], 2.6 * p[2], rgba(INK.mid, 0.9)); return; }
        glow(p[0], p[1], 7 * p[2], 0.2);
        disc(p[0], p[1], 2.8 * p[2], accent);
      });
    }
    text(head.toUpperCase(), s.x + 12, s.y + 13);
    const lens = (isLoop() ? last.dirs : cell).map(norm);
    const lo = Math.min(...lens);
    const hi = Math.max(...lens);
    const count = isLoop() ? `${last.dirs.length * (paired ? 2 : 1)} probes` : '12 ± pairs';
    const foot = `${count} · ‖ε‖ ${hi - lo < 5e-7 ? `= ${lo.toFixed(3)}` : `${lo.toFixed(2)} … ${hi.toFixed(2)}`}`;
    text(foot, s.x + 12, s.y + s.h - 11, INK.mid);
    const room = s.w - 36 - ctx.measureText(foot).width;
    const key = (isLoop() ? ['● higher reward', '● higher R'] : ['● +v  ○ −v']).find((k) => ctx.measureText(k).width <= room);
    if (key && (!isLoop() || last.weights)) text(key, s.x + s.w - 12, s.y + s.h - 11, isLoop() ? accent : INK.mid, 'right');

    // Divider between the two panels.
    if (g.wide) line(crisp(g.plot.x), 10, crisp(g.plot.x), g.H - 10, INK.line);
    else line(12, crisp(g.plot.y), g.W - 12, crisp(g.plot.y), INK.line);

    const p = g.plot;
    if (!isLoop()) {
      // 24-cell: direction of the estimate against the true gradient, four generators.
      text('ESTIMATOR CHECK · d = 4 · LINEAR REWARD', p.x + 12, p.y + 13);
      const unit = (v) => v.map((c) => c / (norm(v) || 1));
      const truth = unit(check.a);
      const colW = (p.w - 24) / 4;
      const mid = p.y + 30 + (p.h - 112) / 2;
      const amp = (p.h - 112) / 2;
      check.rows.forEach((row, n) => {
        const x0 = p.x + 12 + n * colW;
        const bw = Math.min(13, (colW - 14) / 4);
        const est = unit(row.g);
        line(x0 + 2, crisp(mid), x0 + colW - 6, crisp(mid), rgba(INK.lo, 0.5));
        for (let c = 0; c < 4; c += 1) {
          const bx = Math.round(x0 + 4 + c * (bw + 2));
          ctx.fillStyle = n ? rgba(INK.mid, 0.55) : rgba(accent, 0.8);
          ctx.fillRect(bx, mid, bw, -est[c] * amp);
          ctx.strokeStyle = INK.hi;
          ctx.lineWidth = 1;
          ctx.strokeRect(bx + 0.5, Math.round(mid) + 0.5, bw - 1, Math.round(-truth[c] * amp));
        }
        text(KINDS[row.key].short, x0 + 4, p.y + p.h - 70, n ? INK.mid : accent);
        text(`cos ${row.cos.toFixed(3)}`, x0 + 4, p.y + p.h - 56, n ? INK.mid : INK.hi);
      });
      text('outline: true ∇R · fill: estimate, both unit length', p.x + 12, p.y + p.h - 36);
      text(`Σ v vᵀ over 12 pairs = diag(${check.frame.map((r, i) => f2(r[i]).replace('.00', '')).join(', ')})`, p.x + 12, p.y + p.h - 22, INK.mid);
      text('24 forward passes · 0 backward', p.x + 12, p.y + p.h - 8, INK.mid);
      return;
    }

    // Loss against forward passes.
    const x0 = p.x + 36;
    const x1 = p.x + p.w - 14;
    const y0 = p.y + 28;
    const y1 = p.y + p.h - 50;
    let floor = 0.2;
    const lowest = Math.min(...LOOP_KINDS.map((k) => (curves[k] ? curves[k].y[curves[k].y.length - 1] : L0)));
    for (const v of [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]) if (lowest < floor * 1.25) floor = v;
    const top = 12;
    const X = (n) => x0 + ((x1 - x0) * n) / BUDGET;
    const Y = (v) => y0 + ((y1 - y0) * (Math.log(top) - Math.log(clamp(v, floor, top)))) / (Math.log(top) - Math.log(floor));
    text('TOY LOSS · LOG SCALE', p.x + 12, p.y + 13);
    if (last.weights) text(`cos(ĝ, ∇R) ${last.cos.toFixed(2)}`, x1, p.y + 13, accent, 'right');
    for (const v of [10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]) {
      if (v < floor || v > top) continue;
      const major = /^1/.test(String(v).replace(/[0.]/g, ''));
      line(x0, crisp(Y(v)), x1, crisp(Y(v)), major ? rgba(INK.lo, 0.3) : INK.line);
      if (major || floor >= 0.1) text(String(v), x0 - 5, Y(v), INK.lo, 'right');
    }
    for (const n of [0, 400, 800, 1200]) {
      line(crisp(X(n)), y0, crisp(X(n)), y1, INK.line);
      ctx.font = font(10);
      if (n === 800 && X(800) + ctx.measureText('800').width / 2 + 8 > x1 - ctx.measureText('1,200 passes').width) continue; // keep the end label clear
      text(n === 1200 ? '1,200 passes' : String(n), X(n), y1 + 21, INK.lo, n === 1200 ? 'right' : n ? 'center' : 'left');
    }
    const trace = (h) => {
      ctx.beginPath();
      ctx.moveTo(X(0), Y(h.y[0]));
      for (let i = 1; i < h.x.length; i += 1) {
        ctx.lineTo(X(h.x[i]), Y(h.y[i - 1]));
        ctx.lineTo(X(h.x[i]), Y(h.y[i]));
      }
      ctx.stroke();
    };
    for (const k of LOOP_KINDS) {
      if (k === st.kind || !curves[k] || curves[k].x.length < 2) continue;
      ctx.strokeStyle = rgba(INK.mid, 0.6);
      ctx.lineWidth = 1;
      ctx.setLineDash(KINDS[k].dash);
      trace(curves[k]);
      ctx.setLineDash([]);
    }
    // Rejected candidates: a stem from the kept loss up to the loss the rollback refused.
    const stepPx = (x1 - x0) * (2 * st.pairs + 1) / BUDGET;
    ctx.strokeStyle = rgba(INK.bad, 0.7);
    ctx.lineWidth = 1;
    ctx.beginPath();
    hist.ok.forEach((ok, i) => {
      if (ok) return;
      ctx.moveTo(X(hist.x[i + 1]), Y(hist.y[i + 1]));
      ctx.lineTo(X(hist.x[i + 1]), Y(hist.cand[i]));
    });
    ctx.stroke();
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    ctx.strokeStyle = rgba(accent, 0.22);
    ctx.lineWidth = 6;
    trace(hist);
    ctx.restore();
    ctx.strokeStyle = accent;
    ctx.lineWidth = 1.6;
    trace(hist);
    const ex = X(hist.x[hist.x.length - 1]);
    const ey = Y(hist.y[hist.y.length - 1]);
    glow(ex, ey, 8, 0.3);
    disc(ex, ey, 2.6, INK.hi);
    // Commit / rollback tape, one tick per step at its pass count.
    hist.ok.forEach((ok, i) => {
      ctx.fillStyle = ok ? rgba(accent, 0.85) : INK.bad;
      ctx.fillRect(X(hist.x[i + 1]) - Math.max(1, stepPx - 1), y1 + 5, Math.max(1, stepPx - 1), ok ? 5 : 8);
    });
    // Legend.
    let lx = p.x + 12;
    const ly = p.y + p.h - 10;
    ctx.font = font(10);
    const legendW = (key) => LOOP_KINDS.reduce((sum, k) => sum + 30 + ctx.measureText(KINDS[k][key]).width, 0);
    const nameKey = legendW('label') + ctx.measureText('rejected').width + 24 <= p.w - 24 ? 'label' : 'short';
    for (const k of LOOP_KINDS) {
      const here = k === st.kind;
      const seen = here || (curves[k] && curves[k].x.length > 1);
      ctx.setLineDash(here ? [] : KINDS[k].dash);
      line(lx, ly, lx + 14, ly, here ? accent : rgba(INK.mid, seen ? 0.7 : 0.3), here ? 1.6 : 1);
      ctx.setLineDash([]);
      const name = KINDS[k][nameKey];
      text(name, lx + 18, ly, here ? accent : seen ? INK.mid : rgba(INK.lo, 0.6));
      lx += 18 + ctx.measureText(name).width + 12;
    }
    text('rejected', x1 - 9, ly, INK.bad, 'right');
    line(x1 - 3, ly - 5, x1 - 3, ly + 5, rgba(INK.bad, 0.8));
  }

  function place() {
    stageNode.style.height = `${layout().H + 2}px`;
  }

  view.onResize = () => {
    place();
    dirty = true;
    if (loop) loop.kick();
  };
  place();
  restart(true);
  loop = animate(root, (time, dt) => {
    const still = reducedMotion();
    if (st.running && isLoop()) {
      const T = steps();
      if (still) while (run.step < T) doStep();
      else {
        acc += (dt * T) / RUN_SECONDS;
        while (acc >= 1 && run.step < T) { doStep(); acc -= 1; }
      }
      if (run.step >= T) { st.running = false; note.set(`${tag()} ${summary()}`); }
      sync();
    }
    const turning = !still && (st.kind === 'rademacher' || st.kind === 'd4');
    if (!dirty && !turning) return;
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
