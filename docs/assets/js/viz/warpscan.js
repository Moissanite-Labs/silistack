// Warp scan: 32 unit quaternions composed in 5 register shuffles.
// Follows holosphere/geometry/su2.py: each token emits a 3-vector, bounded per component by
// 0.75 tanh (angle_scale, holosphere/kernels/torch_ops.py), mapped to a unit quaternion by the rational Cayley map
//   Cay(w) = (1 - |w|^2, 2w) / (1 + |w|^2),
// and the running product P_t = du_0 * ... * du_t is computed Hillis-Steele style: in round k every
// lane i >= 2^k becomes x[i - 2^k] * x[i] (Hamilton product, left operand is the earlier span).
// After ceil(log2 32) = 5 rounds lane i holds P_i. Exact algorithm on seeded inputs; float64 here,
// FP32 registers in the kernel (which also renormalises each round).

import { INK, TAU, accentOf, animate, button, canvas2d, controls, el, gaussian, mulberry32, qmul, qnorm, readouts, rgba, slider, stage, statusLine } from '../lib/kit.js';

export const LANES = 32;
export const ROUNDS = 5;

/** Rational Cayley map from a 3-vector to a unit quaternion (w, x, y, z). No sin, cos or sqrt. */
export function cayley(w) {
  const r2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
  const k = 1 / (1 + r2);
  return [(1 - r2) * k, 2 * w[0] * k, 2 * w[1] * k, 2 * w[2] * k];
}

/** Seeded per-token steps: a seeded N(0, 0.8^2) 3-vector stands in for the learned W_omega x (illustrative input),
 *  then the repo's 0.75 tanh bound per component, then Cayley. */
export function makeSteps(seed) {
  const g = gaussian(mulberry32(seed));
  return Array.from({ length: LANES }, () => cayley([0.75 * Math.tanh(0.8 * g()), 0.75 * Math.tanh(0.8 * g()), 0.75 * Math.tanh(0.8 * g())]));
}

/** All rounds of the scan: rounds[k][i] is lane i after k rounds. `swapped` multiplies in the wrong order. */
export function scanRounds(steps, swapped = false) {
  const rounds = [steps.map((q) => [...q])];
  for (let k = 0; k < ROUNDS; k += 1) {
    const prev = rounds[k];
    const off = 1 << k;
    rounds.push(prev.map((q, i) => (i >= off ? (swapped ? qmul(q, prev[i - off]) : qmul(prev[i - off], q)) : [...q])));
  }
  return rounds;
}

/** Sequential recurrence P_t = P_(t-1) * du_t. */
export function sequential(steps) {
  const out = [];
  let acc = [1, 0, 0, 0];
  for (const q of steps) {
    acc = qmul(acc, q);
    out.push(acc);
  }
  return out;
}

export const maxDiff = (a, b) => Math.max(...a.map((q, i) => Math.max(...q.map((c, j) => Math.abs(c - b[i][j])))));

// Rotate a vector by a unit quaternion: q v conj(q).
const rotate = (q, v) => {
  const r = qmul(qmul(q, [0, v[0], v[1], v[2]]), [q[0], -q[1], -q[2], -q[3]]);
  return [r[1], r[2], r[3]];
};

export default function mount(root) {
  const accent = accentOf(root);
  let seed = 32;
  let steps = makeSteps(seed);
  let swapped = false;
  let rounds = scanRounds(steps, swapped);
  let seq = sequential(steps);
  let round = 0;
  let lane = 21;
  let playing = true;
  let clock = 0;

  const top = controls(root, true);
  const stepBtn = button(top, { label: 'Step', onClick: () => { playing = false; playBtn.textContent = 'Play'; setRound((round + 1) % (ROUNDS + 1)); } });
  const playBtn = button(top, { label: 'Pause', onClick: () => { playing = !playing; playBtn.textContent = playing ? 'Pause' : 'Play'; loop.kick(); } });
  button(top, { label: 'New steps', onClick: () => { seed += 1; rebuild(); } });
  const swapBtn = el('button', { type: 'button', class: 'btn btn-sm', 'aria-pressed': 'false' }, 'Swap operand order');
  swapBtn.addEventListener('click', () => {
    swapped = !swapped;
    swapBtn.setAttribute('aria-pressed', String(swapped));
    rebuild();
  });
  top.append(swapBtn);
  const st = stage(root);
  const view = canvas2d(st, {
    aspect: 0.5,
    minHeight: 250,
    maxHeight: 330,
    label:
      'Thirty-two lanes across, six rows down for scan rounds 0 to 5. Each cell shows a lane’s current rotation as a small arrow. Arcs show which earlier lane each lane multiplies with in the current round. A bar underneath shows which input steps the selected lane has absorbed so far.',
  });
  const bottom = controls(root);
  const laneSlider = slider(bottom, { label: 'inspect lane', min: 0, max: LANES - 1, step: 1, value: lane, onChange: (v) => { lane = v; refresh(); } });
  const out = readouts(root, [
    { key: 'q', label: 'lane quaternion (w x y z)' },
    { key: 'span', label: 'steps absorbed' },
    { key: 'norm', label: 'max | |q| − 1 |' },
    { key: 'vs', label: 'scan vs recurrence' },
  ]);
  const status = statusLine(root);
  void stepBtn;
  void laneSlider;

  function rebuild() {
    steps = makeSteps(seed);
    rounds = scanRounds(steps, swapped);
    seq = sequential(steps);
    refresh();
  }
  function setRound(k) {
    round = k;
    refresh();
  }
  // kick = false when called from inside draw: kicking from the frame callback would start a second rAF chain.
  function refresh(kick = true) {
    const q = rounds[round][lane];
    const lo = Math.max(0, lane - (1 << round) + 1);
    out.set('q', q.map((c) => (c >= 0 ? '+' : '') + c.toFixed(3)).join(' '));
    out.set('span', round === 0 ? `step ${lane}` : `${lo}…${lane}  (${lane - lo + 1})`, 'acc');
    const drift = Math.max(...rounds[round].map((x) => Math.abs(qnorm(x) - 1)));
    out.set('norm', drift.toExponential(1));
    const diff = maxDiff(rounds[ROUNDS], seq);
    out.set('vs', round < ROUNDS ? 'after round 5' : diff < 1e-9 ? `equal (${diff.toExponential(1)})` : `differs by ${diff.toFixed(3)}`, round < ROUNDS ? '' : diff < 1e-9 ? 'ok' : 'bad');
    status.set(
      (round === 0
        ? 'Round 0: every lane holds its own step, a unit quaternion from the Cayley map. '
        : `Round ${round}: every lane i ≥ ${1 << (round - 1)} multiplied in lane i − ${1 << (round - 1)}; each now holds the product of up to ${1 << round} consecutive steps. `) +
        (swapped
          ? '<span class="bad">Operand order swapped:</span> the product is not commutative, so the scan no longer reproduces the running product. '
          : round === ROUNDS
            ? '<span class="ok">Five shuffles, 32 running products</span>, identical to the token-by-token recurrence up to float rounding. '
            : '') +
        'Associativity is what makes this legal. The repo proves the scan equals the recurrence in Lean for exact algebra (an explicit 8-lane instance); floating-point agreement is measured separately (worst FP32 parity ≤ 5.87e-6 across the repo’s 27 fused SU(2) kernels, on one RTX 3080 laptop GPU). Its backward pass reduces to an additive suffix sum.',
    );
    if (kick) loop.kick();
  }

  function draw(t, dt) {
    if (playing && dt > 0) {
      clock += dt;
      if (clock > (round === ROUNDS ? 2.4 : 1.25)) {
        clock = 0;
        round = (round + 1) % (ROUNDS + 1);
        refresh(false);
      }
    }
    const { ctx, width: w, height: h } = view;
    ctx.clearRect(0, 0, w, h);
    const padL = 30;
    const padR = 10;
    const top0 = 18;
    const barH = 26;
    const dx = (w - padL - padR) / LANES;
    const dy = (h - top0 - barH - 8) / (ROUNDS + 1);
    const X = (i) => padL + (i + 0.5) * dx;
    const Y = (k) => top0 + (k + 0.5) * dy;
    ctx.font = '10px "JetBrains Mono", monospace';
    // selected lane column
    ctx.fillStyle = rgba(accent, 0.08);
    ctx.fillRect(X(lane) - dx / 2, top0, dx, dy * (ROUNDS + 1));
    // row labels + current-row band
    ctx.fillStyle = rgba('#ffffff', 0.04);
    ctx.fillRect(padL, Y(round) - dy / 2, w - padL - padR, dy);
    ctx.textAlign = 'left';
    for (let k = 0; k <= ROUNDS; k += 1) {
      ctx.fillStyle = k === round ? INK.hi : INK.lo;
      ctx.fillText(`k${k}`, 6, Y(k) + 3);
    }
    // shuffle arcs into the current round
    if (round > 0) {
      const off = 1 << (round - 1);
      ctx.lineWidth = 1;
      for (let i = off; i < LANES; i += 1) {
        const hot = i === lane;
        ctx.strokeStyle = hot ? '#ffffff' : rgba(accent, 0.34);
        ctx.beginPath();
        ctx.moveTo(X(i - off), Y(round - 1) + 5);
        ctx.quadraticCurveTo((X(i - off) + X(i)) / 2, Y(round) - dy * 0.15, X(i), Y(round) - 6);
        ctx.stroke();
      }
    }
    // rotation glyphs: the image of the x-axis under each lane's rotation
    const arm = Math.min(dx, dy) * 0.42;
    for (let k = 0; k <= ROUNDS; k += 1) {
      const live = k <= round;
      for (let i = 0; i < LANES; i += 1) {
        const q = rounds[k][i];
        const v = rotate(q, [1, 0, 0]);
        const angle = 2 * Math.acos(Math.min(1, Math.abs(q[0])));
        const x = X(i);
        const y = Y(k);
        ctx.strokeStyle = live ? rgba(accent, 0.35 + 0.65 * (angle / Math.PI)) : INK.line;
        ctx.lineWidth = live ? 1.4 : 1;
        ctx.beginPath();
        ctx.moveTo(x - v[0] * arm * 0.5, y + v[1] * arm * 0.5);
        ctx.lineTo(x + v[0] * arm, y - v[1] * arm);
        ctx.stroke();
        ctx.fillStyle = live ? (i === lane && k === round ? '#ffffff' : rgba(accent, 0.9)) : INK.line;
        ctx.beginPath();
        ctx.arc(x + v[0] * arm, y - v[1] * arm, live ? 1.6 + 1.2 * Math.max(0, v[2]) : 1, 0, TAU);
        ctx.fill();
      }
    }
    // span bar for the inspected lane
    const lo = Math.max(0, lane - (1 << round) + 1);
    const by = h - barH + 4;
    ctx.fillStyle = INK.line;
    ctx.fillRect(padL, by, w - padL - padR, 6);
    ctx.fillStyle = accent;
    ctx.fillRect(X(lo) - dx / 2, by, (lane - lo + 1) * dx, 6);
    ctx.fillStyle = INK.lo;
    ctx.textAlign = 'left';
    ctx.fillText(`lane ${lane} holds steps ${lo}…${lane}`, padL, by + 19);
    ctx.textAlign = 'right';
    ctx.fillText('32 lanes = one warp', w - padR, by + 19);
  }

  const loop = animate(root, draw);
  view.onResize = () => loop.kick();
  refresh();
  return {
    destroy() {
      loop.stop();
      view.destroy();
    },
  };
}
