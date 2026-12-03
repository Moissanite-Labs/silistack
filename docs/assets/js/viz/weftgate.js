// Ball, not shell: weft's baseline-relative gate on the repo's own rotation witness.
// The gate commits an update only if the new weights stay within Frobenius distance R of a
// protected baseline W0. A check that compares SIZE instead (||W|| against ||W0||) is defeated by
// any norm-preserving rotation. For a rotation by angle a the distance is the chord
//   ||W(a) - W0|| = 2 ||W0|| sin(a / 2),
// which holds whether the rotation acts in one plane or as blocks of planar rotations.
// Witness constants from the repo (papers/01-models-as-cells, experiments.py e1_compared_sizes and
// results.json): ||W0||_F = 12.807185618380382 (shown as 12.81), R = 0.25 ||W0||_F (shown as 3.20),
// angles 0..180 in 5-degree steps: the size check |‖W'‖ - ‖W0‖| <= R accepts 37/37 (34 of them beyond
// R), the distance gate (verify_weight_update_safety_ex: accept iff d <= R) accepts 3/37 and first
// rejects at 15 degrees. The tension rule (tension = 20 + 2.5 * distance <= 85) is a separate commit
// condition of the cell cycle, not part of the gate; it caps distance at 26 and is quoted only in text.

import { INK, TAU, accentOf, animate, button, canvas2d, controls, readouts, rgba, segmented, slider, stage, statusLine } from '../lib/kit.js';

export const W0_NORM = 12.807185618380382;
export const R_WITNESS = 0.25 * W0_NORM;
export const R_DEFAULT = 120;
export const TENSION_MAX = 85;

export const chord = (deg, norm = W0_NORM) => 2 * norm * Math.sin((deg * Math.PI) / 360);
export const tension = (dist) => 20 + 2.5 * dist;
/** Sweep 0..180 in 5-degree steps: [{ deg, dist, sizeOk, gateOk }] */
export function sweep(R) {
  return Array.from({ length: 37 }, (_, i) => {
    const deg = i * 5;
    const dist = chord(deg);
    return { deg, dist, sizeOk: true, gateOk: dist <= R };
  });
}

export default function mount(root) {
  const accent = accentOf(root);
  let deg = 30;
  let R = R_WITNESS;
  let playing = false;

  const top = controls(root, true);
  const degSlider = slider(top, { label: 'rotate baseline by', min: 0, max: 180, step: 1, value: deg, format: (v) => `${v}°`, onChange: (v) => { deg = v; refresh(); } });
  segmented(top, {
    label: 'Gate radius',
    options: [
      { value: R_WITNESS, label: 'R = 3.20 (witness)' },
      { value: R_DEFAULT, label: 'R = 120 (default)' },
    ],
    value: R,
    onChange: (v) => {
      R = v;
      refresh();
    },
  });
  const playBtn = button(top, { label: 'Sweep', onClick: () => { playing = !playing; playBtn.textContent = playing ? 'Stop' : 'Sweep'; loop.kick(); } });
  const st = stage(root);
  const view = canvas2d(st, {
    aspect: 0.5,
    minHeight: 240,
    maxHeight: 330,
    label:
      'A circle of constant norm with the baseline marked on it and a small ball of radius R around the baseline. The rotated weights travel along the circle; a chord joins them to the baseline. Below, two rows of 37 ticks show which rotation angles the size check and the distance gate accept.',
  });
  const out = readouts(root, [
    { key: 'norm', label: '‖W‖ vs ‖W₀‖' },
    { key: 'dist', label: '‖W − W₀‖' },
    { key: 'size', label: 'size check' },
    { key: 'gate', label: 'distance gate' },
  ]);
  const status = statusLine(root);

  function refresh(kick = true) {
    const dist = chord(deg);
    const ok = dist <= R;
    const rows = sweep(R);
    const accepted = rows.filter((r) => r.gateOk).length;
    const beyond = rows.filter((r) => r.dist > R).length;
    const first = rows.find((r) => !r.gateOk);
    out.set('norm', `${W0_NORM.toFixed(2)} = ${W0_NORM.toFixed(2)}`);
    out.set('dist', dist.toFixed(3), ok ? 'ok' : 'bad');
    out.set('size', 'ACCEPT', 'warn');
    out.set('gate', ok ? 'ACCEPT' : 'REJECT', ok ? 'ok' : 'bad');
    status.set(
      R === R_WITNESS
        ? `A rotation keeps the norm at ${W0_NORM.toFixed(2)}, so a size check accepts <span class="warn">37 of 37</span> angles although ${beyond} of them have left the ball. The distance gate measures the chord 2‖W₀‖ sin(α/2) and accepts <span class="ok">${accepted} of 37</span>, first rejecting at ${first ? first.deg : '—'}°: the repo’s witness, reproduced. ` +
            `Limits the repo states: weft is early research, there is no mechanised proof of the gate, and a small targeted edit inside the ball still passes.`
        : `At the default radius the farthest any rotation of this baseline can move is the diameter, ${(2 * W0_NORM).toFixed(2)}, so the gate accepts all ${accepted} angles: the repo reports that R = 120 is about 260 times larger than anything its default cycle reaches and never binds. The cell cycle’s separate tension rule, 20 + 2.5 × distance ≤ ${TENSION_MAX}, is the tighter cap: an effective radius of 26.`,
    );
    if (kick) loop.kick();
  }

  function draw(t, dt) {
    if (playing && dt > 0) {
      deg = Math.round((deg + dt * 28) * 10) / 10;
      if (deg > 180) deg = 0;
      degSlider.set(Math.round(deg));
      refresh(false);
    }
    const { ctx, width: w, height: h } = view;
    ctx.clearRect(0, 0, w, h);
    const stripH = 46;
    const gh = h - stripH;
    // geometry: baseline at the right of the circle, circle centre left of centre
    const rad = Math.min(gh * 0.43, w * 0.3);
    const cx = w * 0.42;
    const cy = gh * 0.52;
    const k = rad / W0_NORM;
    const bx = cx + rad;
    const by = cy;
    const a = (deg * Math.PI) / 180;
    const px = cx + rad * Math.cos(a);
    const py = cy - rad * Math.sin(a);
    const dist = chord(deg);
    const ok = dist <= R;
    ctx.lineWidth = 1;
    ctx.strokeStyle = INK.line;
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, TAU);
    ctx.stroke();
    // travelled arc
    ctx.strokeStyle = rgba(INK.warn, 0.8);
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(cx, cy, rad, -a, 0);
    ctx.stroke();
    // ball of radius R around the baseline (clipped to the stage)
    const ballR = Math.min(R * k, w);
    ctx.fillStyle = rgba(accent, 0.1);
    ctx.strokeStyle = rgba(accent, 0.85);
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(bx, by, ballR, 0, TAU);
    ctx.fill();
    ctx.stroke();
    // chord
    ctx.strokeStyle = ok ? INK.good : INK.bad;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(bx, by);
    ctx.lineTo(px, py);
    ctx.stroke();
    // points
    const dot = (x, y, colour, r) => {
      const g = ctx.createRadialGradient(x, y, 0, x, y, r * 3);
      g.addColorStop(0, colour);
      g.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = g;
      ctx.fillRect(x - r * 3, y - r * 3, r * 6, r * 6);
      ctx.fillStyle = '#fff';
      ctx.beginPath();
      ctx.arc(x, y, r * 0.5, 0, TAU);
      ctx.fill();
    };
    dot(bx, by, accent, 5);
    dot(px, py, ok ? INK.good : INK.bad, 6);
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.fillStyle = INK.lo;
    ctx.textAlign = 'left';
    ctx.fillText('shell: every W with ‖W‖ = ‖W₀‖', 10, 16);
    ctx.fillStyle = accent;
    ctx.fillText(R === R_WITNESS ? 'ball: ‖W − W₀‖ ≤ R' : 'ball covers the whole shell', Math.min(bx + 10, w - 150), by + (R === R_WITNESS ? ballR + 14 : 14));
    ctx.fillStyle = INK.hi;
    ctx.fillText('W₀', bx + 8, by - 8);
    ctx.fillText('W', px + (px < cx ? -18 : 8), py - 8);
    // verdict strips
    const sx0 = 86;
    const sx1 = w - 10;
    const cell = (sx1 - sx0) / 37;
    const rows = sweep(R);
    const row = (y, label, pick, good, bad) => {
      ctx.fillStyle = INK.lo;
      ctx.textAlign = 'left';
      ctx.fillText(label, 10, y + 9);
      rows.forEach((r, i) => {
        ctx.fillStyle = pick(r) ? good : bad;
        ctx.globalAlpha = Math.abs(r.deg - deg) < 2.5 ? 1 : 0.6;
        ctx.fillRect(sx0 + i * cell + 1, y, Math.max(2, cell - 2), 11);
      });
      ctx.globalAlpha = 1;
    };
    row(gh + 4, 'size check', (r) => r.sizeOk, INK.warn, INK.bad);
    row(gh + 22, 'distance', (r) => r.gateOk, INK.good, INK.bad);
    ctx.fillStyle = '#fff';
    ctx.fillRect(sx0 + (deg / 5) * cell + cell / 2 - 0.5, gh, 1, 37);
    ctx.fillStyle = INK.lo;
    ctx.textAlign = 'left';
    ctx.fillText('0°', sx0, h - 2);
    ctx.textAlign = 'right';
    ctx.fillText('180°', sx1, h - 2);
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
