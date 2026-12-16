// Hopf fibres and the loop clock that cannot flip.
// Follows holosphere/geometry/hopf.py: the Hopf map h(q) = q i conj(q), the right circle action
// (a, b, u, v) -> (a c - b s, a s + b c, u c + v s, -u s + v c) that moves along a fibre, and the
// rational loop clock t_r = t_max r / (r + tau), c_r = (1 - t_r^2)/(1 + t_r^2), s_r = 2 t_r/(1 + t_r^2)
// with the defaults t_max = 0.8, tau = 2. The contrast clock is the fixed phase 2 pi r / 11 that the
// repo records failing at an unseen pass count. Geometry is exact; nothing here is a training run.

import { INK, TAU, accentOf, animate, button, canvas2d, controls, project, readouts, rgba, rotX, rotY, slider, stage, statusLine } from '../lib/kit.js';

export const T_MAX = 0.8;
export const TAU_CLOCK = 2.0;

/** Right circle action of the unit complex number (c, s) on a quaternion block (a, b, u, v). */
export const fibreStep = ([a, b, u, v], c, s) => [a * c - b * s, a * s + b * c, u * c + v * s, -u * s + v * c];

/** Hopf map to the 2-sphere: the vector part of q i conj(q). */
export const hopfMap = ([q0, q1, q2, q3]) => [q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 + q0 * q3), 2 * (q1 * q3 - q0 * q2)];

/** Bounded rational clock of pass r: returns { t, c, s, deg }. */
export function boundedClock(r, tMax = T_MAX, tau = TAU_CLOCK) {
  const t = (tMax * r) / (r + tau);
  const c = (1 - t * t) / (1 + t * t);
  const s = (2 * t) / (1 + t * t);
  return { t, c, s, deg: (Math.atan2(s, c) * 180) / Math.PI };
}

/** Fixed-phase clock 2 pi r / 11: returns { c, s, deg } with deg the angular distance from the start, 0..180. */
export function fixedClock(r) {
  const phi = (TAU * r) / 11;
  const wrapped = Math.abs(((phi + Math.PI) % TAU) - Math.PI);
  return { c: Math.cos(phi), s: Math.sin(phi), deg: (wrapped * 180) / Math.PI };
}

export const COS_FLOOR = (1 - T_MAX * T_MAX) / (1 + T_MAX * T_MAX);

const stereo = (q) => {
  const k = 1 / (1.0001 - q[3]);
  return [q[0] * k, q[2] * k, q[1] * k];
};
const basePoint = (b, phi) => [Math.sqrt(1 - b * b), 0, b * Math.cos(phi), b * Math.sin(phi)];

export default function mount(root) {
  const accent = accentOf(root);
  const top = controls(root, true);
  const st = stage(root);
  const view = canvas2d(st, {
    aspect: 0.56,
    minHeight: 250,
    maxHeight: 380,
    label:
      'Left: linked circles, the Hopf fibres of the 3-sphere in stereographic projection, with one fibre highlighted and two markers moving along it. Right: angle from the starting point against loop pass for two clocks; the bounded clock levels off below 78 degrees, the fixed-phase clock swings towards the antipode at 180 degrees.',
  });
  const out = readouts(root, [
    { key: 't', label: 't_r' },
    { key: 'cs', label: 'cos, sin' },
    { key: 'bd', label: 'bounded clock' },
    { key: 'fx', label: 'fixed 2πr/11' },
  ]);
  const status = statusLine(root);

  let pass = 2;
  let playing = false;
  let playClock = 0;
  const passSlider = slider(top, { label: 'loop pass r', min: 0, max: 12, step: 1, value: pass, format: (v) => String(v), onChange: (v) => { pass = v; refresh(); } });
  const playBtn = button(top, {
    label: 'Play',
    onClick: () => {
      playing = !playing;
      playBtn.textContent = playing ? 'Pause' : 'Play';
      loop.kick();
    },
  });

  // Fibres: three nested tori (sin(theta/2) = 0.3, 0.5, 0.68), six fibres each, traced by the circle action.
  const fibres = [];
  for (const b of [0.3, 0.5, 0.68]) {
    for (let f = 0; f < 6; f += 1) {
      const q0 = basePoint(b, (f / 6) * TAU);
      const pts = [];
      for (let k = 0; k <= 72; k += 1) pts.push(stereo(fibreStep(q0, Math.cos((k / 72) * TAU), Math.sin((k / 72) * TAU))));
      fibres.push({ q0, pts, b });
    }
  }
  const hero = fibres[7]; // one fibre of the middle torus
  const reach = Math.max(...fibres.flatMap((f) => f.pts.map((p) => Math.hypot(...p))));

  // kick = false when called from inside draw: kicking from the frame callback would start a second rAF chain.
  function refresh(kick = true) {
    const bc = boundedClock(pass);
    const fc = fixedClock(pass);
    out.set('t', bc.t.toFixed(4));
    out.set('cs', `${bc.c.toFixed(3)}, ${bc.s.toFixed(3)}`);
    out.set('bd', `${bc.deg.toFixed(1)}°`, 'acc');
    out.set('fx', `${fc.deg.toFixed(1)}°`, fc.deg > 120 ? 'bad' : fc.deg > 90 ? 'warn' : '');
    const invariant = Math.hypot(...hopfMap(fibreStep(hero.q0, bc.c, bc.s)).map((x, i) => x - hopfMap(hero.q0)[i]));
    status.set(
      `Pass ${pass}: the bounded clock rotates the core’s output <span class="acc">${bc.deg.toFixed(1)}°</span> along the fibre and stays below ${(2 * Math.atan(T_MAX) * 180 / Math.PI).toFixed(1)}° (cos > ${COS_FLOOR.toFixed(4)}) at any pass count. ` +
        `The fixed-phase clock is at <span class="${fc.deg > 120 ? 'bad' : 'warn'}">${fc.deg.toFixed(1)}°</span>${pass === 5 ? ', next to the antipode: r = 5 is the sixth pass, where the repo recorded the flip' : pass === 6 ? ', next to the antipode' : ''}. ` +
        `Base point moved by ${invariant.toExponential(1)}: sliding along a fibre changes only the phase. ` +
        `Repo result (looped core): trained with 3 passes (r = 0, 1, 2) and run with 6, the fixed-phase clock went from 3.12 to 8.07 bits per byte. The repo grades the looped core partial: a random-rotation clock matched the Hopf clock.`,
    );
    if (kick) loop.kick();
  }

  function draw(t, dt) {
    if (playing && dt > 0) {
      playClock += dt;
      if (playClock > 0.9) {
        playClock = 0;
        pass = (pass + 1) % 13;
        passSlider.set(pass);
        refresh(false);
      }
    }
    const { ctx, width: w, height: h } = view;
    ctx.clearRect(0, 0, w, h);
    const split = w < 460 ? 1 : 0.6;
    const gw = w * split;
    const gh = split === 1 ? h * 0.58 : h;
    // ── fibres ──
    const cx = gw / 2;
    const cy = gh / 2;
    const size = Math.min(gw, gh) * 0.46;
    const spin = t * 0.22;
    const P = (p) => project(rotX(rotY([p[0] / reach, p[1] / reach, p[2] / reach], spin), 0.9), cx, cy, size, 6);
    ctx.globalCompositeOperation = 'lighter';
    ctx.lineWidth = 1;
    for (const f of fibres) {
      ctx.beginPath();
      f.pts.forEach((p, i) => {
        const s = P(p);
        if (i === 0) ctx.moveTo(s[0], s[1]);
        else ctx.lineTo(s[0], s[1]);
      });
      ctx.strokeStyle = f === hero ? '#ffffff' : rgba(accent, f.b === hero.b ? 0.5 : 0.26);
      ctx.lineWidth = f === hero ? 1.8 : 1;
      ctx.stroke();
    }
    const bc = boundedClock(pass);
    const fc = fixedClock(pass);
    const mark = (c, s, colour, r) => {
      const sp = P(stereo(fibreStep(hero.q0, c, s)));
      const g = ctx.createRadialGradient(sp[0], sp[1], 0, sp[0], sp[1], r * 2.6);
      g.addColorStop(0, colour);
      g.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = g;
      ctx.fillRect(sp[0] - r * 3, sp[1] - r * 3, r * 6, r * 6);
      ctx.fillStyle = '#fff';
      ctx.beginPath();
      ctx.arc(sp[0], sp[1], r * 0.45, 0, TAU);
      ctx.fill();
    };
    mark(1, 0, rgba('#ffffff', 0.5), 4);
    mark(fc.c, fc.s, INK.bad, 6);
    mark(bc.c, bc.s, accent, 7);
    ctx.globalCompositeOperation = 'source-over';
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.fillStyle = INK.lo;
    ctx.textAlign = 'left';
    ctx.fillText('S³ → S² · fibres q·e^{iα}', 10, 16);

    // ── clock plot ──
    const px0 = split === 1 ? 34 : gw + 30;
    const px1 = w - 12;
    const py0 = split === 1 ? gh + 14 : 26;
    const py1 = h - 24;
    const X = (r) => px0 + ((px1 - px0) * r) / 12;
    const Y = (deg) => py1 - ((py1 - py0) * deg) / 190;
    ctx.fillStyle = rgba(accent, 0.07);
    ctx.fillRect(X(0), py0, X(2) - X(0), py1 - py0);
    ctx.strokeStyle = INK.line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(px0, py0);
    ctx.lineTo(px0, py1);
    ctx.lineTo(px1, py1);
    ctx.stroke();
    ctx.setLineDash([3, 4]);
    ctx.strokeStyle = rgba(INK.bad, 0.7);
    ctx.beginPath();
    ctx.moveTo(px0, Y(180));
    ctx.lineTo(px1, Y(180));
    ctx.stroke();
    ctx.strokeStyle = rgba(accent, 0.6);
    const cap = (2 * Math.atan(T_MAX) * 180) / Math.PI;
    ctx.beginPath();
    ctx.moveTo(px0, Y(cap));
    ctx.lineTo(px1, Y(cap));
    ctx.stroke();
    ctx.setLineDash([]);
    for (const [fn, colour] of [[(r) => fixedClock(r).deg, INK.bad], [(r) => boundedClock(r).deg, accent]]) {
      ctx.strokeStyle = colour;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let r = 0; r <= 12; r += 1) {
        if (r === 0) ctx.moveTo(X(r), Y(fn(r)));
        else ctx.lineTo(X(r), Y(fn(r)));
      }
      ctx.stroke();
      for (let r = 0; r <= 12; r += 1) {
        ctx.fillStyle = r === pass ? '#fff' : colour;
        ctx.beginPath();
        ctx.arc(X(r), Y(fn(r)), r === pass ? 4 : 2, 0, TAU);
        ctx.fill();
      }
    }
    // Labels get a dark halo so the curves crossing them stay legible.
    const halo = (txt, x, y, colour) => {
      ctx.lineWidth = 4;
      ctx.strokeStyle = 'rgba(6, 9, 18, 0.92)';
      ctx.strokeText(txt, x, y);
      ctx.fillStyle = colour;
      ctx.fillText(txt, x, y);
    };
    ctx.textAlign = 'left';
    halo('antipode 180°', px0 + 6, Y(180) - 5, INK.lo);
    halo(`bound ${cap.toFixed(1)}°`, px0 + 6, Y(cap) - 5, accent);
    halo('trained', X(0) + 4, Y(180) + 16, INK.lo);
    ctx.textAlign = 'center';
    for (const r of [0, 3, 6, 9, 12]) ctx.fillText(String(r), X(r), py1 + 14);
    ctx.textAlign = 'right';
    ctx.fillText('pass r', px1, py0 - 8);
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
