// Mathematics atlas: one small animated glyph per mathematical object the stack relies on.
// The cards (name, formula, where it is used) are static HTML; this module only draws the
// <canvas data-glyph="..."> inside each card. Every glyph draws the real object: the actual
// parity-check matrix, the actual Sylvester matrix, real Hopf fibres, the real codebook levels.

import { INK, LAYER_COLORS, TAU, animate, clamp, mulberry32, project, qmul, rgba, rotX, rotY } from '../lib/kit.js';

const MONO = '10px "JetBrains Mono", ui-monospace, monospace';

// ── exact objects ────────────────────────────────────────────────────────────────────

/** Extended Hamming [16,11,4]: column j of the parity-check matrix is the 5-bit label (j | 16). */
export const hammingColumn = (j) => j | 16;

/** Syndrome of a 16-bit word: XOR of the labels of its set bits. Zero iff the word is a codeword. */
export function syndrome16(word) {
  let s = 0;
  for (let j = 0; j < 16; j += 1) if ((word >> j) & 1) s ^= hammingColumn(j);
  return s;
}

/** Sylvester Hadamard entry: H[i][j] = (-1)^popcount(i & j). */
export function sylvester(i, j) {
  let v = i & j;
  let p = 0;
  while (v) {
    p ^= v & 1;
    v >>= 1;
  }
  return p ? -1 : 1;
}

/** 3-bit Lloyd-Max reconstruction levels for a unit Gaussian (the constants in the KV-cache kernels). */
export const LLOYD_MAX_8 = [-2.1519927, -1.3439093, -0.7560053, -0.2450942, 0.2450942, 0.7560053, 1.3439093, 2.1519927];

/** Rational Cayley chart onto the unit circle: t -> ((1 - t^2), 2t) / (1 + t^2). Never reaches (-1, 0). */
export const cayley = (t) => [(1 - t * t) / (1 + t * t), (2 * t) / (1 + t * t)];

/** Neumaier compensated sum; returns { naive, compensated }. */
export function neumaier(values) {
  let s = 0;
  let c = 0;
  let naive = 0;
  for (const x of values) {
    naive += x;
    const t = s + x;
    c += Math.abs(s) >= Math.abs(x) ? s - t + x : x - t + s;
    s = t;
  }
  return { naive, compensated: s + c };
}

/** Largest activation integer of the three-limb integer dot product: 126 * 2^14. */
export const DP4A22_MAX = 2064384;
const roundAway = (x) => (x < 0 ? -Math.round(-x) : Math.round(x));

/** q = 2^14 hi + 2^7 md + lo with rounding half away from zero; hi in [-126,126], md and lo in [-64,64]. */
export function splitLimbs(q) {
  const hi = roundAway(q / 16384);
  const r = q - 16384 * hi;
  const md = roundAway(r / 128);
  return [hi, md, r - 128 * md];
}

/** Point on the Hopf fibre over the base point (theta, phi) of S^2, at fibre angle psi, as (w, x, y, z). */
export function hopfFibre(theta, phi, psi) {
  const a = Math.cos(theta / 2);
  const b = Math.sin(theta / 2);
  return [a * Math.cos(psi), a * Math.sin(psi), b * Math.cos(psi + phi), b * Math.sin(psi + phi)];
}

/** Stereographic projection S^3 -> R^3 from the pole (0, 0, 0, 1). */
export const stereo = (q) => {
  const k = 1 / (1.0001 - q[3]);
  return [q[0] * k, q[1] * k, q[2] * k];
};

// ── glyphs: (ctx, w, h, t, accent) ───────────────────────────────────────────────────

function glow(ctx, x, y, r, colour, alpha = 1) {
  const g = ctx.createRadialGradient(x, y, 0, x, y, r);
  g.addColorStop(0, rgba(colour, 0.95 * alpha));
  g.addColorStop(0.35, rgba(colour, 0.35 * alpha));
  g.addColorStop(1, rgba(colour, 0));
  ctx.fillStyle = g;
  ctx.fillRect(x - r, y - r, r * 2, r * 2);
}

const GLYPHS = {
  // 5 x 16 parity-check matrix; a single flipped bit sweeps across and its syndrome lights its column.
  hamming(ctx, w, h, t, accent) {
    const cols = 16;
    const rows = 5;
    const cell = Math.min((w - 28) / cols, (h - 46) / rows);
    const x0 = (w - cell * cols) / 2;
    const y0 = (h - cell * rows) / 2 - 8;
    const flip = Math.floor(t * 1.6) % cols;
    const syn = syndrome16(1 << flip);
    for (let j = 0; j < cols; j += 1) {
      for (let r = 0; r < rows; r += 1) {
        const bit = (hammingColumn(j) >> (rows - 1 - r)) & 1;
        const cx = x0 + (j + 0.5) * cell;
        const cy = y0 + (r + 0.5) * cell;
        const hot = j === flip;
        if (bit) {
          if (hot) glow(ctx, cx, cy, cell * 0.9, accent);
          ctx.fillStyle = hot ? '#fff' : rgba(accent, 0.75);
          ctx.fillRect(cx - cell * 0.26, cy - cell * 0.26, cell * 0.52, cell * 0.52);
        } else {
          ctx.fillStyle = hot ? rgba(accent, 0.5) : INK.line;
          ctx.fillRect(cx - 1, cy - 1, 2, 2);
        }
      }
    }
    ctx.font = MONO;
    ctx.fillStyle = INK.lo;
    ctx.textAlign = 'center';
    ctx.fillText(`flip bit ${String(flip).padStart(2, '0')}  →  syndrome ${syn.toString(2).padStart(5, '0')}`, w / 2, h - 12);
  },

  // Construction A in two dimensions: integer points whose parities form a codeword of the
  // [2,1,2] parity code (even coordinate sum). A real point is rounded to its nearest lattice point.
  lattice(ctx, w, h, t, accent) {
    const step = Math.min(w, h) / 6.4;
    const cx = w / 2;
    const cy = h / 2;
    const px = Math.cos(t * 0.5) * 1.9 + Math.cos(t * 1.3) * 0.5;
    const py = Math.sin(t * 0.7) * 1.3;
    let best = null;
    for (let i = -6; i <= 6; i += 1) {
      for (let j = -4; j <= 4; j += 1) {
        const on = ((i + j) & 1) === 0;
        const x = cx + i * step;
        const y = cy - j * step;
        if (x < -4 || x > w + 4 || y < -4 || y > h + 4) continue;
        if (on) {
          const d = (i - px) ** 2 + (j - py) ** 2;
          if (!best || d < best.d) best = { d, x, y };
          ctx.fillStyle = rgba(accent, 0.8);
          ctx.beginPath();
          ctx.arc(x, y, 2.4, 0, TAU);
          ctx.fill();
        } else {
          ctx.fillStyle = INK.line;
          ctx.fillRect(x - 1, y - 1, 2, 2);
        }
      }
    }
    const qx = cx + px * step;
    const qy = cy - py * step;
    // Voronoi cell of the chosen point (a diamond).
    ctx.strokeStyle = rgba(accent, 0.55);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(best.x + step, best.y);
    ctx.lineTo(best.x, best.y - step);
    ctx.lineTo(best.x - step, best.y);
    ctx.lineTo(best.x, best.y + step);
    ctx.closePath();
    ctx.stroke();
    ctx.strokeStyle = rgba('#ffffff', 0.7);
    ctx.beginPath();
    ctx.moveTo(qx, qy);
    ctx.lineTo(best.x, best.y);
    ctx.stroke();
    glow(ctx, best.x, best.y, 14, accent);
    ctx.fillStyle = '#fff';
    ctx.beginPath();
    ctx.arc(qx, qy, 2.6, 0, TAU);
    ctx.fill();
  },

  // Shells of a lattice and the ball that a bit budget buys.
  shells(ctx, w, h, t, accent) {
    const cx = w / 2;
    const cy = h / 2;
    const rMax = Math.min(w, h) * 0.46;
    const ball = 0.35 + 0.6 * (0.5 + 0.5 * Math.sin(t * 0.7));
    const rand = mulberry32(16);
    for (let s = 1; s <= 7; s += 1) {
      const r = (rMax * Math.sqrt(s)) / Math.sqrt(7);
      const inside = r <= ball * rMax;
      ctx.strokeStyle = rgba(accent, inside ? 0.5 : 0.12);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, TAU);
      ctx.stroke();
      const n = 4 + s * 5;
      for (let i = 0; i < n; i += 1) {
        const a = rand() * TAU + t * 0.05 * (s % 2 ? 1 : -1);
        ctx.fillStyle = inside ? rgba(accent, 0.95) : INK.line;
        ctx.fillRect(cx + Math.cos(a) * r - 1.2, cy + Math.sin(a) * r - 1.2, 2.4, 2.4);
      }
    }
    ctx.strokeStyle = '#fff';
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.arc(cx, cy, ball * rMax, 0, TAU);
    ctx.stroke();
    ctx.setLineDash([]);
  },

  // The 16 x 16 Sylvester Hadamard matrix; one row at a time is highlighted.
  hadamard(ctx, w, h, t, accent) {
    const n = 16;
    const cell = Math.min((w - 24) / n, (h - 20) / n);
    const x0 = (w - cell * n) / 2;
    const y0 = (h - cell * n) / 2;
    const row = Math.floor(t * 2) % n;
    for (let i = 0; i < n; i += 1) {
      for (let j = 0; j < n; j += 1) {
        const plus = sylvester(i, j) > 0;
        const a = i === row ? 1 : 0.42;
        ctx.fillStyle = plus ? rgba(accent, 0.85 * a) : rgba('#94a3b8', 0.16 * a + 0.03);
        ctx.fillRect(x0 + j * cell + 0.6, y0 + i * cell + 0.6, cell - 1.2, cell - 1.2);
      }
    }
  },

  // Hopf fibres: linked circles in S^3, stereographically projected. One fibre family per latitude.
  hopf(ctx, w, h, t, accent) {
    const cx = w / 2;
    const cy = h / 2;
    const scale = Math.min(w, h) * 0.2;
    ctx.globalCompositeOperation = 'lighter';
    const families = [
      [0.9, 9, accent],
      [1.6, 7, '#f1f5ff'],
      [2.3, 5, LAYER_COLORS[2]],
    ];
    for (const [theta, count, colour] of families) {
      for (let f = 0; f < count; f += 1) {
        const phi = (f / count) * TAU + t * 0.25;
        ctx.beginPath();
        for (let s = 0; s <= 48; s += 1) {
          const p3 = stereo(hopfFibre(theta, phi, (s / 48) * TAU));
          const r = rotX(rotY(p3, t * 0.2), 1.05);
          const sp = project(r, cx, cy, scale, 9);
          if (s === 0) ctx.moveTo(sp[0], sp[1]);
          else ctx.lineTo(sp[0], sp[1]);
        }
        ctx.strokeStyle = rgba(colour, 0.5);
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }
    ctx.globalCompositeOperation = 'source-over';
  },

  // A unit quaternion acting as a rotation: an orthonormal frame carried by q(t) = q1 q2.
  quaternion(ctx, w, h, t, accent) {
    const cx = w / 2;
    const cy = h / 2;
    const scale = Math.min(w, h) * 0.3;
    const q1 = [Math.cos(t * 0.35), Math.sin(t * 0.35) * 0.6, Math.sin(t * 0.35) * 0.8, 0];
    const q2 = [Math.cos(t * 0.21), 0, Math.sin(t * 0.21) * 0.6, Math.sin(t * 0.21) * 0.8];
    const q = qmul(q1, q2);
    const rot = (v) => {
      const r = qmul(qmul(q, [0, ...v]), [q[0], -q[1], -q[2], -q[3]]);
      return [r[1], r[2], r[3]];
    };
    // Reference sphere.
    ctx.strokeStyle = INK.line;
    ctx.lineWidth = 1;
    for (const tilt of [0, 1]) {
      ctx.beginPath();
      for (let s = 0; s <= 60; s += 1) {
        const a = (s / 60) * TAU;
        const p = tilt ? [Math.cos(a), Math.sin(a), 0] : [Math.cos(a), 0, Math.sin(a)];
        const sp = project(rotX(p, 0.45), cx, cy, scale, 6);
        if (s === 0) ctx.moveTo(sp[0], sp[1]);
        else ctx.lineTo(sp[0], sp[1]);
      }
      ctx.stroke();
    }
    const axes = [
      [[1, 0, 0], accent],
      [[0, 1, 0], '#f1f5ff'],
      [[0, 0, 1], LAYER_COLORS[2]],
    ];
    const o = project([0, 0, 0], cx, cy, scale, 6);
    for (const [axis, colour] of axes) {
      const tip = project(rotX(rot(axis), 0.45), cx, cy, scale, 6);
      ctx.strokeStyle = rgba(colour, 0.9);
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(o[0], o[1]);
      ctx.lineTo(tip[0], tip[1]);
      ctx.stroke();
      glow(ctx, tip[0], tip[1], 10, colour, 0.9);
    }
    ctx.font = MONO;
    ctx.textAlign = 'center';
    ctx.fillStyle = INK.lo;
    ctx.fillText(`|q| = ${Math.hypot(...q).toFixed(6)}`, w / 2, h - 10);
  },

  // Hillis-Steele prefix scan over 8 lanes: log2(8) = 3 rounds, each lane combining with the lane 2^k to its left.
  scan(ctx, w, h, t, accent) {
    const lanes = 8;
    const rounds = 3;
    const padX = 22;
    const top = 16;
    const dx = (w - padX * 2) / (lanes - 1);
    const dy = (h - top - 30) / rounds;
    const phase = (t * 0.7) % (rounds + 1);
    for (let k = 0; k < rounds; k += 1) {
      const lit = clamp(phase - k, 0, 1);
      const shift = 1 << k;
      for (let i = 0; i < lanes; i += 1) {
        const x = padX + i * dx;
        const y0 = top + k * dy;
        const y1 = y0 + dy;
        ctx.strokeStyle = INK.line;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x, y0);
        ctx.lineTo(x, y1);
        ctx.stroke();
        if (i >= shift) {
          const xs = padX + (i - shift) * dx;
          ctx.strokeStyle = rgba(accent, 0.2 + 0.7 * lit);
          ctx.beginPath();
          ctx.moveTo(xs, y0);
          ctx.lineTo(xs + (x - xs) * lit, y0 + (y1 - y0) * lit);
          ctx.stroke();
        }
      }
    }
    for (let k = 0; k <= rounds; k += 1) {
      for (let i = 0; i < lanes; i += 1) {
        const done = phase >= k;
        ctx.fillStyle = done ? rgba(accent, 0.95) : INK.line;
        ctx.beginPath();
        ctx.arc(padX + i * dx, top + k * dy, done ? 2.8 : 2, 0, TAU);
        ctx.fill();
      }
    }
    ctx.font = MONO;
    ctx.fillStyle = INK.lo;
    ctx.textAlign = 'center';
    ctx.fillText('8 lanes · 3 rounds · lane i now holds q₀…qᵢ', w / 2, h - 8);
  },

  // Rational Cayley chart: the whole real line lands on the circle without ever reaching the antipode.
  cayley(ctx, w, h, t, accent) {
    const r = Math.min(w * 0.22, h * 0.36);
    const cx = w * 0.36;
    const cy = h / 2;
    const lineX = cx + r; // tangent line at angle 0
    ctx.strokeStyle = INK.line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, TAU);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(lineX, 6);
    ctx.lineTo(lineX, h - 6);
    ctx.stroke();
    // antipode marker
    ctx.strokeStyle = rgba(INK.bad, 0.9);
    ctx.beginPath();
    ctx.arc(cx - r, cy, 4, 0, TAU);
    ctx.stroke();
    const tv = Math.tan(Math.sin(t * 0.6) * 1.25);
    for (let k = -6; k <= 6; k += 1) {
      const [c, s] = cayley(k * 0.5);
      ctx.fillStyle = rgba(accent, 0.35);
      ctx.fillRect(cx + c * r - 1, cy - s * r - 1, 2, 2);
    }
    const [c, s] = cayley(tv);
    const px = cx + c * r;
    const py = cy - s * r;
    const ly = clamp(cy - tv * r * 2, -40, h + 40); // point 2t on the tangent line, seen from the antipode
    ctx.strokeStyle = rgba(accent, 0.6);
    ctx.beginPath();
    ctx.moveTo(cx - r, cy);
    ctx.lineTo(lineX, ly);
    ctx.stroke();
    glow(ctx, px, py, 12, accent);
    ctx.fillStyle = '#fff';
    ctx.beginPath();
    ctx.arc(px, py, 2.6, 0, TAU);
    ctx.fill();
    ctx.font = MONO;
    ctx.fillStyle = INK.lo;
    ctx.textAlign = 'left';
    ctx.fillText(`t = ${tv.toFixed(2)}`, lineX + 10, 18);
    ctx.fillText('no sin, no cos', lineX + 10, h - 12);
  },

  // Summing 1, then many tiny terms: the naive float sum loses them, the compensated sum does not.
  neumaier(ctx, w, h, t, accent) {
    const n = 60;
    const upto = Math.floor((t * 14) % (n + 20));
    const values = [1e16];
    for (let i = 0; i < Math.min(upto, n); i += 1) values.push(1);
    values.push(-1e16);
    const { naive, compensated } = neumaier(values);
    const exact = Math.min(upto, n);
    const bar = (y, v, colour, label) => {
      const full = w - 40;
      ctx.fillStyle = INK.line;
      ctx.fillRect(20, y, full, 8);
      ctx.fillStyle = colour;
      ctx.fillRect(20, y, (full * clamp(v, 0, n)) / n, 8);
      ctx.font = MONO;
      ctx.textAlign = 'left';
      ctx.fillStyle = INK.lo;
      ctx.fillText(label, 20, y - 6);
      ctx.textAlign = 'right';
      ctx.fillStyle = INK.hi;
      ctx.fillText(String(v), w - 20, y - 6);
    };
    bar(h * 0.28, exact, rgba('#94a3b8', 0.6), 'true sum of the small terms');
    bar(h * 0.56, naive, rgba(INK.bad, 0.85), 'naive float64 sum');
    bar(h * 0.84, compensated, rgba(accent, 0.95), 'compensated sum');
  },

  // 3-bit Lloyd-Max codebook for a unit Gaussian: 8 levels, samples snap to the nearest.
  lloyd(ctx, w, h, t, accent) {
    const x0 = 14;
    const x1 = w - 14;
    const base = h - 26;
    const sx = (v) => x0 + ((v + 3.2) / 6.4) * (x1 - x0);
    ctx.strokeStyle = INK.line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i <= 80; i += 1) {
      const v = -3.2 + (6.4 * i) / 80;
      const y = base - Math.exp(-0.5 * v * v) * (h - 50);
      if (i === 0) ctx.moveTo(sx(v), y);
      else ctx.lineTo(sx(v), y);
    }
    ctx.stroke();
    const sample = 2.6 * Math.sin(t * 0.9) * Math.cos(t * 0.37);
    let k = 0;
    for (let i = 1; i < 8; i += 1) if (Math.abs(LLOYD_MAX_8[i] - sample) < Math.abs(LLOYD_MAX_8[k] - sample)) k = i;
    LLOYD_MAX_8.forEach((lv, i) => {
      const y = base - Math.exp(-0.5 * lv * lv) * (h - 50);
      ctx.strokeStyle = rgba(accent, i === k ? 1 : 0.4);
      ctx.beginPath();
      ctx.moveTo(sx(lv), base);
      ctx.lineTo(sx(lv), y);
      ctx.stroke();
      if (i === k) glow(ctx, sx(lv), y, 10, accent);
    });
    ctx.fillStyle = '#fff';
    ctx.beginPath();
    ctx.arc(sx(sample), base + 8, 2.6, 0, TAU);
    ctx.fill();
    ctx.font = MONO;
    ctx.textAlign = 'center';
    ctx.fillStyle = INK.lo;
    ctx.fillText(`code ${k.toString(2).padStart(3, '0')}  →  ${LLOYD_MAX_8[k].toFixed(4)}`, w / 2, h - 4);
  },

  // dp4a22: a 22-bit activation integer split into three int8 limbs, q = 2^14 hi + 2^7 md + lo.
  limbs(ctx, w, h, t, accent) {
    const q = Math.round(Math.sin(t * 0.5) * DP4A22_MAX);
    const [hi, md, lo] = splitLimbs(q);
    const back = 16384 * hi + 128 * md + lo;
    const bw = (w - 52) / 3;
    ctx.font = MONO;
    ctx.textAlign = 'center';
    ctx.fillStyle = INK.hi;
    ctx.fillText(`q = ${q}`, w / 2, 18);
    [
      [hi, '× 2¹⁴', 126],
      [md, '× 2⁷', 64],
      [lo, '× 1', 64],
    ].forEach(([limb, label, range], pos) => {
      const bx = 16 + pos * (bw + 10);
      const by = h * 0.36;
      ctx.strokeStyle = rgba(accent, 0.7);
      ctx.lineWidth = 1;
      ctx.strokeRect(bx, by, bw, h * 0.3);
      ctx.fillStyle = rgba(accent, 0.1 + (0.55 * Math.abs(limb)) / range);
      ctx.fillRect(bx, by, bw, h * 0.3);
      ctx.fillStyle = '#fff';
      ctx.fillText(String(limb), bx + bw / 2, by + h * 0.15 + 4);
      ctx.fillStyle = INK.lo;
      ctx.fillText(label, bx + bw / 2, by + h * 0.3 + 14);
    });
    ctx.fillStyle = back === q ? INK.good : INK.bad;
    ctx.fillText(back === q ? 'three int8 limbs recombine exactly' : 'mismatch', w / 2, h - 8);
  },

  // Hamming(72,64): a 64-bit word plus 8 check bits; one flipped bit is located and healed.
  secded72(ctx, w, h, t, accent) {
    const cols = 18;
    const rows = 4;
    const cell = Math.min((w - 24) / cols, (h - 44) / rows);
    const x0 = (w - cell * cols) / 2;
    const y0 = (h - cell * rows) / 2 - 8;
    const cycle = t % 4;
    const flip = (Math.floor(t / 4) * 29) % 72;
    const rand = mulberry32(72);
    for (let i = 0; i < 72; i += 1) {
      const bit = rand() > 0.5;
      const c = i % cols;
      const r = Math.floor(i / cols);
      const x = x0 + c * cell;
      const y = y0 + r * cell;
      const check = i >= 64;
      const bad = i === flip && cycle > 0.8 && cycle < 2.6;
      const colour = check ? '#f1f5ff' : accent;
      ctx.fillStyle = bad ? INK.bad : rgba(colour, (bit ? 0.85 : 0.14) + (check ? 0.05 : 0));
      ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
      if (bad) glow(ctx, x + cell / 2, y + cell / 2, cell * 1.4, INK.bad);
      if (i === flip && cycle >= 2.6) glow(ctx, x + cell / 2, y + cell / 2, cell * 1.4, INK.good, clamp(4 - cycle, 0, 1));
    }
    ctx.font = MONO;
    ctx.textAlign = 'center';
    ctx.fillStyle = cycle < 0.8 ? INK.lo : cycle < 2.6 ? INK.bad : INK.good;
    ctx.fillText(cycle < 0.8 ? '64 data bits + 8 check bits' : cycle < 2.6 ? `bit ${flip} flipped → syndrome names it` : 'corrected in the register', w / 2, h - 10);
  },

  // Loop orbit: successive pass states spiral in; each step is shorter than the last by the ratio rho.
  orbit(ctx, w, h, t, accent) {
    const rho = 0.25 + 0.6 * (0.5 + 0.5 * Math.sin(t * 0.35));
    const bound = (Math.sqrt(5) - 1) / 2;
    const ok = rho < bound;
    const cx = w * 0.42;
    const cy = h * 0.5;
    let x = Math.min(w, h) * 0.42;
    let y = 0;
    let step = Math.min(w, h) * 0.5;
    let ang = 2.2;
    ctx.lineWidth = 1.2;
    for (let p = 0; p < 12; p += 1) {
      const nx = x + Math.cos(ang) * step;
      const ny = y + Math.sin(ang) * step;
      ctx.strokeStyle = rgba(ok ? accent : INK.bad, clamp(0.95 - p * 0.06, 0.2, 1));
      ctx.beginPath();
      ctx.moveTo(cx + x, cy + y);
      ctx.lineTo(cx + nx, cy + ny);
      ctx.stroke();
      ctx.fillStyle = '#fff';
      ctx.fillRect(cx + x - 1.5, cy + y - 1.5, 3, 3);
      x = nx;
      y = ny;
      step *= rho;
      ang += 1.9;
    }
    glow(ctx, cx + x, cy + y, 10, ok ? accent : INK.bad);
    ctx.font = MONO;
    ctx.textAlign = 'right';
    ctx.fillStyle = ok ? INK.good : INK.bad;
    ctx.fillText(`ρ = ${rho.toFixed(3)} ${ok ? '<' : '≥'} 0.618`, w - 12, h - 12);
  },

  // Antithetic probes: each direction is tried at +sigma and -sigma; the reward difference weights it.
  es(ctx, w, h, t, accent) {
    const cx = w / 2;
    const cy = h / 2;
    const rand = mulberry32(5);
    const reward = (x, y) => -((x - 0.55) ** 2 + 1.8 * (y + 0.3) ** 2);
    const th = { x: 0.25 * Math.cos(t * 0.3), y: 0.2 * Math.sin(t * 0.23) };
    const s = Math.min(w, h) * 0.42;
    ctx.strokeStyle = INK.line;
    ctx.lineWidth = 1;
    for (let k = 1; k <= 4; k += 1) {
      ctx.beginPath();
      ctx.ellipse(cx + 0.55 * s, cy + 0.3 * s, k * 0.3 * s, (k * 0.3 * s) / Math.sqrt(1.8), 0, 0, TAU);
      ctx.stroke();
    }
    let gx = 0;
    let gy = 0;
    const sigma = 0.3;
    for (let p = 0; p < 6; p += 1) {
      const a = rand() * TAU;
      const ex = Math.cos(a);
      const ey = Math.sin(a);
      const d = reward(th.x + sigma * ex, th.y + sigma * ey) - reward(th.x - sigma * ex, th.y - sigma * ey);
      gx += d * ex;
      gy += d * ey;
      for (const sign of [1, -1]) {
        const px = cx + (th.x + sign * sigma * ex) * s;
        const py = cy - (th.y + sign * sigma * ey) * s;
        ctx.strokeStyle = rgba(accent, 0.35);
        ctx.beginPath();
        ctx.moveTo(cx + th.x * s, cy - th.y * s);
        ctx.lineTo(px, py);
        ctx.stroke();
        ctx.fillStyle = rgba(accent, sign * d > 0 ? 1 : 0.4);
        ctx.beginPath();
        ctx.arc(px, py, sign * d > 0 ? 3 : 2, 0, TAU);
        ctx.fill();
      }
    }
    const n = Math.hypot(gx, gy) || 1;
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(cx + th.x * s, cy - th.y * s);
    ctx.lineTo(cx + (th.x + (gx / n) * 0.42) * s, cy - (th.y + (gy / n) * 0.42) * s);
    ctx.stroke();
    glow(ctx, cx + th.x * s, cy - th.y * s, 9, '#ffffff', 0.8);
  },

  // A small dependency graph settling into its topological order.
  dag(ctx, w, h, t, accent) {
    const nodes = [
      [0.12, 0.75], [0.3, 0.3], [0.34, 0.8], [0.52, 0.55], [0.7, 0.25], [0.72, 0.8], [0.9, 0.5],
    ];
    const edges = [[0, 1], [0, 2], [1, 3], [2, 3], [3, 4], [3, 5], [4, 6], [5, 6], [1, 4]];
    const order = Math.floor((t * 1.4) % (nodes.length + 3));
    ctx.lineWidth = 1;
    for (const [a, b] of edges) {
      const lit = a < order && b < order;
      ctx.strokeStyle = lit ? rgba(accent, 0.75) : INK.line;
      ctx.beginPath();
      ctx.moveTo(nodes[a][0] * w, nodes[a][1] * h);
      ctx.lineTo(nodes[b][0] * w, nodes[b][1] * h);
      ctx.stroke();
    }
    nodes.forEach(([x, y], i) => {
      const done = i < order;
      if (done) glow(ctx, x * w, y * h, 12, LAYER_COLORS[i + 1] || accent, 0.9);
      ctx.fillStyle = done ? '#fff' : INK.lo;
      ctx.beginPath();
      ctx.arc(x * w, y * h, 3, 0, TAU);
      ctx.fill();
      ctx.font = MONO;
      ctx.textAlign = 'center';
      ctx.fillStyle = INK.lo;
      if (done) ctx.fillText(String(i + 1), x * w, y * h - 10);
    });
  },
};

export const GLYPH_NAMES = Object.keys(GLYPHS);

/** Register extra glyphs (used by the build to add layer-specific objects without touching the core set). */
export function registerGlyph(name, draw) {
  GLYPHS[name] = draw;
}

export default function mount(root) {
  const items = [...root.querySelectorAll('canvas[data-glyph]')].map((canvas) => {
    const ctx = canvas.getContext('2d');
    const card = canvas.closest('.atlas-card') || canvas;
    const accent = (getComputedStyle(card).getPropertyValue('--accent') || '').trim();
    return { canvas, ctx, name: canvas.dataset.glyph, visible: false, w: 0, h: 0, accent: /^#[0-9a-f]{6}$/i.test(accent) ? accent : '#22d3ee' };
  });
  const fit = (it) => {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.round(it.canvas.clientWidth));
    const h = Math.max(1, Math.round(it.canvas.clientHeight));
    if (w === it.w && h === it.h) return;
    it.w = w;
    it.h = h;
    it.canvas.width = Math.round(w * dpr);
    it.canvas.height = Math.round(h * dpr);
    it.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  };
  const ro = new ResizeObserver(() => {
    items.forEach(fit);
    loop.kick();
  });
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      const it = items.find((x) => x.canvas === e.target);
      if (it) it.visible = e.isIntersecting;
    }
    loop.kick();
  });
  for (const it of items) {
    ro.observe(it.canvas);
    io.observe(it.canvas);
    fit(it);
  }
  const loop = animate(root, (t) => {
    for (const it of items) {
      if (!it.visible || it.w < 60 || it.h < 40) continue;
      const draw = GLYPHS[it.name];
      it.ctx.clearRect(0, 0, it.w, it.h);
      if (draw) draw(it.ctx, it.w, it.h, t + 2.2, it.accent);
    }
  });
  return {
    destroy() {
      loop.stop();
      ro.disconnect();
      io.disconnect();
    },
  };
}
