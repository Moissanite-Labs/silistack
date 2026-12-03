// Catch a corrupted matrix product, find the row, heal it.
// Follows silikernels/exact16_freivalds_secded/exact16_freivalds_secded_verify.py (part B):
//   Freivalds: draw r in GF(p)^M, p = 2^61 - 1; accept Y = W X only if r^T Y = (r^T W) X (mod p),
//   two independent rounds, false-accept probability <= 1/p^2 ~ 1.88e-37.
//   Two spare rows: w_sum[k] = sum_r W[r][k] and w_lin[k] = sum_r (r+1) W[r][k]. For each batch
//   column b: s0 = sum_r Y[r][b] - w_sum.x_b and s1 = sum_r (r+1) Y[r][b] - w_lin.x_b. A fault
//   confined to one row gives s1 / s0 = row + 1 in every faulty column, and subtracting s0 heals it.
// Exact BigInt arithmetic on a small seeded integer matrix (the repo's own dense check is 64 x 128, B = 16).

import { INK, accentOf, animate, button, canvas2d, controls, mulberry32, readouts, rgba, stage, statusLine } from '../lib/kit.js';

export const P = (1n << 61n) - 1n;
const mod = (x) => ((x % P) + P) % P;
function powMod(base, exp) {
  let result = 1n;
  let b = mod(base);
  let e = exp;
  while (e > 0n) {
    if (e & 1n) result = (result * b) % P;
    b = (b * b) % P;
    e >>= 1n;
  }
  return result;
}

export function makeProblem(seed, M = 6, K = 8, B = 4) {
  const rnd = mulberry32(seed);
  const int = (lo, hi) => lo + Math.floor(rnd() * (hi - lo + 1));
  const W = Array.from({ length: M }, () => Array.from({ length: K }, () => int(-8, 7)));
  const X = Array.from({ length: K }, () => Array.from({ length: B }, () => int(-9, 9) || 3));
  const Y = W.map((row) => Array.from({ length: B }, (_, b) => row.reduce((acc, w, k) => acc + w * X[k][b], 0)));
  const field = () => BigInt(1 + Math.floor(rnd() * 2 ** 30)) * BigInt(1 + Math.floor(rnd() * 2 ** 30)) % (P - 1n) + 1n;
  const r = [0, 1].map(() => Array.from({ length: M }, field));
  const wSum = Array.from({ length: K }, (_, k) => W.reduce((acc, row) => acc + row[k], 0));
  const wLin = Array.from({ length: K }, (_, k) => W.reduce((acc, row, i) => acc + (i + 1) * row[k], 0));
  const spSum = Array.from({ length: B }, (_, b) => wSum.reduce((acc, w, k) => acc + w * X[k][b], 0));
  const spLin = Array.from({ length: B }, (_, b) => wLin.reduce((acc, w, k) => acc + w * X[k][b], 0));
  // (r^T W) X, the verifier's side: it never recomputes W X.
  const rhs = r.map((rv) => {
    const rw = Array.from({ length: K }, (_, k) => rv.reduce((acc, ri, i) => mod(acc + ri * BigInt(W[i][k])), 0n));
    return Array.from({ length: B }, (_, b) => rw.reduce((acc, v, k) => mod(acc + v * BigInt(X[k][b])), 0n));
  });
  return { M, K, B, W, X, Y, r, spSum, spLin, rhs };
}

function freivaldsRounds(p, Yw) {
  return p.r.map((rv, n) => {
    const lhs = Array.from({ length: p.B }, (_, b) => rv.reduce((acc, ri, i) => mod(acc + ri * BigInt(Yw[i][b])), 0n));
    return { lhs, pass: lhs.every((v, b) => v === p.rhs[n][b]) };
  });
}

/** Run both checks on a (possibly corrupted) output Yw. */
export function verify(p, Yw) {
  const rounds = freivaldsRounds(p, Yw);
  const cols = [];
  let est = null;
  let consistent = true;
  for (let b = 0; b < p.B; b += 1) {
    const s0 = Yw.reduce((acc, row) => acc + row[b], 0) - p.spSum[b];
    const s1 = Yw.reduce((acc, row, i) => acc + (i + 1) * row[b], 0) - p.spLin[b];
    let row = null;
    if (s0 !== 0) {
      row = Number(mod(mod(BigInt(s1)) * powMod(BigInt(s0), P - 2n)) - 1n);
      if (est === null) est = row;
      if (row !== est) consistent = false;
    } else if (s1 !== 0) consistent = false;
    cols.push({ s0, s1, row });
  }
  const detected = rounds.some((r) => !r.pass);
  const located = detected && consistent && est !== null && est >= 0 && est < p.M;
  // The repo's test knows the injected row and accepts only est_row == r_fault. A live verifier
  // does not, and two faults sharing one column can give an integer s1/s0 inside [1, M] that names
  // an innocent row. So the repair is offered only if the healed Y then passes both rounds.
  let healable = located;
  if (located) {
    const healed = Yw.map((row, i) => (i === est ? row.map((y, b) => y - cols[b].s0) : row));
    healable = freivaldsRounds(p, healed).every((r) => r.pass);
  }
  return { rounds, cols, detected, healable, mislocated: located && !healable, row: healable ? est : null, pointed: located ? est : null };
}

export function heal(p, Yw, v) {
  if (!v.healable) return Yw;
  return Yw.map((row, i) => (i === v.row ? row.map((y, b) => y - v.cols[b].s0) : row));
}

export default function mount(root) {
  const accent = accentOf(root);
  let seed = 61;
  let prob = makeProblem(seed);
  let Yw = prob.Y.map((r) => [...r]);
  let faults = [];
  let healedRow = -1;
  const rnd = mulberry32(977);

  const top = controls(root, true);
  const inject = (rowsWanted) => {
    Yw = prob.Y.map((r) => [...r]);
    faults = [];
    healedRow = -1;
    const first = Math.floor(rnd() * prob.M);
    const rows = rowsWanted === 1 ? [first] : [first, (first + 1 + Math.floor(rnd() * (prob.M - 1))) % prob.M];
    for (const r of rows) {
      const b = Math.floor(rnd() * prob.B);
      Yw[r][b] ^= 1 << Math.floor(rnd() * 9);
      faults.push([r, b]);
    }
    refresh();
  };
  button(top, { label: 'Flip a bit in Y', onClick: () => inject(1) });
  button(top, { label: 'Corrupt two rows', onClick: () => inject(2) });
  const healBtn = button(top, {
    label: 'Heal',
    onClick: () => {
      const v = verify(prob, Yw);
      if (!v.healable) return;
      healedRow = v.row;
      Yw = heal(prob, Yw, v);
      faults = [];
      refresh();
    },
  });
  button(top, { label: 'New matrices', onClick: () => { seed += 1; prob = makeProblem(seed); Yw = prob.Y.map((r) => [...r]); faults = []; healedRow = -1; refresh(); } });
  const st = stage(root);
  const view = canvas2d(st, {
    aspect: 0.5,
    minHeight: 230,
    maxHeight: 330,
    label:
      'Three integer grids: a 6 by 8 weight matrix W, an 8 by 4 input batch X and the 6 by 4 product Y. A corrupted cell of Y glows red. Under Y, each column’s checksum error s0; two lamps show whether each Freivalds round matched; an arrow beside Y points at the output row the two spare checksum rows identify. On narrow screens X is hidden.',
  });
  const out = readouts(root, [
    { key: 'r1', label: 'round 1 · rᵀY = (rᵀW)X' },
    { key: 'r2', label: 'round 2' },
    { key: 'row', label: 'spare rows say' },
    { key: 'verdict', label: 'verdict' },
  ]);
  const status = statusLine(root);

  function refresh() {
    const v = verify(prob, Yw);
    out.set('r1', v.rounds[0].pass ? 'match' : 'MISMATCH', v.rounds[0].pass ? 'ok' : 'bad');
    out.set('r2', v.rounds[1].pass ? 'match' : 'MISMATCH', v.rounds[1].pass ? 'ok' : 'bad');
    out.set('row', !v.detected ? '—' : v.healable ? `row ${v.row}` : v.mislocated ? `row ${v.pointed}, fails re-check` : 'inconsistent', !v.detected ? '' : v.healable ? 'acc' : 'warn');
    out.set('verdict', !v.detected ? (healedRow >= 0 ? 'healed, clean' : 'clean') : v.healable ? 'detected, healable' : 'detected, not healable', !v.detected ? 'ok' : v.healable ? 'warn' : 'bad');
    healBtn.disabled = !v.healable;
    const cost = 'Checking costs a matrix-vector product, not a matrix product: 3.2775% of the multiply-adds for a 1536 × 8960 product at batch 64 (the repo’s operation count, not a timing).';
    status.set(
      !v.detected
        ? `${healedRow >= 0 ? `Row ${healedRow} repaired by subtracting its checksum error. ` : ''}Both rounds agree, in arithmetic modulo 2<sup>61</sup> − 1. A wrong Y passes two rounds with probability at most 1/p² ≈ 1.88 × 10<sup>−37</sup>. ${cost}`
        : v.healable
          ? `<span class="bad">Mismatch.</span> In every faulty column the two checksum errors satisfy s₁/s₀ = row + 1, and here that names <span class="acc">row ${v.row}</span>. Subtracting s₀ from that row restores it exactly. Press Heal.`
          : v.mislocated
            ? `<span class="bad">Mismatch.</span> The spare rows point at row ${v.pointed}, but subtracting s₀ there still fails Freivalds: two faults in one column added up to look like a single-row error. More than one row is wrong, so the fault is flagged, not repaired. The repo heals single-row faults only.`
            : `<span class="bad">Mismatch</span>, and the checksum errors do not name one row: more than one row is wrong. The fault is detected and flagged, not repaired; that is the limit the repo states for two spare rows.`,
    );
    loop.kick();
  }

  function draw() {
    const { ctx, width: w, height: h } = view;
    ctx.clearRect(0, 0, w, h);
    const v = verify(prob, Yw);
    const narrow = w < 470;
    const gap = narrow ? 8 : 16;
    const unitCols = prob.K + (narrow ? 0 : prob.B) + prob.B * 1.5 + (narrow ? 0.8 : 2.6); // W, X (hidden when narrow), Y, row pointer
    const cell = Math.min((w - 20 - gap * 3) / unitCols, (h - 46) / 8.4, 40);
    const fs = Math.max(10, Math.min(12, cell * 0.42));
    ctx.font = `${fs}px "JetBrains Mono", monospace`;
    const grid = (mat, x0, y0, cw, name, paint) => {
      ctx.fillStyle = INK.lo;
      ctx.textAlign = 'left';
      ctx.fillText(name, x0, y0 - 7);
      mat.forEach((row, i) => {
        row.forEach((val, j) => {
          const x = x0 + j * cw;
          const y = y0 + i * cell;
          const style = paint ? paint(i, j) : null;
          ctx.fillStyle = style && style.fill ? style.fill : rgba('#94a3b8', 0.07);
          ctx.fillRect(x + 1, y + 1, cw - 2, cell - 2);
          ctx.fillStyle = style && style.ink ? style.ink : INK.mid;
          ctx.textAlign = 'center';
          ctx.fillText(String(val), x + cw / 2, y + cell / 2 + fs * 0.36);
        });
      });
      return x0 + mat[0].length * cw;
    };
    const yW = 26 + cell;
    const total = unitCols * cell + gap * 2;
    const xW = Math.max(8, (w - total) / 2);
    const endW = grid(prob.W, xW, yW, cell, `W  ${prob.M}×${prob.K}  int4`, null);
    const xX = endW + gap;
    const endX = narrow ? endW : grid(prob.X, xX, 26, cell, `X  ${prob.K}×${prob.B}`, null);
    const xY = endX + gap;
    const cy = cell * 1.5;
    const isFault = (i, j) => faults.some(([r, b]) => r === i && b === j);
    const endY = grid(Yw, xY, yW, cy, 'Y = W X', (i, j) =>
      isFault(i, j)
        ? { fill: rgba(INK.bad, 0.4), ink: '#fff' }
        : v.healable && i === v.row
          ? { fill: rgba(accent, 0.16), ink: INK.hi }
          : i === healedRow
            ? { fill: rgba(INK.good, 0.16), ink: INK.hi }
            : null,
    );
    // per-column checksum errors under Y
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    const ys = yW + prob.M * cell + 14;
    v.cols.forEach((c, b) => {
      ctx.fillStyle = c.s0 === 0 ? INK.lo : INK.bad;
      ctx.fillText(c.s0 === 0 ? '0' : String(c.s0), xY + b * cy + cy / 2, ys);
    });
    ctx.textAlign = 'left';
    ctx.fillStyle = INK.lo;
    if (!narrow) ctx.fillText('s₀', endY + 6, ys);
    ctx.textAlign = 'center';
    if (!narrow) {
      ctx.fillText('×', endW + gap / 2, yW + (prob.M * cell) / 2);
      ctx.fillText('=', endX + gap / 2, yW + (prob.M * cell) / 2);
    }
    // row pointer
    if (v.healable) {
      const py = yW + v.row * cell + cell / 2;
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(endY + 6, py);
      ctx.lineTo(endY + 22, py);
      ctx.moveTo(endY + 6, py);
      ctx.lineTo(endY + 12, py - 4);
      ctx.moveTo(endY + 6, py);
      ctx.lineTo(endY + 12, py + 4);
      ctx.stroke();
      ctx.fillStyle = accent;
      ctx.textAlign = 'left';
      if (!narrow) ctx.fillText('s₁/s₀ − 1', endY + 26, py + 3);
    }
    // round lamps
    v.rounds.forEach((r, n) => {
      const x = (narrow ? xW : xX) + n * 74;
      const y = (narrow ? yW + prob.M * cell : 26 + prob.K * cell) + (narrow ? 34 : 16);
      if (y > h - 4) return;
      ctx.fillStyle = r.pass ? INK.good : INK.bad;
      ctx.beginPath();
      ctx.arc(x + 5, y - 3, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.textAlign = 'left';
      ctx.fillStyle = INK.lo;
      ctx.fillText(`round ${n + 1}`, x + 14, y);
    });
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
