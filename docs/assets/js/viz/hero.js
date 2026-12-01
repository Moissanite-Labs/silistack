// Hero: an eight-tier hexagonal crystal (moissanite is silicon carbide, a hexagonal crystal).
// Each tier is one layer of the stack; pulses climb bond by bond from tokens (tier 1) to the
// manifest at the apex (tier 8). Purely decorative: a picture of the stack's shape, not data.

import { LAYER_COLORS, animate, canvas2d, clamp, mulberry32, project, reducedMotion, rgba, rotX, rotY } from '../lib/kit.js';

const TIERS = 8;
const A = 0.44; // in-plane lattice constant
const RISE = 0.4; // tier spacing
const PROFILE = [0.5, 0.9, 1.16, 1.2, 1.16, 0.92, 0.5, 0];

function buildCrystal() {
  const nodes = [];
  const tiers = [];
  for (let k = 0; k < TIERS; k += 1) {
    const ids = [];
    const y = (k - (TIERS - 1) / 2) * RISE;
    if (PROFILE[k] === 0) {
      ids.push(nodes.length);
      nodes.push({ p: [0, y, 0], tier: k });
    } else {
      // Triangular lattice, AB-stacked like a hexagonal close packing.
      const ox = k % 2 ? A / 2 : 0;
      const oz = k % 2 ? A / (2 * Math.sqrt(3)) : 0;
      for (let i = -4; i <= 4; i += 1) {
        for (let j = -4; j <= 4; j += 1) {
          const x = (i + j / 2) * A + ox;
          const z = ((j * Math.sqrt(3)) / 2) * A + oz;
          if (Math.hypot(x, z) <= PROFILE[k] + 1e-6) {
            ids.push(nodes.length);
            nodes.push({ p: [x, y, z], tier: k });
          }
        }
      }
    }
    tiers.push(ids);
  }
  const inPlane = [];
  const rising = [];
  const up = nodes.map(() => []);
  for (let k = 0; k < TIERS; k += 1) {
    const ids = tiers[k];
    for (let a = 0; a < ids.length; a += 1) {
      for (let b = a + 1; b < ids.length; b += 1) {
        const pa = nodes[ids[a]].p;
        const pb = nodes[ids[b]].p;
        if (Math.abs(Math.hypot(pa[0] - pb[0], pa[2] - pb[2]) - A) < 1e-3) inPlane.push([ids[a], ids[b], k]);
      }
    }
    if (k === TIERS - 1) continue;
    const above = tiers[k + 1];
    for (const a of ids) {
      const pa = nodes[a].p;
      let best = [];
      let bestD = Infinity;
      for (const b of above) {
        const pb = nodes[b].p;
        const d = Math.hypot(pa[0] - pb[0], pa[2] - pb[2]);
        if (d < bestD - 1e-3) {
          bestD = d;
          best = [b];
        } else if (Math.abs(d - bestD) <= 1e-3) best.push(b);
      }
      for (const b of best) {
        rising.push([a, b, k]);
        up[a].push(b);
      }
    }
  }
  return { nodes, tiers, inPlane, rising, up };
}

function sprite(color) {
  const size = 64;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const g = c.getContext('2d');
  const grad = g.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  grad.addColorStop(0, 'rgba(255,255,255,0.95)');
  grad.addColorStop(0.18, rgba(color, 0.85));
  grad.addColorStop(0.5, rgba(color, 0.18));
  grad.addColorStop(1, rgba(color, 0));
  g.fillStyle = grad;
  g.fillRect(0, 0, size, size);
  return c;
}

export default function mount(root) {
  const crystal = buildCrystal();
  const colors = Array.from({ length: TIERS }, (_, k) => LAYER_COLORS[k + 1]);
  const sprites = colors.map(sprite);
  const white = sprite('#ffffff');
  const view = canvas2d(root, {
    fill: true,
    label:
      'Rotating eight-tier hexagonal crystal lattice. Each tier is coloured as one layer of the stack; points of light climb from the bottom tier to the apex.',
  });

  const rand = mulberry32(0x51c0de);
  const pulses = Array.from({ length: 30 }, (_, i) => spawn(rand, crystal, (i / 30) * (TIERS - 1)));
  const pointer = { x: 0, y: 0, tx: 0, ty: 0 };
  let hot = -1;
  const scratch = crystal.nodes.map(() => [0, 0, 1, 0]);

  root.addEventListener('pointermove', (ev) => {
    const r = root.getBoundingClientRect();
    pointer.tx = clamp(((ev.clientX - r.left) / r.width) * 2 - 1, -1, 1);
    pointer.ty = clamp(((ev.clientY - r.top) / r.height) * 2 - 1, -1, 1);
    loop.kick();
  });
  root.addEventListener('pointerleave', () => {
    pointer.tx = 0;
    pointer.ty = 0;
  });

  function draw(t, dt) {
    const { ctx } = view;
    const w = view.width;
    const h = view.height;
    pointer.x += (pointer.tx - pointer.x) * Math.min(1, dt * 4 + 0.02);
    pointer.y += (pointer.ty - pointer.y) * Math.min(1, dt * 4 + 0.02);
    const spin = t * 0.16 + pointer.x * 0.5 + 0.5;
    const tilt = 0.3 + pointer.y * 0.12;
    const cx = w * 0.46;
    const cy = h * 0.54;
    const scale = Math.min(w / 3.3, h / 4.1);

    ctx.clearRect(0, 0, w, h);
    ctx.globalCompositeOperation = 'lighter';

    for (let i = 0; i < crystal.nodes.length; i += 1) {
      const r = rotX(rotY(crystal.nodes[i].p, spin), tilt);
      const s = project(r, cx, cy, scale, 5.2);
      scratch[i][0] = s[0];
      scratch[i][1] = s[1];
      scratch[i][2] = s[2];
      scratch[i][3] = r[2];
    }

    // Apex beam.
    const apex = scratch[crystal.tiers[TIERS - 1][0]];
    const beam = ctx.createLinearGradient(0, apex[1], 0, apex[1] - h * 0.42);
    beam.addColorStop(0, 'rgba(241,245,255,0.75)');
    beam.addColorStop(1, 'rgba(241,245,255,0)');
    ctx.strokeStyle = beam;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(apex[0], apex[1]);
    ctx.lineTo(apex[0], apex[1] - h * 0.42);
    ctx.stroke();
    ctx.lineWidth = 9;
    ctx.globalAlpha = 0.16;
    ctx.stroke();
    ctx.globalAlpha = 1;

    const tierGain = (k) => (hot < 0 ? 1 : k === hot ? 1.9 : 0.35);

    // Bonds, batched per tier and per depth half.
    for (const [list, base, width] of [
      [crystal.inPlane, 0.34, 1],
      [crystal.rising, 0.2, 0.8],
    ]) {
      for (let k = 0; k < TIERS; k += 1) {
        for (const front of [false, true]) {
          ctx.beginPath();
          for (const [a, b, tier] of list) {
            if (tier !== k) continue;
            const pa = scratch[a];
            const pb = scratch[b];
            if (pa[3] + pb[3] > 0 !== front) continue;
            ctx.moveTo(pa[0], pa[1]);
            ctx.lineTo(pb[0], pb[1]);
          }
          ctx.strokeStyle = rgba(colors[k], clamp(base * (front ? 1.25 : 0.55) * tierGain(k), 0, 1));
          ctx.lineWidth = width;
          ctx.stroke();
        }
      }
    }

    // Lattice sites.
    for (let i = 0; i < crystal.nodes.length; i += 1) {
      const s = scratch[i];
      const k = crystal.nodes[i].tier;
      const size = (k === TIERS - 1 ? 34 : 15) * s[2] * (hot === k ? 1.35 : 1);
      ctx.globalAlpha = clamp((0.55 + 0.45 * (s[3] + 1.2) / 2.4) * tierGain(k), 0, 1);
      ctx.drawImage(sprites[k], s[0] - size / 2, s[1] - size / 2, size, size);
    }
    ctx.globalAlpha = 1;

    // Pulses climbing the crystal.
    for (const p of pulses) {
      if (dt > 0) {
        p.s += dt * p.v;
        while (p.s >= 1) {
          p.s -= 1;
          p.from = p.to;
          const nexts = crystal.up[p.from];
          if (!nexts.length) Object.assign(p, spawn(rand, crystal, 0));
          else p.to = nexts[Math.floor(rand() * nexts.length)];
        }
      }
      const a = scratch[p.from];
      const b = scratch[p.to];
      const x = a[0] + (b[0] - a[0]) * p.s;
      const y = a[1] + (b[1] - a[1]) * p.s;
      const k = crystal.nodes[p.from].tier;
      const size = 20 * (a[2] + (b[2] - a[2]) * p.s);
      ctx.globalAlpha = 0.9;
      ctx.drawImage(white, x - size / 4, y - size / 4, size / 2, size / 2);
      ctx.drawImage(sprites[k], x - size / 2, y - size / 2, size, size);
      ctx.strokeStyle = rgba(colors[k], 0.55);
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x - (b[0] - a[0]) * 0.35, y - (b[1] - a[1]) * 0.35);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
  }

  const loop = animate(root, draw);
  if (reducedMotion()) loop.kick();

  return {
    setHot(k) {
      hot = k;
      loop.kick();
    },
    destroy() {
      loop.stop();
      view.destroy();
    },
  };
}

function spawn(rand, crystal, phase) {
  // Start somewhere along the climb so the crystal is populated from the first frame.
  let from = crystal.tiers[0][Math.floor(rand() * crystal.tiers[0].length)];
  let to = pick(rand, crystal.up[from]);
  for (let i = 0; i < Math.floor(phase); i += 1) {
    if (!crystal.up[to].length) break;
    from = to;
    to = pick(rand, crystal.up[from]);
  }
  return { from, to, s: phase % 1, v: 0.55 + rand() * 0.7 };
}

const pick = (rand, list) => list[Math.floor(rand() * list.length) % list.length];
