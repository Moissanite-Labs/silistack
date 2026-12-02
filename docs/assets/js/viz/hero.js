// Hero: one cloud of points, nine formations. It opens as the stack itself (an eight-tier
// hexagonal crystal: moissanite is silicon carbide) and then folds into the mathematical object
// behind each layer, generated here from its definition:
//   L1 a rank-3 embedding table with two staging banks      L5 a plastic-ratio Kronecker sequence
//   L2 lattice points of D3 inside a ball                      on a sphere, in antithetic pairs
//   L3 the 16 x 16 Sylvester-Hadamard matrix                L6 a fast signal and its zero-order hold
//   L4 Hopf fibres of the 3-sphere                          L7 four flagship layer stacks
//                                                           L8 the dependency graph of the manifest
// Shapes are exact; sizes are chosen to fit the frame. Counts in captions come from the code.

import { LAYER_COLORS, TAU, animate, canvas2d, clamp, el, mulberry32, project, reducedMotion, rgba, rotX, rotY } from '../lib/kit.js';
import { topologicalSortRepos } from '../stack.js';

const N = 1440;
const PLASTIC = 1.324717957244746; // real root of x^3 = x + 1

// ── formation generators: each returns { pts: [[x,y,z]...], tint: [layerIndex...] } of any length ──

function crystal() {
  const A = 0.44;
  const RISE = 0.4;
  const PROFILE = [0.5, 0.9, 1.16, 1.2, 1.16, 0.92, 0.5, 0];
  const nodes = [];
  const tiers = [];
  for (let k = 0; k < 8; k += 1) {
    const ids = [];
    const y = (k - 3.5) * RISE;
    if (PROFILE[k] === 0) {
      ids.push(nodes.length);
      nodes.push([0, y, 0, k]);
    } else {
      const ox = k % 2 ? A / 2 : 0;
      const oz = k % 2 ? A / (2 * Math.sqrt(3)) : 0;
      for (let i = -4; i <= 4; i += 1) {
        for (let j = -4; j <= 4; j += 1) {
          const x = (i + j / 2) * A + ox;
          const z = ((j * Math.sqrt(3)) / 2) * A + oz;
          if (Math.hypot(x, z) <= PROFILE[k] + 1e-6) {
            ids.push(nodes.length);
            nodes.push([x, y, z, k]);
          }
        }
      }
    }
    tiers.push(ids);
  }
  const bonds = [];
  for (let k = 0; k < 8; k += 1) {
    const ids = tiers[k];
    for (let a = 0; a < ids.length; a += 1) {
      for (let b = a + 1; b < ids.length; b += 1) {
        const pa = nodes[ids[a]];
        const pb = nodes[ids[b]];
        if (Math.abs(Math.hypot(pa[0] - pb[0], pa[2] - pb[2]) - A) < 1e-3) bonds.push([ids[a], ids[b]]);
      }
    }
    if (k === 7) continue;
    for (const a of ids) {
      let best = [];
      let bestD = Infinity;
      for (const b of tiers[k + 1]) {
        const d = Math.hypot(nodes[a][0] - nodes[b][0], nodes[a][2] - nodes[b][2]);
        if (d < bestD - 1e-3) {
          bestD = d;
          best = [b];
        } else if (Math.abs(d - bestD) <= 1e-3) best.push(b);
      }
      for (const b of best) bonds.push([a, b]);
    }
  }
  const pts = [];
  const tint = [];
  for (const n of nodes) {
    pts.push([n[0], n[1], n[2]]);
    tint.push(n[3] + 1);
  }
  const per = Math.max(1, Math.floor((N - nodes.length) / bonds.length));
  for (const [a, b] of bonds) {
    for (let s = 1; s <= per; s += 1) {
      const t = s / (per + 1);
      pts.push([0, 1, 2].map((c) => nodes[a][c] + (nodes[b][c] - nodes[a][c]) * t));
      tint.push((t < 0.5 ? nodes[a][3] : nodes[b][3]) + 1);
    }
  }
  return { pts, tint, links: bonds, cam: { tilt: 0.3 } };
}

// L1: tokens x layers x dims as a block of points, plus the two small banks that actually move.
function table() {
  const pts = [];
  const [nx, ny, nz] = [16, 8, 10];
  for (let i = 0; i < nx; i += 1) for (let j = 0; j < ny; j += 1) for (let k = 0; k < nz; k += 1) pts.push([-1.55 + i * 0.13, -0.5 + j * 0.15, -0.6 + k * 0.13]);
  for (let bank = 0; bank < 2; bank += 1) for (let i = 0; i < 8; i += 1) for (let k = 0; k < 10; k += 1) pts.push([0.95 + i * 0.07, -0.42 + bank * 0.78, -0.6 + k * 0.13]);
  return { pts, cam: { tilt: 0.36, swing: 0.7, centre: 0.45 } };
}

// L2: Construction A in three dimensions. D3 = integer points whose coordinate sum is even
// (parities form a codeword of the [3,2,2] even-weight code); the N nearest to the origin.
export function d3Ball(count) {
  const all = [];
  for (let x = -9; x <= 9; x += 1) for (let y = -9; y <= 9; y += 1) for (let z = -9; z <= 9; z += 1) if (((x + y + z) & 1) === 0) all.push([x, y, z, x * x + y * y + z * z]);
  all.sort((a, b) => a[3] - b[3] || a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  return all.slice(0, count);
}
function lattice() {
  const ball = d3Ball(N);
  const r = Math.sqrt(ball[ball.length - 1][3]);
  return { pts: ball.map((p) => [(p[0] / r) * 1.5, (p[1] / r) * 1.5, (p[2] / r) * 1.5]), cam: { tilt: 0.42 } };
}

// L3: Sylvester-Hadamard H16, entry (-1)^popcount(i & j): +1 cells float above the plane, -1 below.
export const sylvester = (i, j) => {
  let v = i & j;
  let p = 0;
  while (v) {
    p ^= v & 1;
    v >>= 1;
  }
  return p ? -1 : 1;
};
function hadamard() {
  const pts = [];
  const tint = [];
  const links = [];
  const s = 0.19;
  for (let i = 0; i < 16; i += 1) {
    for (let j = 0; j < 16; j += 1) {
      const sign = sylvester(i, j);
      const start = pts.length;
      for (const [dx, dz] of [[-1, -1], [1, -1], [1, 1], [-1, 1], [0, 0]]) {
        pts.push([(j - 7.5) * s + dx * 0.05, sign * 0.3, (i - 7.5) * s + dz * 0.05]);
        tint.push(sign > 0 ? 8 : 3);
      }
      for (let c = 0; c < 4; c += 1) links.push([start + c, start + ((c + 1) % 4)]);
    }
  }
  return { pts, tint, links, cam: { tilt: 0.86, swing: 0.5, centre: 0.6 } };
}

// L4: Hopf fibres. The fibre over the base point (theta, phi) of S^2 is
// (cos(theta/2) e^{i psi}, sin(theta/2) e^{i (psi + phi)}); projected stereographically to R^3.
export function hopfPoint(theta, phi, psi) {
  const a = Math.cos(theta / 2);
  const b = Math.sin(theta / 2);
  const q = [a * Math.cos(psi), a * Math.sin(psi), b * Math.cos(psi + phi), b * Math.sin(psi + phi)];
  const k = 1 / (1 - q[3]);
  return [q[0] * k, q[2] * k, q[1] * k];
}
function hopf() {
  // Three nested tori of fibres. With sin(theta/2) = b the torus spans radii sqrt((1-b)/(1+b))..sqrt((1+b)/(1-b)).
  const pts = [];
  const links = [];
  const per = N / 18;
  for (const b of [0.3, 0.5, 0.68]) {
    for (let f = 0; f < 6; f += 1) {
      const start = pts.length;
      for (let s = 0; s < per; s += 1) {
        pts.push(hopfPoint(2 * Math.asin(b), (f / 6) * TAU, (s / per) * TAU));
        links.push([start + s, start + ((s + 1) % per)]);
      }
    }
  }
  const reach = Math.max(...pts.map((p) => Math.hypot(...p)));
  return { pts: pts.map((p) => p.map((c) => (c / reach) * 1.7)), links, cam: { tilt: 0.62 } };
}

// L5: Kronecker sequence u_k = frac(1/2 + k * (1/rho, 1/rho^2)) with rho the plastic ratio,
// mapped area-preservingly to a sphere; every direction is paired with its negation.
export const plasticPoint = (k) => [(0.5 + k / PLASTIC) % 1, (0.5 + k / (PLASTIC * PLASTIC)) % 1];
function probes() {
  const pts = [];
  for (let k = 1; k <= N / 2; k += 1) {
    const [u, v] = plasticPoint(k);
    const y = 1 - 2 * u;
    const r = Math.sqrt(1 - y * y);
    const p = [r * Math.cos(TAU * v) * 1.35, y * 1.35, r * Math.sin(TAU * v) * 1.35];
    pts.push(p, [-p[0], -p[1], -p[2]]);
  }
  return { pts, cam: { tilt: 0.3 } };
}

// L6: a fast signal (front ribbon) and what a sample-and-hold sensor reports of it (back ribbon).
function hold() {
  const pts = [];
  const links = [];
  const cols = N / 8;
  const f = (x) => 0.42 * Math.sin(9 * x) * Math.exp(-0.6 * x * x) + 0.2 * Math.sin(31 * x + 1) * Math.exp(-3 * (x - 0.7) * (x - 0.7));
  for (let r = 0; r < 4; r += 1) {
    for (const front of [true, false]) {
      const start = pts.length;
      for (let i = 0; i < cols; i += 1) {
        const x = -1.6 + (3.2 * i) / (cols - 1);
        const held = f(-1.6 + Math.floor((x + 1.6) / 0.4) * 0.4);
        pts.push(front ? [x * 0.84, f(x) + 0.5, 0.2 + r * 0.08] : [x * 0.84, held - 0.5, -0.2 - r * 0.08]);
        if (i) links.push([start + i - 1, start + i]);
      }
    }
  }
  return { pts, links, cam: { tilt: 0.2, swing: 0.4, centre: 0 } };
}

// L7: four flagships as stacks of rings, one ring per transformer layer.
export const FLAGSHIP_LAYERS = [28, 35, 24, 6];
function towers() {
  const pts = [];
  const links = [];
  const total = FLAGSHIP_LAYERS.reduce((a, b) => a + b, 0);
  const per = Math.floor(N / total);
  const tallest = Math.max(...FLAGSHIP_LAYERS);
  FLAGSHIP_LAYERS.forEach((layers, t) => {
    const cx = (t - 1.5) * 0.8;
    for (let l = 0; l < layers; l += 1) {
      const start = pts.length;
      for (let s = 0; s < per; s += 1) {
        const a = (s / per) * TAU + l * 0.35;
        pts.push([cx + Math.cos(a) * 0.25, -1.15 + (l * 2.3) / (tallest - 1), Math.sin(a) * 0.25]);
        links.push([start + s, start + ((s + 1) % per)]);
      }
    }
  });
  return { pts, links, cam: { tilt: 0.24, swing: 0.45, centre: 0 } };
}

// L8: the manifest's dependency graph. Repositories on a vertical axis in build order; every
// depends_on edge is a half-circle arc, each in its own plane around the axis.
function graph(doc) {
  const repos = topologicalSortRepos(doc);
  const y = new Map(repos.map((r, i) => [r.id, -1.45 + (2.9 * i) / (repos.length - 1)]));
  const edges = repos.flatMap((r) => r.depends_on.map((d) => [d, r.id]));
  const pts = [];
  const tint = [];
  const links = [];
  for (const r of repos) {
    for (let s = 0; s < 14; s += 1) {
      const a = (s / 14) * TAU;
      pts.push([Math.cos(a) * 0.07, y.get(r.id), Math.sin(a) * 0.07]);
      tint.push(r.layer_index);
    }
  }
  const per = Math.floor((N - pts.length) / edges.length);
  edges.forEach(([from, to], e) => {
    const y0 = y.get(from);
    const y1 = y.get(to);
    const rad = Math.abs(y1 - y0) / 2;
    const plane = e * 2.399963; // golden angle
    const layer = repos.find((r) => r.id === from).layer_index;
    for (let s = 1; s <= per; s += 1) {
      const a = (s / (per + 1)) * Math.PI;
      const out = Math.sin(a) * rad * 0.9;
      pts.push([Math.cos(plane) * out, (y0 + y1) / 2 - Math.cos(a) * rad, Math.sin(plane) * out]);
      tint.push(layer);
      if (s > 1) links.push([pts.length - 2, pts.length - 1]);
    }
  });
  return { pts, tint, links, repos: repos.length, edges: edges.length, cam: { tilt: 0.2 } };
}

const CAPTIONS = [
  ['The stack', 'Eight layers as one crystal: tokens at the base, the manifest at the apex.'],
  ['L1 · a rank-3 table', 'Tokens × layers × dimensions stay in host memory; only two small staging banks ever move.'],
  ['L2 · lattice points in a ball', 'D₃: integer points with an even coordinate sum, the 3-D cousin of the 16-D lattice weights are rounded to.'],
  ['L3 · a Hadamard matrix', 'The 16 × 16 Sylvester matrix: +1 lifts a cell, −1 lowers it. The kernels run its butterflies in registers.'],
  ['L4 · the Hopf fibration', 'The 3-sphere of unit quaternions, sliced into linked circles. Rotations live here.'],
  ['L5 · probe directions', 'A plastic-ratio Kronecker sequence on a sphere, every direction paired with its opposite.'],
  ['L6 · signal and hold', 'A fast signal in front; behind it, what a slow, held sensor reports of it.'],
  ['L7 · four flagships', `Layer stacks of ${FLAGSHIP_LAYERS.join(', ')} layers, each built from the stack beneath.`],
  ['L8 · the dependency graph', 'Loading the manifest…'],
];

function sprite(color) {
  const size = 48;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const g = c.getContext('2d');
  const grad = g.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  grad.addColorStop(0, 'rgba(255,255,255,0.95)');
  grad.addColorStop(0.2, rgba(color, 0.85));
  grad.addColorStop(0.55, rgba(color, 0.16));
  grad.addColorStop(1, rgba(color, 0));
  g.fillStyle = grad;
  g.fillRect(0, 0, size, size);
  return c;
}

/** Spread a formation of n <= N points over exactly N particles; links follow their points. */
function fit(form, layer) {
  const n = form.pts.length;
  const pos = new Float32Array(N * 3);
  const tint = new Uint8Array(N);
  for (let i = 0; i < N; i += 1) {
    const j = Math.min(n - 1, Math.floor((i * n) / N));
    pos.set(form.pts[j], i * 3);
    tint[i] = form.tint ? form.tint[j] : layer;
  }
  const first = (j) => Math.min(N - 1, Math.ceil((j * N) / n));
  const links = (form.links || []).map(([a, b]) => [first(a), first(b)]);
  return { pos, tint, links, cam: { tilt: 0.3, swing: 0, centre: 0, ...(form.cam || {}) } };
}

const wrap = (a) => a - TAU * Math.round(a / TAU);

export default function mount(root) {
  const sprites = Array.from({ length: 9 }, (_, k) => sprite(LAYER_COLORS[k] || '#ffffff'));
  const forms = [fit(crystal(), 8), fit(table(), 1), fit(lattice(), 2), fit(hadamard(), 3), fit(hopf(), 4), fit(probes(), 5), fit(hold(), 6), fit(towers(), 7), null];
  const captions = CAPTIONS.map((c) => [...c]);
  const view = canvas2d(root, {
    fill: true,
    label:
      'A cloud of points that morphs between nine shapes: the eight-layer stack as a crystal, then one mathematical object per layer — an embedding table, lattice points in a ball, a Hadamard matrix, the Hopf fibration, quasi-random probe directions, a signal and its sample-and-hold, four model layer stacks, and the dependency graph.',
  });
  const caption = el('p', { class: 'hero-caption' });
  const captionHead = el('b', {});
  const captionBody = el('span', {});
  caption.append(captionHead, captionBody);
  const pause = el('button', { type: 'button', class: 'hero-pause', 'aria-pressed': 'false' }, 'Pause');
  root.append(caption, pause);

  const rand = mulberry32(0x51c0de);
  const cur = new Float32Array(forms[0].pos);
  const rate = Float32Array.from({ length: N }, () => 1.6 + rand() * 3.4);
  const twinkle = Float32Array.from({ length: N }, () => rand() * TAU);
  let active = 0;
  let locked = -1;
  let paused = false;
  let dwell = 0;
  const pointer = { x: 0, y: 0, tx: 0, ty: 0 };
  const listeners = new Set();
  const cam = { spin: 0.5, tilt: 0.3 };
  const proj = new Float32Array(N * 2);

  function show(k) {
    if (!forms[k]) k = 0;
    if (k === active) return;
    active = k;
    dwell = 0;
    captionHead.textContent = `${captions[k][0]} — `;
    captionBody.textContent = captions[k][1];
    if (reducedMotion()) cur.set(forms[k].pos);
    for (const fn of listeners) fn(k);
    loop.kick();
  }
  captionHead.textContent = `${captions[0][0]} — `;
  captionBody.textContent = captions[0][1];

  pause.addEventListener('click', () => {
    paused = !paused;
    pause.setAttribute('aria-pressed', String(paused));
    pause.textContent = paused ? 'Play' : 'Pause';
    loop.kick();
  });
  root.addEventListener('pointermove', (ev) => {
    const r = root.getBoundingClientRect();
    pointer.tx = clamp(((ev.clientX - r.left) / r.width) * 2 - 1, -1, 1);
    pointer.ty = clamp(((ev.clientY - r.top) / r.height) * 2 - 1, -1, 1);
  });
  root.addEventListener('pointerleave', () => {
    pointer.tx = 0;
    pointer.ty = 0;
  });

  function draw(t, dt) {
    const { ctx } = view;
    const w = view.width;
    const h = view.height;
    if (dt > 0 && !paused && locked < 0) {
      dwell += dt;
      if (dwell > (active === 0 ? 4.2 : 5.6)) {
        let next = (active + 1) % forms.length;
        if (!forms[next]) next = 0;
        show(next);
      }
    }
    pointer.x += (pointer.tx - pointer.x) * Math.min(1, dt * 4 + 0.02);
    pointer.y += (pointer.ty - pointer.y) * Math.min(1, dt * 4 + 0.02);
    // Camera: free-spinning for round objects, a gentle swing around a set view for flat ones.
    const want = forms[active].cam;
    const ease = reducedMotion() ? 1 : 1 - Math.exp(-dt * 2.2);
    if (want.swing) cam.spin += wrap(want.centre + want.swing * Math.sin(t * 0.45) - cam.spin) * ease;
    else cam.spin = wrap(cam.spin + dt * 0.17);
    cam.tilt += (want.tilt - cam.tilt) * ease;
    const spin = cam.spin + pointer.x * 0.5;
    const tilt = cam.tilt + pointer.y * 0.14;
    const cx = w * 0.45;
    const cy = h * 0.46;
    const scale = Math.min(w / 3.6, h / 4.0);
    const target = forms[active].pos;
    const tint = forms[active].tint;

    ctx.clearRect(0, 0, w, h);
    ctx.globalCompositeOperation = 'lighter';
    const p = [0, 0, 0];
    let drift = 0;
    for (let i = 0; i < N; i += 1) {
      const o = i * 3;
      if (dt > 0) {
        const kf = 1 - Math.exp(-dt * rate[i]);
        cur[o] += (target[o] - cur[o]) * kf;
        cur[o + 1] += (target[o + 1] - cur[o + 1]) * kf;
        cur[o + 2] += (target[o + 2] - cur[o + 2]) * kf;
      }
      if (i % 24 === 0) drift += Math.abs(target[o] - cur[o]) + Math.abs(target[o + 1] - cur[o + 1]) + Math.abs(target[o + 2] - cur[o + 2]);
      p[0] = cur[o];
      p[1] = cur[o + 1];
      p[2] = cur[o + 2];
      const r = rotX(rotY(p, spin), tilt);
      const s = project(r, cx, cy, scale, 5.4);
      proj[i * 2] = s[0];
      proj[i * 2 + 1] = s[1];
      const depth = clamp((r[2] + 1.7) / 3.4, 0, 1);
      const size = (3.4 + 4.4 * depth + 1.4 * Math.sin(twinkle[i] + t * 1.3)) * s[2];
      ctx.globalAlpha = 0.16 + 0.78 * depth * depth;
      ctx.drawImage(sprites[tint[i]], s[0] - size / 2, s[1] - size / 2, size, size);
    }
    // Structure lines (bonds, fibres, rings, arcs) fade in once the cloud has settled.
    const settled = clamp(1 - drift / (N / 24) / 0.12, 0, 1);
    const links = forms[active].links;
    if (settled > 0.02 && links.length) {
      ctx.lineWidth = 1;
      for (let c = 1; c <= 8; c += 1) {
        let any = false;
        ctx.beginPath();
        for (let k = 0; k < links.length; k += 1) {
          const a = links[k][0];
          if (tint[a] !== c) continue;
          const b = links[k][1];
          ctx.moveTo(proj[a * 2], proj[a * 2 + 1]);
          ctx.lineTo(proj[b * 2], proj[b * 2 + 1]);
          any = true;
        }
        if (!any) continue;
        ctx.globalAlpha = 0.3 * settled;
        ctx.strokeStyle = LAYER_COLORS[c];
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
  }

  const loop = animate(root, draw);
  if (reducedMotion()) loop.kick();

  return {
    /** Lock the hero on formation k (1..8) while a legend entry is hovered or focused; -1 releases. */
    setHot(k) {
      locked = k;
      if (k >= 0) show(k + 1);
      else dwell = 0;
      loop.kick();
    },
    /** Called once the manifest is loaded: builds formation 8 from the real dependency graph. */
    setManifest(doc) {
      try {
        const g = graph(doc);
        forms[8] = fit(g, 8);
        captions[8][1] = `${g.repos} repositories on the axis, ${g.edges} dependency arcs around it: drawn from stack_manifest.json.`;
      } catch (err) {
        forms[8] = null;
      }
    },
    onChange(fn) {
      listeners.add(fn);
    },
    destroy() {
      loop.stop();
      view.destroy();
    },
  };
}
