// Shared kit for every SiliStack visualisation module.
// No dependencies. Everything here is deterministic: random numbers come from a seeded PRNG.

export const TAU = Math.PI * 2;
export const PHI = (1 + Math.sqrt(5)) / 2;

export const LAYER_COLORS = {
  1: '#a78bfa',
  2: '#60a5fa',
  3: '#22d3ee',
  4: '#34d399',
  5: '#facc15',
  6: '#fb923c',
  7: '#fb7185',
  8: '#f1f5ff',
};

export const INK = { hi: '#e9eef8', mid: '#b3bdd1', lo: '#8491aa', line: 'rgba(148,163,184,0.18)', bg: '#04060d', good: '#34d399', warn: '#fbbf24', bad: '#fb7185' };

export const clamp = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);
export const lerp = (a, b, t) => a + (b - a) * t;
export const smooth = (t) => t * t * (3 - 2 * t);

/** Deterministic 32-bit PRNG. Returns a function producing floats in [0, 1). */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal sampler (Box-Muller) on top of a uniform PRNG. */
export function gaussian(rand) {
  let spare = null;
  return () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    let u = 0;
    while (u <= 1e-12) u = rand();
    const r = Math.sqrt(-2 * Math.log(u));
    const th = TAU * rand();
    spare = r * Math.sin(th);
    return r * Math.cos(th);
  };
}

/** `#rrggbb` + alpha -> `rgba(...)`. */
export function rgba(hex, alpha = 1) {
  const h = hex.replace('#', '');
  const n = parseInt(h.length === 3 ? h.replace(/./g, '$&$&') : h, 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`;
}

/** Linear blend of two `#rrggbb` colours, returned as `rgb(...)`. */
export function mixHex(a, b, t) {
  const pa = parseInt(a.slice(1), 16);
  const pb = parseInt(b.slice(1), 16);
  const ch = (s) => Math.round(lerp((pa >> s) & 255, (pb >> s) & 255, t));
  return `rgb(${ch(16)},${ch(8)},${ch(0)})`;
}

/** Resolve the accent colour a module should use (the layer colour set in CSS). */
export function accentOf(node, fallback = '#22d3ee') {
  const v = getComputedStyle(node).getPropertyValue('--accent').trim();
  if (/^#[0-9a-f]{6}$/i.test(v)) return v;
  if (/^#[0-9a-f]{3}$/i.test(v)) return `#${v.slice(1).replace(/./g, '$&$&')}`;
  return fallback;
}

const motionQuery = typeof matchMedia === 'function' ? matchMedia('(prefers-reduced-motion: reduce)') : null;
export const reducedMotion = () => !!(motionQuery && motionQuery.matches);

/** Tiny hyperscript: el('div', {class:'x', onclick}, child, 'text'). */
export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') node.className = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(node.style, v);
    else if (k === 'html') node.innerHTML = v;
    else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? '' : String(v));
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    node.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return node;
}

/**
 * Create a DPR-aware 2D canvas inside `parent`.
 * `aspect` is height / width. The canvas re-sizes with its container and calls `onResize`.
 * Read the current CSS-pixel size from the returned object's `width` / `height`.
 * Draw in CSS pixels: the context is pre-scaled.
 */
export function canvas2d(parent, { aspect = 0.6, minHeight = 200, maxHeight = 560, label = '', className = '', fill = false } = {}) {
  const canvas = el('canvas', { class: className, role: 'img', 'aria-label': label });
  parent.append(canvas);
  const ctx = canvas.getContext('2d');
  const state = { canvas, ctx, width: 0, height: 0, dpr: 1, onResize: null };
  const fit = () => {
    const w = Math.max(1, Math.floor(canvas.clientWidth || parent.clientWidth || 300));
    // fill: the canvas is stretched over its parent by CSS; otherwise height follows `aspect`.
    const h = fill ? Math.max(1, Math.floor(parent.clientHeight)) : Math.round(clamp(w * aspect, minHeight, maxHeight));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (w === state.width && h === state.height && dpr === state.dpr) return;
    state.width = w;
    state.height = h;
    state.dpr = dpr;
    if (!fill) canvas.style.height = `${h}px`;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (state.onResize) state.onResize(state);
  };
  const ro = new ResizeObserver(fit);
  ro.observe(parent);
  fit();
  state.destroy = () => ro.disconnect();
  state.fit = fit;
  return state;
}

/**
 * Run `frame(timeSeconds, dtSeconds)` on requestAnimationFrame, but only while `root` is on
 * screen and the tab is visible. With prefers-reduced-motion the loop never free-runs:
 * `frame` is called once, and again whenever `kick()` is called (after user input).
 * Returns { kick, stop, running }.
 */
export function animate(root, frame) {
  let visible = false;
  let raf = 0;
  let last = 0;
  let clock = 0;
  let stopped = false;
  let inFrame = false;
  const tick = (now) => {
    raf = 0;
    if (stopped) return;
    const dt = last ? Math.min(0.05, (now - last) / 1000) : 0;
    last = now;
    clock += dt;
    inFrame = true;
    try {
      frame(clock, dt);
    } finally {
      inFrame = false;
    }
    if (!raf && visible && !document.hidden && !reducedMotion()) raf = requestAnimationFrame(tick);
  };
  // A kick from inside the frame callback (state changed while drawing) is already covered by the
  // frame being drawn; scheduling there would start a second requestAnimationFrame chain.
  const kick = () => {
    if (stopped || inFrame) return;
    if (!raf) {
      last = 0;
      raf = requestAnimationFrame(tick);
    }
  };
  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) visible = e.isIntersecting;
      if (visible) kick();
    },
    { rootMargin: '120px' },
  );
  io.observe(root);
  const onVis = () => {
    if (!document.hidden && visible) kick();
  };
  document.addEventListener('visibilitychange', onVis);
  if (motionQuery && motionQuery.addEventListener) motionQuery.addEventListener('change', kick);
  return {
    kick,
    stop() {
      stopped = true;
      io.disconnect();
      document.removeEventListener('visibilitychange', onVis);
      if (raf) cancelAnimationFrame(raf);
    },
    get running() {
      return visible && !document.hidden && !reducedMotion();
    },
  };
}

/** Segmented control. options: [{value, label}] */
export function segmented(parent, { label, options, value, onChange }) {
  const group = el('div', { class: 'seg', role: 'group', 'aria-label': label });
  const buttons = options.map((opt) => {
    const b = el('button', { type: 'button', 'aria-pressed': String(opt.value === value) }, opt.label);
    b.addEventListener('click', () => api.set(opt.value, true));
    group.append(b);
    return b;
  });
  const api = {
    node: group,
    value,
    set(v, notify = false) {
      api.value = v;
      options.forEach((opt, i) => buttons[i].setAttribute('aria-pressed', String(opt.value === v)));
      if (notify && onChange) onChange(v);
    },
  };
  parent.append(group);
  return api;
}

/** Range slider with live output. */
export function slider(parent, { label, min, max, step = 1, value, format = (v) => String(v), onChange }) {
  const input = el('input', { type: 'range', min, max, step, value, 'aria-label': label });
  const out = el('output', {}, format(value));
  const wrap = el('label', { class: 'slider' }, el('span', {}, label), input, out);
  input.addEventListener('input', () => {
    const v = parseFloat(input.value);
    out.textContent = format(v);
    if (onChange) onChange(v);
  });
  parent.append(wrap);
  return {
    node: wrap,
    input,
    get value() {
      return parseFloat(input.value);
    },
    set(v) {
      input.value = v;
      out.textContent = format(parseFloat(input.value));
    },
  };
}

export function button(parent, { label, onClick, primary = false, title = null }) {
  const b = el('button', { type: 'button', class: `btn btn-sm${primary ? ' is-on' : ''}`, title }, label);
  b.addEventListener('click', onClick);
  parent.append(b);
  return b;
}

/** Grid of labelled numeric readouts. items: [{key, label}] -> { set(key, text, cls) } */
export function readouts(parent, items) {
  const grid = el('div', { class: 'readouts' });
  const map = new Map();
  for (const it of items) {
    const v = el('div', { class: 'readout-v' }, '—');
    grid.append(el('div', { class: 'readout' }, el('div', { class: 'readout-k' }, it.label), v));
    map.set(it.key, v);
  }
  parent.append(grid);
  return {
    node: grid,
    set(key, text, cls = '') {
      const v = map.get(key);
      if (!v) return;
      if (v.textContent !== text) v.textContent = text;
      v.className = `readout-v${cls ? ` ${cls}` : ''}`;
    },
  };
}

/** One-line status area announced politely to assistive tech. */
export function statusLine(parent) {
  const node = el('div', { class: 'viz-status', role: 'status', 'aria-live': 'polite' });
  parent.append(node);
  let lastHtml = '';
  return {
    node,
    set(html) {
      if (html !== lastHtml) {
        lastHtml = html;
        node.innerHTML = html;
      }
    },
  };
}

export function controls(parent, top = false) {
  const node = el('div', { class: `viz-controls${top ? ' top' : ''}` });
  parent.append(node);
  return node;
}

export function stage(parent) {
  const node = el('div', { class: 'viz-stage' });
  parent.append(node);
  return node;
}

/** Render LaTeX into `node` once KaTeX (loaded with `defer`) is available. */
export function tex(node, latex, displayMode = false) {
  const run = () => {
    try {
      window.katex.render(latex, node, { displayMode, throwOnError: false, strict: 'ignore' });
    } catch (err) {
      node.textContent = latex;
    }
  };
  if (window.katex) run();
  else {
    node.textContent = latex;
    window.addEventListener('katex-ready', run, { once: true });
  }
}

// ── 3D helpers for hand-projected scenes ─────────────────────────────────────────────

export function rotY([x, y, z], a) {
  const c = Math.cos(a);
  const s = Math.sin(a);
  return [c * x + s * z, y, -s * x + c * z];
}

export function rotX([x, y, z], a) {
  const c = Math.cos(a);
  const s = Math.sin(a);
  return [x, c * y - s * z, s * y + c * z];
}

/** Perspective projection. Returns [screenX, screenY, depthScale]. */
export function project([x, y, z], cx, cy, scale, camera = 4.2) {
  const k = camera / (camera - z);
  return [cx + x * scale * k, cy - y * scale * k, k];
}

// ── Quaternions (w, x, y, z), used by the SU(2) instruments ──────────────────────────

export const qmul = (a, b) => [
  a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
  a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
  a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
  a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
];

export const qnorm = (q) => Math.hypot(q[0], q[1], q[2], q[3]);

export const qunit = (q) => {
  const n = qnorm(q) || 1;
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
};

/** Format helpers. */
export const fmt = (x, digits = 3) => (Number.isFinite(x) ? x.toFixed(digits) : '—');
export const sci = (x, digits = 2) => (x === 0 ? '0' : Number.isFinite(x) ? x.toExponential(digits).replace('e', '·10^').replace('^+', '^') : '—');
export const hex = (n, width = 4) => `0x${(n >>> 0).toString(16).toUpperCase().padStart(width, '0')}`;
export const bits = (n, width) => (n >>> 0).toString(2).padStart(width, '0');
