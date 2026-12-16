// Page runtime: navigation, scroll-spy, reveal, math typesetting, lazy instrument mounting,
// and the manifest-driven parts of the page (stats, repo chips, stack map, flagships).

import { LAYER_COLORS } from './lib/kit.js';
import { loadManifest, manifestSha256, topologicalSortRepos } from './stack.js';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

document.documentElement.classList.remove('no-js');

// ── Navigation ───────────────────────────────────────────────────────────────────────
const toggle = $('.nav-toggle');
const links = $('.nav-links');
if (toggle && links) {
  toggle.addEventListener('click', () => {
    const open = links.classList.toggle('open');
    toggle.setAttribute('aria-expanded', String(open));
  });
  links.addEventListener('click', (ev) => {
    if (ev.target.closest('a')) {
      links.classList.remove('open');
      toggle.setAttribute('aria-expanded', 'false');
    }
  });
  document.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape' && links.classList.contains('open')) {
      links.classList.remove('open');
      toggle.setAttribute('aria-expanded', 'false');
      toggle.focus();
    }
  });
}

// Scroll-spy: mark the nav link and the rail entry of the section under the reading line.
const spyTargets = $$('[data-spy]');
const railLinks = new Map($$('.rail a').map((a) => [a.getAttribute('href').slice(1), a]));
const navLinks = $$('.nav-links a');
const rail = $('.rail');
function spy() {
  const line = window.innerHeight * 0.35;
  let active = null;
  for (const s of spyTargets) {
    if (s.getBoundingClientRect().top <= line) active = s;
  }
  const id = active ? active.id : '';
  const group = active ? active.dataset.spy : '';
  for (const [key, a] of railLinks) a.setAttribute('aria-current', String(key === id));
  for (const a of navLinks) a.setAttribute('aria-current', String(a.dataset.group === group && group !== ''));
  if (rail) {
    const first = $('#layer-1');
    const end = $('#math');
    const on = first && first.getBoundingClientRect().top < window.innerHeight * 0.6 && (!end || end.getBoundingClientRect().top > window.innerHeight * 0.4);
    rail.classList.toggle('on', !!on);
  }
}
let spyQueued = false;
window.addEventListener(
  'scroll',
  () => {
    if (spyQueued) return;
    spyQueued = true;
    requestAnimationFrame(() => {
      spyQueued = false;
      spy();
    });
  },
  { passive: true },
);
window.addEventListener('resize', spy);
spy();

// Reveal on scroll.
const revealer = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (e.isIntersecting) {
        e.target.classList.add('in');
        revealer.unobserve(e.target);
      }
    }
  },
  { rootMargin: '0px 0px -8% 0px', threshold: 0.05 },
);
$$('.reveal').forEach((n) => revealer.observe(n));

// ── Math ─────────────────────────────────────────────────────────────────────────────
// <div class="tex">…LaTeX…</div> is display math, <span class="tex-i">…</span> inline.
function typeset(root = document) {
  if (!window.katex) return;
  for (const node of $$('.tex:not([data-done]), .tex-i:not([data-done])', root)) {
    const src = node.textContent.trim();
    node.dataset.done = '1';
    node.setAttribute('aria-label', src);
    try {
      window.katex.render(src, node, { displayMode: node.classList.contains('tex'), throwOnError: false, strict: 'ignore' });
    } catch (err) {
      node.textContent = src;
    }
  }
}
// KaTeX is fetched without blocking the page; until it arrives the LaTeX source stays readable.
const KATEX = {
  src: 'https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.js',
  integrity: 'sha384-XjKyOOlGwcjNTAIQHIpgOno0Hl1YQqzUOEleOLALmuqehneUG+vnGctmUb0ZY0l8',
};
window.addEventListener('katex-ready', () => typeset());
if (window.katex) typeset();
else {
  const s = document.createElement('script');
  s.src = KATEX.src;
  s.integrity = KATEX.integrity;
  s.crossOrigin = 'anonymous';
  s.addEventListener('load', () => window.dispatchEvent(new Event('katex-ready')));
  document.head.append(s);
}

// ── Instruments: import each visualisation module only when it approaches the viewport ─
const mounted = new WeakSet();
async function mountViz(node, ctx = {}) {
  if (mounted.has(node)) return null;
  mounted.add(node);
  const name = node.dataset.viz;
  try {
    const mod = await import(`./viz/${name}.js`);
    const api = mod.default(node, ctx);
    typeset(node);
    return api;
  } catch (err) {
    console.error(`[silistack] instrument "${name}" failed`, err);
    node.innerHTML = '<p class="viz-status">This instrument could not start in your browser. The explanation beside it stands on its own.</p>';
    return null;
  }
}
const vizWatcher = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (e.isIntersecting) {
        vizWatcher.unobserve(e.target);
        mountViz(e.target);
      }
    }
  },
  { rootMargin: '700px 0px' },
);
$$('[data-viz]:not([data-manifest])').forEach((n) => vizWatcher.observe(n));

// Hero: the point cloud and its legend. Hovering or focusing a legend entry holds that layer's
// formation; the entry of whichever formation is showing is lit.
const heroStage = $('#hero-stage');
const heroReady = heroStage
  ? import('./viz/hero.js')
      .then((mod) => {
        const api = mod.default(heroStage);
        const entries = $$('.hero-legend a');
        api.onChange((k) => entries.forEach((a) => a.classList.toggle('hot', Number(a.dataset.tier) === k)));
        entries.forEach((a) => {
          const k = Number(a.dataset.tier) - 1;
          a.addEventListener('pointerenter', () => api.setHot(k));
          a.addEventListener('focus', () => api.setHot(k));
          a.addEventListener('pointerleave', () => api.setHot(-1));
          a.addEventListener('blur', () => api.setHot(-1));
        });
        return api;
      })
      .catch((err) => {
        console.error('[silistack] hero failed', err);
        return null;
      })
  : Promise.resolve(null);

// ── Manifest-driven content ──────────────────────────────────────────────────────────
function fillManifest(doc, sha) {
  const repos = topologicalSortRepos(doc);
  const byId = new Map(repos.map((r) => [r.id, r]));
  const layerNames = Object.fromEntries((doc.layers || []).map((l) => [l.layer_index, l.name]));
  const set = (key, text) => $$(`[data-m="${key}"]`).forEach((n) => (n.textContent = text));
  set('repo-count', String(repos.length + 1));
  set('component-count', String(repos.length));
  set('layer-count', String((doc.layers || []).length));
  set('model-count', String(Object.keys(doc.models).length));
  set('edge-count', String(repos.reduce((n, r) => n + r.depends_on.length, 0)));
  set('manifest-sha', sha.slice(0, 12));
  set('manifest-sha-full', sha);

  // Repo chips: add licence and the pinned short SHA straight from the manifest.
  for (const chip of $$('[data-repo]')) {
    const r = byId.get(chip.dataset.repo);
    if (!r) continue;
    const meta = chip.querySelector('.meta') || chip.appendChild(Object.assign(document.createElement('span'), { className: 'meta' }));
    const lic = r.license === 'NOASSERTION' ? 'licence pending' : r.license;
    meta.textContent = `${lic} · ${r.pinned_commit_sha.slice(0, 7)}`;
    chip.title = `${r.role}\nPinned commit ${r.pinned_commit_sha}`;
  }
  return { byId, layerNames };
}

async function boot() {
  // Hosts marked data-manifest need the parsed manifest: the stack map, the flagship cards, the tamper lab.
  const hosts = $$('[data-viz][data-manifest]');
  try {
    const { doc } = await loadManifest();
    const sha = await manifestSha256(doc);
    const { layerNames } = fillManifest(doc, sha);
    heroReady.then((hero) => hero && hero.setManifest(doc));
    for (const host of hosts) {
      await mountViz(host, { doc, layerNames, colors: LAYER_COLORS });
      $$('.reveal', host).forEach((n) => revealer.observe(n));
    }
  } catch (err) {
    console.error('[silistack] manifest unavailable', err);
    for (const host of hosts) {
      if (mounted.has(host)) continue;
      host.innerHTML =
        '<p class="viz-status">The live manifest could not be loaded. Read it directly: <a class="link ext" href="https://github.com/Moissanite-Labs/silistack/blob/main/stack_manifest.json" rel="noopener">stack_manifest.json</a></p>';
    }
  }
}
boot();
