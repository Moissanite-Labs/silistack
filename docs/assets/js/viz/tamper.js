// Tamper lab: mutate a private copy of stack_manifest.json and watch the same checks the CLI
// runs either reject it or change every digest downstream. Exact: real SHA-256, real validator port.

import { button, controls, el, readouts, statusLine } from '../lib/kit.js';
import { buildModelPlan, manifestSha256, validateManifest } from '../stack.js';

const clone = (x) => JSON.parse(JSON.stringify(x));

const MUTATIONS = [
  {
    id: 'nibble',
    label: 'Flip one hex digit of a pin',
    explain: (d) => `One character of the pinned commit of <b>${d.repositories[0].id}</b> changed. The manifest is still well-formed, so validation passes — but it is now a different stack, and every digest that covers that pin moves.`,
    apply(d) {
      const r = d.repositories[0];
      const c = r.pinned_commit_sha[0];
      r.pinned_commit_sha = (c === 'f' ? '0' : (parseInt(c, 16) + 1).toString(16)) + r.pinned_commit_sha.slice(1);
    },
  },
  {
    id: 'cycle',
    label: 'Add a back-edge',
    explain: (d, a, b) => `<b>${a}</b> now depends on <b>${b}</b>, which already depends on it. Kahn’s algorithm runs out of zero-in-degree nodes before every repository is placed.`,
    apply(d) {
      const first = d.repositories[0];
      const last = d.repositories[d.repositories.length - 1];
      first.depends_on = [...first.depends_on, last.id];
      return [first.id, last.id];
    },
  },
  {
    id: 'dangling',
    label: 'Depend on a ghost',
    explain: (d, a) => `<b>${a}</b> now lists a repository that is not in the manifest. An edge to nowhere is refused before any ordering is attempted.`,
    apply(d) {
      const r = d.repositories[1] || d.repositories[0];
      r.depends_on = [...r.depends_on, 'not-a-real-repo'];
      return [r.id];
    },
  },
  {
    id: 'private',
    label: 'Mark a repo private',
    explain: (d, a) => `<b>${a}</b> is flagged <code>is_private: true</code>. A public manifest that needs a private repository cannot be reproduced by anyone else, so it is rejected.`,
    apply(d) {
      const r = d.repositories[2] || d.repositories[0];
      r.is_private = true;
      return [r.id];
    },
  },
];

function diffHex(base, next) {
  let html = '';
  let changed = 0;
  for (let i = 0; i < next.length; i += 1) {
    if (base[i] !== next[i]) {
      changed += 1;
      html += `<span class="warn">${next[i]}</span>`;
    } else html += next[i];
  }
  return { html, changed };
}

export default function mount(root, { doc }) {
  root.textContent = '';
  const model = Object.keys(doc.models).includes('siligemma') ? 'siligemma' : Object.keys(doc.models)[0];
  const bar = controls(root, true);
  bar.append(el('span', { class: 'viz-label' }, 'Tamper with the manifest'));
  const out = readouts(root, [
    { key: 'verdict', label: 'validate_manifest' },
    { key: 'changed', label: 'manifest digest, hex digits changed' },
    { key: 'plan', label: `plan digest (${model}), hex digits changed` },
  ]);
  const hashBox = el('div', { class: 'viz-status', style: { overflowWrap: 'anywhere' } });
  root.append(hashBox);
  const note = statusLine(root);

  let base = null;
  async function digests(d) {
    return { manifest: await manifestSha256(d), plan: (await buildModelPlan(d, model)).plan_sha256 };
  }

  async function run(mut) {
    if (!base) base = await digests(doc);
    const d = clone(doc);
    let args = [];
    if (mut) args = mut.apply(d) || [];
    for (const b of buttons) b.node.classList.toggle('is-on', b.mut === mut);
    try {
      validateManifest(d);
      const now = await digests(d);
      const m = diffHex(base.manifest, now.manifest);
      const p = diffHex(base.plan, now.plan);
      out.set('verdict', 'PASS', 'ok');
      out.set('changed', mut ? `${m.changed} / 64` : '0 / 64', mut ? 'warn' : '');
      out.set('plan', mut ? `${p.changed} / 64` : '0 / 64', mut && p.changed ? 'warn' : '');
      hashBox.innerHTML = `<span class="acc">manifest sha256</span> ${m.html}<br><span class="acc">plan sha256&nbsp;&nbsp;&nbsp;&nbsp;</span> ${p.html}`;
      note.set(mut ? mut.explain(d, ...args) : 'Untouched manifest. These are the digests <code>silistack doctor --json</code> and <code>silistack plan --json</code> report for this exact file.');
    } catch (err) {
      const code = String(err.message).split(':')[0];
      out.set('verdict', code, 'bad');
      out.set('changed', 'refused', 'bad');
      out.set('plan', 'no plan emitted', 'bad');
      hashBox.innerHTML = `<span class="bad">${code}</span> — the loader stops here. Nothing downstream runs on a manifest it cannot prove sound.`;
      note.set(mut.explain(d, ...args));
    }
  }

  const buttons = MUTATIONS.map((mut) => ({ mut, node: button(bar, { label: mut.label, onClick: () => run(mut) }) }));
  buttons.push({ mut: null, node: button(bar, { label: 'Reset', onClick: () => run(null) }) });
  run(null);
  return { run };
}
