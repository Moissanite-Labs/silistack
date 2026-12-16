// SiliStack manifest engine: a browser port of silistack/manifest.py + silistack/planner.py.
// Same deterministic topological order, same dependency closure, same canonical JSON,
// so the plan SHA-256 computed here equals `silistack plan --model <id> --json`.

export const PLAN_SCHEMA = 'silistack.plan.v1';
export const CLONE_PLAN_SCHEMA = 'silistack.clone_plan.v1';
export const MANIFEST_SCHEMA = 'silistack.manifest.v1';

const MANIFEST_SOURCES = [
  'stack_manifest.json', // staged next to index.html by the Pages workflow
  '../stack_manifest.json', // local preview served from the repository root
  'https://raw.githubusercontent.com/Moissanite-Labs/silistack/main/stack_manifest.json',
];

export async function loadManifest() {
  let lastErr = null;
  for (const src of MANIFEST_SOURCES) {
    try {
      const res = await fetch(src, { cache: 'no-cache' });
      if (!res.ok) throw new Error(`${src}: HTTP ${res.status}`);
      const doc = await res.json();
      validateManifest(doc); // fail closed: schema, public-only, 40-hex pins, acyclic graph
      return { doc, source: src };
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error('stack_manifest.json unavailable');
}

const cmpKey = (byId) => (a, b) => {
  const la = byId.get(a).layer_index | 0;
  const lb = byId.get(b).layer_index | 0;
  if (la !== lb) return la - lb;
  return a < b ? -1 : a > b ? 1 : 0;
};

export function topologicalSortRepos(doc) {
  const repos = doc.repositories;
  if (!Array.isArray(repos) || repos.length === 0) throw new Error('ERR_REPOS_EMPTY');
  const byId = new Map();
  for (const entry of repos) {
    if (byId.has(entry.id)) throw new Error(`ERR_DUPLICATE_REPO: ${entry.id}`);
    byId.set(entry.id, entry);
  }
  const indeg = new Map();
  const dependents = new Map();
  for (const id of byId.keys()) {
    indeg.set(id, 0);
    dependents.set(id, []);
  }
  for (const [id, entry] of byId) {
    const seen = new Set();
    for (const dep of entry.depends_on || []) {
      if (dep === id) throw new Error(`ERR_DAG_SELF_LOOP: ${id}`);
      if (!byId.has(dep)) throw new Error(`ERR_DAG_UNKNOWN_DEP: ${id} -> ${dep}`);
      if (seen.has(dep)) throw new Error(`ERR_DUPLICATE_DEP: ${id} -> ${dep}`);
      seen.add(dep);
      indeg.set(id, indeg.get(id) + 1);
      dependents.get(dep).push(id);
    }
  }
  const cmp = cmpKey(byId);
  const ready = [...indeg].filter(([, d]) => d === 0).map(([id]) => id).sort(cmp);
  const ordered = [];
  while (ready.length) {
    const cur = ready.shift();
    ordered.push(byId.get(cur));
    for (const nxt of dependents.get(cur)) {
      indeg.set(nxt, indeg.get(nxt) - 1);
      if (indeg.get(nxt) === 0) ready.push(nxt);
    }
    ready.sort(cmp);
  }
  if (ordered.length !== byId.size) throw new Error('ERR_DAG_CYCLE');
  return ordered;
}

export function resolveModelClosure(doc, modelId) {
  const spec = (doc.models || {})[modelId];
  if (!spec) throw new Error(`ERR_UNKNOWN_MODEL: ${modelId}`);
  const ordered = topologicalSortRepos(doc);
  const byId = new Map(ordered.map((r) => [r.id, r]));
  const needed = new Set();
  const stack = [spec.runtime_repo, ...(spec.companion_repos || [])];
  while (stack.length) {
    const cur = stack.pop();
    if (needed.has(cur)) continue;
    if (!byId.has(cur)) throw new Error(`ERR_MODEL_DEP: ${cur}`);
    needed.add(cur);
    for (const dep of byId.get(cur).depends_on) stack.push(dep);
  }
  return ordered.filter((r) => needed.has(r.id));
}

// The subset of validate_manifest() that guards what this page relies on. Throws `ERR_*` codes
// with the same names the Python validator raises.
export function validateManifest(doc) {
  if (!doc || doc.schema !== MANIFEST_SCHEMA) throw new Error('ERR_MANIFEST_SCHEMA');
  if (doc.organization !== 'Moissanite-Labs') throw new Error('ERR_ORG');
  const ids = new Set();
  for (const r of doc.repositories || []) {
    if (typeof r.id !== 'string' || !/^[a-z0-9][a-z0-9_-]{0,63}$/.test(r.id)) throw new Error(`ERR_REPO_ID: ${r.id}`);
    ids.add(r.id);
    if (!Number.isInteger(r.layer_index) || r.layer_index < 1 || r.layer_index > 8) throw new Error(`ERR_LAYER_INDEX: ${r.id}`);
    if (typeof r.url !== 'string' || !r.url.startsWith('https://github.com/Moissanite-Labs/')) throw new Error(`ERR_REPO_URL: ${r.id}`);
    if (r.is_private !== false) throw new Error(`ERR_PRIVATE_REPO_FORBIDDEN: ${r.id}`);
    if (typeof r.pinned_commit_sha !== 'string' || !/^[0-9a-f]{40}$/.test(r.pinned_commit_sha)) throw new Error(`ERR_PINNED_SHA: ${r.id}`);
  }
  topologicalSortRepos(doc);
  for (const [mid, spec] of Object.entries(doc.models || {})) {
    if (!ids.has(spec.runtime_repo)) throw new Error(`ERR_MODEL_RUNTIME: ${mid}`);
    if (!Array.isArray(spec.layer_stages) || spec.layer_stages.length === 0) throw new Error(`ERR_MODEL_STAGES: ${mid}`);
  }
  return doc;
}

// json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
export function canonicalJson(value) {
  if (value === null) return 'null';
  if (value === true) return 'true';
  if (value === false) return 'false';
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) throw new Error('ERR_NON_FINITE_JSON');
    return Number.isInteger(value) ? String(value) : JSON.stringify(value);
  }
  if (typeof value === 'string') {
    let out = '';
    for (const ch of JSON.stringify(value)) {
      // JSON.stringify leaves DEL and non-ASCII raw; Python escapes everything outside 0x20..0x7e.
      for (let i = 0; i < ch.length; i += 1) {
        const code = ch.charCodeAt(i);
        out += code > 0x7e ? `\\u${code.toString(16).padStart(4, '0')}` : ch[i];
      }
    }
    return out;
  }
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(',')}]`;
  if (typeof value === 'object') {
    const keys = Object.keys(value).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    return `{${keys.map((k) => `${canonicalJson(k)}:${canonicalJson(value[k])}`).join(',')}}`;
  }
  throw new Error('ERR_JSON_TYPE');
}

export async function sha256Hex(text) {
  const bytes = new TextEncoder().encode(text);
  const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

export const manifestSha256 = (doc) => sha256Hex(canonicalJson(doc));

export async function buildModelPlan(doc, modelId) {
  const closure = resolveModelClosure(doc, modelId);
  const spec = doc.models[modelId];
  const plan = {
    schema: PLAN_SCHEMA,
    model: modelId,
    display_name: spec.display_name,
    architecture_family: spec.architecture_family,
    upstream_base_model: spec.upstream_base_model,
    runtime_repo: spec.runtime_repo,
    huggingface_repo: spec.huggingface_repo,
    huggingface_collection: spec.huggingface_collection,
    dag_repo_order: closure.map((r) => r.id),
    steps: closure.map((repo, idx) => ({
      step: idx + 1,
      layer: repo.layer,
      layer_index: repo.layer_index,
      repo_id: repo.id,
      url: repo.url,
      pinned_commit_sha: repo.pinned_commit_sha,
      license: repo.license,
      depends_on: [...repo.depends_on],
      role: repo.role,
    })),
    layer_stages: [...spec.layer_stages],
    verification_contracts: [...(spec.verification_contracts || [])],
  };
  plan.plan_sha256 = await sha256Hex(canonicalJson(plan));
  return plan;
}

export async function buildClonePlan(doc, { modelId = null, targetDir = './silistack-workspace' } = {}) {
  const repos = modelId ? resolveModelClosure(doc, modelId) : topologicalSortRepos(doc);
  const base = targetDir.replace(/\/+$/, '');
  const repositories = repos.map((repo) => {
    const dest = `${base}/${repo.id}`;
    return {
      repo_id: repo.id,
      layer: repo.layer,
      url: repo.url,
      pinned_commit_sha: repo.pinned_commit_sha,
      dest,
      clone_cmd: `git clone ${repo.url}.git ${dest}`,
      checkout_cmd: `git -C ${dest} checkout --detach ${repo.pinned_commit_sha}`,
    };
  });
  const payload = {
    schema: CLONE_PLAN_SCHEMA,
    scope: modelId || 'all',
    target_dir: targetDir,
    repository_count: repositories.length,
    repositories,
  };
  payload.plan_sha256 = await sha256Hex(canonicalJson(payload));
  return payload;
}

export function renderCloneScript(clonePlan) {
  const lines = ['#!/usr/bin/env bash', 'set -euo pipefail', `mkdir -p -- "${clonePlan.target_dir}"`];
  for (const item of clonePlan.repositories) {
    lines.push(`if [ ! -d "${item.dest}/.git" ]; then ${item.clone_cmd}; fi`);
    lines.push(item.checkout_cmd);
  }
  return `${lines.join('\n')}\n`;
}

// Longest-path depth of every repository in the DAG (roots = 0): used to lay the graph out.
export function dagDepths(doc) {
  const ordered = topologicalSortRepos(doc);
  const depth = new Map();
  for (const r of ordered) {
    let d = 0;
    for (const dep of r.depends_on) d = Math.max(d, depth.get(dep) + 1);
    depth.set(r.id, d);
  }
  return depth;
}
