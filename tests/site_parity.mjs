// Parity check for the Pages site: the browser planner in docs/assets/js/stack.js must
// reproduce, byte for byte, the digests and scripts that the Python CLI emits.
//
//   node tests/site_parity.mjs
//
// Pure Node standard library (>= 18). Exits non-zero on the first mismatch.

import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const stack = await import(pathToFileURL(join(root, 'docs', 'assets', 'js', 'stack.js')).href);
const doc = JSON.parse(readFileSync(join(root, 'stack_manifest.json'), 'utf8'));

const cli = (...args) =>
  execFileSync(process.env.PYTHON || 'python3', ['-I', '-B', join('silistack', 'cli.py'), ...args], {
    cwd: root,
    encoding: 'utf8',
    env: { ...process.env, CUDA_VISIBLE_DEVICES: '', PYTHONDONTWRITEBYTECODE: '1' },
  });

let checks = 0;
const same = (label, actual, expected) => {
  checks += 1;
  if (actual !== expected) {
    console.error(`MISMATCH ${label}\n  browser: ${actual}\n  cli:     ${expected}`);
    process.exit(1);
  }
};
const refuses = (label, mutate, code) => {
  checks += 1;
  const copy = JSON.parse(JSON.stringify(doc));
  mutate(copy);
  try {
    stack.validateManifest(copy);
  } catch (err) {
    if (String(err.message).startsWith(code)) return;
    console.error(`WRONG ERROR ${label}: expected ${code}, got ${err.message}`);
    process.exit(1);
  }
  console.error(`NOT REFUSED ${label}: expected ${code}`);
  process.exit(1);
};

stack.validateManifest(doc);
const doctor = JSON.parse(cli('doctor', '--json'));
same('manifest sha256', await stack.manifestSha256(doc), doctor.manifest_sha256);
same('topological order', stack.topologicalSortRepos(doc).map((r) => r.id).join(','), doctor.topological_order.join(','));

for (const model of Object.keys(doc.models)) {
  const expected = JSON.parse(cli('plan', '--model', model, '--json'));
  const plan = await stack.buildModelPlan(doc, model);
  same(`plan sha256 ${model}`, plan.plan_sha256, expected.plan_sha256);
  same(`closure ${model}`, plan.dag_repo_order.join(','), doctor.model_closures[model].join(','));
  const clone = await stack.buildClonePlan(doc, { modelId: model });
  same(`clone-plan sha256 ${model}`, clone.plan_sha256, JSON.parse(cli('clone-plan', '--model', model, '--json')).plan_sha256);
  same(`clone script ${model}`, stack.renderCloneScript(clone), cli('clone-plan', '--model', model, '--shell'));
}
const all = await stack.buildClonePlan(doc);
same('clone-plan sha256 all', all.plan_sha256, JSON.parse(cli('clone-plan', '--json')).plan_sha256);
same('clone script all', stack.renderCloneScript(all), cli('clone-plan', '--shell'));

// Canonical encoding must match json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=True).
same('canonical json', stack.canonicalJson({ b: [1, true, null, 'é\u007f"\\\n😀'], a: { z: 0, y: -1.5 } }), '{"a":{"y":-1.5,"z":0},"b":[1,true,null,"\\u00e9\\u007f\\"\\\\\\n\\ud83d\\ude00"]}');

// Negative controls: the browser validator fails closed with the CLI's error codes.
refuses('cycle', (d) => d.repositories[0].depends_on.push(d.repositories[d.repositories.length - 1].id), 'ERR_DAG_CYCLE');
refuses('self loop', (d) => d.repositories[0].depends_on.push(d.repositories[0].id), 'ERR_DAG_SELF_LOOP');
refuses('dangling edge', (d) => d.repositories[0].depends_on.push('missing'), 'ERR_DAG_UNKNOWN_DEP');
refuses('private repo', (d) => (d.repositories[0].is_private = true), 'ERR_PRIVATE_REPO_FORBIDDEN');
refuses('short sha', (d) => (d.repositories[0].pinned_commit_sha = 'abc123'), 'ERR_PINNED_SHA');
refuses('schema', (d) => (d.schema = 'other'), 'ERR_MANIFEST_SCHEMA');

console.log(`SITE_PARITY_PASS=1 checks=${checks}`);
