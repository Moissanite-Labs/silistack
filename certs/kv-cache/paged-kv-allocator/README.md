# Paged KV allocator certificates

A block table can move a sequence across physical memory without changing
its attention output. Sharing a page adds another obligation. A write by one
request must preserve every byte visible to the others.

This repository checks both properties with an exact Python oracle, a
transactional block-pool model and independent C11 gather-dot and block-copy
kernels. All inputs are synthetic. The tests use one thread, `WEIGHTS=0` and
the Python standard library.

## Reproduce

Use Linux, Python 3.10 or later, a C11 compiler with address and undefined
behavior sanitizers, Make, Bash and `sha256sum`. Run from the repository root.

```sh
make clean verify
make bench
```

`make verify` checks the manifest, runs the optimized and sanitized native
verifiers, then runs the Python suite in all three modes below. Each invocation
also runs native differential tests, source mutations and corrupt-record checks.

```sh
python3 -I -B tests/run.py
python3 -I -O -B tests/run.py
python3 -I -B -W error tests/run.py
```

Use `make records` for certificate replay alone, `make adversarial` for fault
injection and `make regenerate` to rebuild the data. `make manifest` hashes the
working copies of all tracked files except `SHA256SUMS` itself. Stage new files
before rebuilding it. Verification never updates the reference data.

## What the certificates establish

For each request, `t = bB + o` addresses physical slot `(table[b], o)`.
Distinct in-range pages give a bijection onto that request's live slots.
Different requests may share pages. The verifier checks the inverse and every
key and value row, including rows that contribute zero to an output.

For one query per head, the raw score is `S[t,h] = Q[h] · K[t,h]`. The raw
output is `Y[h,d] = sum_t S[t,h] V[t,h,d]`. Python also compares `Y / √D` as
reduced fractions for square head dimensions 9, 16, 25 and 64. This is
dot-product attention without softmax. The native interface returns the
integer scores and raw outputs and supports other positive dimensions.

| Block size | Requests | Live slots | Tail waste | Upper bound | Contiguous waste | Max residual |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 32 | 212 | 44 | 96 | 172 | 0 |
| 8 | 32 | 436 | 76 | 224 | 332 | 0 |
| 16 | 32 | 884 | 140 | 480 | 652 | 0 |
| 32 | 32 | 1,780 | 268 | 992 | 1,292 | 0 |
| **Total** | **128** | **3,312** | **528** | **1,792** | **2,448** | **0** |

Each contiguous request reserves the longest length in its batch rounded up
to a block. Tail waste counts logical requests separately, before any savings
from sharing. For a request of length `L`, slack is `(-L) mod B`. Thus total
slack is **at most `R(B−1)` and strictly less than `RB`** for `R > 0`.
One-token sequences attain the first bound. With seven such requests, `B=32`
and a fixed reservation of 4,096 slots each, the two wastes are 217 and 28,665.

### Ownership and isolation

[Pool](src/pool.py) retains zero-reference pages until eviction. It indexes
complete token chains in a compressed radix tree and copies a shared partial
page before writing. A second [transition checker](src/traces.py) uses a flat
map, reconstructs reference counts from the tables and compares full physical
images after each step. A token carries one opaque byte in the pool. The
integration tests interpret it as a packed key and value.

| Check | Result |
|---|---:|
| Multi-tenant histories | 8 × 30 transitions |
| Fresh page copies / zero-reference evictions | 24 / 80 |
| Leaks, double releases, reference errors, changed sibling pages | 0 |
| Reachable states in the finite instance | 5,008 |
| Successful steps / unchanged rejections | 24,960 / 19,282 |

[Exhaustive exploration](src/explore.py) closes the entire reachable graph
for two pages, two names, block size four and the one-token alphabet `{1}`.
The [invariant argument](PROOFS.md) describes the transition rules and the
timestamp reduction. Operations are serial. The exploration does not prove
thread safety or correctness of an arbitrary concurrent implementation.

### Four counterexamples

[Executable witnesses](src/witnesses.py) demonstrate what each guard prevents.

| Fault | Observable consequence |
|---|---|
| Append in place with two owners | A shorter view overwrites a live token. The sibling output flips from 6 to −4. |
| Evict a live page | A stale reader sees `1919` instead of `1112` in hexadecimal after reuse. |
| Lose a page or release a reused ID twice | Free plus used becomes 1 or 3 in a two-page pool. |
| Accept an eight-bit tag alone | Two distinct chains with the same final block have tag 132. Exact lookup assigns disjoint tables. |

## Verification results

The [281 JSON Lines records](data/certificates.jsonl) contain 32 attention
batches, four tight bounds, 240 complete post-step snapshots, four witnesses
and one reachability summary. Replay reconstructs each case from its schedule,
checks exact fields and rejects missing, duplicate or extra records.
Across 8,272 scores and 9,856 output components, 5,887 scaled values have
non-unit denominators.

| Suite | Recorded result with all paths available |
|---|---:|
| Python unit and integration tests | 35 passed |
| Native dense cases | 859 |
| Native attention comparisons / block copies | 6,872 / 1,032, zero bit differences |
| Native invalid calls | 23 rejected |
| Python-to-C batch comparisons / live tenant comparisons | 1,536 / 2,272 |
| Source mutations detected | 133 / 133 |
| Distinct corrupt records rejected | 1,840 / 1,840 |

The [Python catalog](tests/mutations.py) changes 47 attention and 64 pool
expressions. The [native catalog](tests/native_mutations.py) selects one
source edit per process, with 12 base edits and five per supported SIMD path.
A clean baseline is mandatory. Compiler failures and crashes fail the run.
[Corruptions](tests/adversarial.py) change well-formed records independently
of those source edits. Passing these finite suites leaves other faults possible.

## Native performance

The [C API](csrc/kv.h) consumes row-major `Q[H,D]` and `K,V[M,B,H,D]`.
It checks the table before writing, accumulates in signed 64 bits and rejects
dimensions that could overflow at the signed input extremes. Callers own the
buffers and must provide their declared capacities. Runtime dispatch selects
scalar, AVX2 or AVX-512F on supported builds. Unavailable paths are skipped
and reported.

| Input | Path | Attention, Gelem/s | Speedup | Copy, GB/s | Speedup |
|---|---|---:|---:|---:|---:|
| int8 | Scalar | 1.198 | 1.00× | 54.797 | 1.00× |
| int8 | AVX2 | 2.898 | 2.42× | 98.418 | 1.80× |
| int8 | AVX-512F | 5.002 | 4.18× | 96.751 | 1.77× |
| int16 | Scalar | 1.382 | 1.00× | 55.171 | 1.00× |
| int16 | AVX2 | 2.130 | 1.54× | 103.066 | 1.87× |
| int16 | AVX-512F | 3.585 | 2.59× | 102.339 | 1.85× |

[One measured run](data/benchmark.txt) used `B=16, M=67, L=1024, H=4, D=128`
and a scrambled table. Rates are medians of seven CPU-time samples after
warm-up. Attention counts `LHD` elements per complete call including validation
and both reductions. Copy counts one hot page once per call. The scalar path
uses ordinary optimized C with compiler vectorization allowed. Results vary
with hardware, compiler, layout and cache residency.

[Apache-2.0](LICENSE)
