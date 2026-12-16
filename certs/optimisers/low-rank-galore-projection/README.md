# Exact GaLore projection certificates

This repository checks what gradient low-rank projection preserves, when it saves
optimizer memory, and how a fixed subspace can stop training. It includes 207
deterministic certificates, an independent rational verifier, and a C11 engine
with scalar, AVX2 and AVX-512F kernels.

## Run

Use Linux, Python 3.10 or later, Make, `sha256sum` and a C11 compiler with
function target attributes, address sanitizer and undefined behavior sanitizer.
Python uses only the standard library.

```sh
make check
make bench
make clean
```

`make check` sets `OMP_NUM_THREADS=1`, verifies [SHA256SUMS](SHA256SUMS),
regenerates all seven files in memory and compares their bytes. It runs the
Python checks with `-I -B`, `-I -O -B` and `-I -B -W error`. It also builds and
runs the optimized and sanitized native verifiers. No network access is needed.

`make regenerate` rewrites the data and checksums. [verify.py](verify.py)
pins the manifest digest separately. Review any change to the corpus before
updating that pin.

## Results

| File in [data](data) | Rows | What the verifier checks |
|---|---:|---|
| [projection](data/projection.jsonl) | 72 | Both Pythagorean identities have zero residual, including at full rank. |
| [truncation](data/truncation.jsonl) | 30 | The SVD tail is optimal. Ten competing bases have positive excess and twenty attain equality. |
| [trajectory](data/trajectory.jsonl) | 8 | Each update has rank $r$. Each sum has rank $m>r$. Reversing the 28 updates recovers every preceding state. |
| [memory](data/memory.jsonl) | 74 | Including the cached basis, 40 cases save slots, 6 break even and 28 cost more. |
| [moments](data/moments.jsonl) | 12 | All 48 first-moment prefixes commute. Each last gradient lies in the subspace and gives a nonzero square defect. |
| [stagnation](data/stagnation.jsonl) | 8 | A frozen projector stalls at positive loss. A suitable refresh removes the residual. Stale coordinates introduce a nonzero error. |
| [drift](data/drift.jsonl) | 3 | Direct rounding and one-pass Gram–Schmidt inflate squared energy from exactly 900 to as much as 998.019775390625. |

A rotation within the leading span preserves the residual. A tie at the cutoff
can also let another span attain the same minimum. [The proofs](PROOFS.md)
give the strictness criterion, the rank budget for a switched trajectory and
the conditions for one-step recovery.

## How to inspect a certificate

Each JSON line is a complete example. Matrices are row-major. The six exact
families use integer dimensions and canonical fraction strings such as
`"0"` and `"-4/5"`. The drift traces store integer inputs and hexadecimal
binary32 words.

[corpus.py](corpus.py) constructs orthogonal frames, weighted sums of outer
products and closed-form moment histories. [exact.py](exact.py) checks matrix
products, elimination pivots and stepwise recurrences independently.
[generate_drift.py](generate_drift.py) rounds with binary packing.
[drift.py](drift.py) replays operations by comparing rational numbers with
rounding midpoints. The checkers import neither generator.

[mutations.py](mutations.py) changes values in every record, removes fields,
introduces algebraic errors and corrupts files. It tests the equations
directly so a checksum failure cannot mask a missed mathematical error.

## Native verification and timing

[The engine](native/verify.c) generates 4,099 bounded integer cases. It
compares 148 result words per case with a separate scalar reference, tests
seven tail lengths and injects corruptions. [The kernels](native/kernels.h)
process independent cases in lanes. Runtime CPU detection selects available
backends. Scalar code handles incomplete vectors. [replay.py](replay.py)
checks 16 native records in normalized rational coordinates.

`make bench` reports median CPU nanoseconds per case and speedup against the
scalar kernel with automatic vectorization disabled. Each of seven rounds
runs 1,024 passes over 128 resident cases. The order rotates between rounds.
Projection includes reconstruction and energy checks. The state kernel
includes slot counts, three EMA steps and the square defect. Timings exclude
data generation, reference verification, basis selection and training.

Licensed under [Apache-2.0](LICENSE).
