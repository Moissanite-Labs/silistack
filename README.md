# ALiBi and sliding-window attention certificates

This repository checks causal bias matrices, attention paths and KV cache sizes with exact arithmetic. It also constructs inputs that expose long-range score reversals, loss of a cached sink and binary32 absorption.

Two limits matter when interpreting the results.

* A window of width $W$ includes the query itself. After $L$ local layers a token can depend on inputs at most $L(W-1)$ positions back. One full causal layer reaches the entire prefix.
* A linear penalty with slope $m>0$ reverses a score advantage $\Delta$ at every integer distance $d>\Delta/m$. With margin 3, a slope of $1/2$ first loses at distance 7. A slope of $1/256$ first loses at 769.

See [Proofs and witnesses](PROOFS.md) for general statements, assumptions and counterexamples. The finite checks exercise those arguments on explicit inputs.

## Reproduce

Run on Linux with Python 3.10 or newer, Make, `sha256sum` and a C11 compiler with function targets and address and undefined-behavior sanitizers. The Python scripts use only the standard library.

```sh
make check
```

The check sets `OMP_NUM_THREADS=1`, regenerates both tables in memory, compares every byte and verifies [SHA256SUMS](SHA256SUMS). It runs both Python verifiers under `-I -B`, `-I -O -B` and `-I -B -W error`, then runs corruption tests, native verification, sanitizer builds and benchmarks. Use `make regenerate` to rewrite the tables and manifest intentionally.

| Check | Coverage |
| --- | --- |
| [Bias](verify_bias.py) | 60 slopes for head counts 4, 8, 16 and 32, 196,860 shifts, 9,180 formal tail identities, 60 crossovers, 28 binary32 witnesses |
| [Windows](verify_window.py) | 544 configurations with $1\le W\le S\le16$ and $1\le L\le4$. All 73,984 ordered pairs checked after local layers, after a global layer and after one further local layer |
| [Perturbations](verify_window.py) | 64 exact sensitivity tests and 16 pinned versus evicted sink examples |
| [Native](native/verify.c) | Every pair for $1\le W\le S\le48$, plus batch lengths 0 through 256. Each available engine checks seven integer fields over 1,415,872 lanes |

## Exact arithmetic

The head index starts at 1. For $m_h=2^{-8h/H}$, 28 of the 60 slopes are dyadic. The other 32 require a radical. The bias verifier encodes each slope exactly as $a t^p$ with $a$ rational, $t=\sqrt[4]{2}$ and $0\le p<4$. It checks the fourth power, adjacent ratios and span.

Even $m=1/2$ gives the irrational weight ratio $2^{-1/2}$. The verifier checks unit-distance series as polynomial identities. It also sums exact rational weights at an explicitly specified stride and on separately scaled logit tables. Only the absorption test uses floating point in the mathematical verification.

[The generator](generate.py) and the two Python verifiers share no implementation. The generator uses exponent decomposition, integer roots and prefix sums. The verifiers use independent equations, explicit cache writes and integer matrix products. Each accepts a replacement JSONL file as its sole optional argument.

* [bias.jsonl](data/bias.jsonl) stores one row per head. A monomial is `["a",p]` with a reduced fraction string. `bias` is the entry at $(16,0)$. `z` and `tail` use 17 stride-spaced distances and a five-entry window. `bits` is the unsigned binary32 encoding. The last four fields are null for irrational slopes.
* [window.jsonl](data/window.jsonl) stores one row per $(S,W,L)$. `slots` lists final physical slot contents. `paths` and `hybrid` are the first columns of the local and global path matrices. `kv` is peak mean tokens per layer. `sink` holds the three denominators in the eviction experiment.

## Native engine

[`evaluate`](native/kernels.h) validates a batch and selects scalar, AVX2 or AVX-512F at runtime. The [kernels](native/kernels.c) compute the biased score, strict loss flag, window mask, cone mask, full edges, local edges and saved edges. Future tokens receive `INT64_MIN` and zero flags. The C verifier constructs its own inputs and reference answers independently of Python.

All fields use signed 64-bit lanes. Positions lie in $[0,S)$, $1\le W\le S\le2^{31}-1$, and the slope numerator and depth lie in $[0,2^{31}-1]$. Score magnitudes are bounded by $2^{61}$. Scores and slopes use one integer scale. The eight dyadic slopes use scale 256. Widening products fit in 64 bits and require no extension beyond AVX-512F for the eight-lane kernel.

`make mutations` exercises every table field, format errors and injected arithmetic faults. The C suite flips every bit of every result field in two lanes per engine and rejects invalid inputs. `make native-mutations` recompiles altered operators in a temporary directory and checks dispatch fallbacks.

`make bench` reports the median of nine samples in rotating engine order. Each sample repeats a kernel 8,192 times on a resident 256-lane batch. Speedups compare against scalar code with automatic vectorization disabled. They measure kernel time only. Verification, allocation and dispatch are outside the timed loop.

[Apache-2.0](LICENSE)
