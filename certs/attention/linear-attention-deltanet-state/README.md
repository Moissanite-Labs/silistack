# DeltaNet state certificates

Exact rational checks for the gated delta rule, parallel WY evaluation and
associative recall. The state is a $d_v\times d_k$ matrix. Each step writes
a prediction error and then reads the updated state.

$$
S_t=\alpha_t S_{t-1}(I-\beta_t k_t k_t^\top)+\beta_t v_t k_t^\top,
\qquad o_t=S_t q_t.
$$

[Derivations and counterexamples](PROOFS.md) cover arbitrary rational inputs
with positive gates. The executable certificates exercise specific instances.

## Run

Use Python 3.10 or newer, Make, `sha256sum`, `cmp` and a C11 compiler with
address and undefined behavior sanitizers. The Python code uses the standard
library. Verification runs offline.

```sh
make check
make bench
```

`make check` sets `OMP_NUM_THREADS=1`, checks [SHA256SUMS](SHA256SUMS),
regenerates both data files under `build/` and compares them byte for byte.
It runs all Python checks under `-I -B`, `-I -O -B` and `-I -B -W error`,
then runs the optimized and sanitized native verifiers. `make regen` replaces
the checked-in data and manifest. `make clean` removes build products.

## What is checked

| Certificate | Coverage | Required result |
| --- | --- | --- |
| Gated WY | 119 tokens, 238 blocks across widths 1, 2, 4, 8, 16 | 3,547 triangular and 11,610 affine coefficient residuals vanish |
| Trace invariance | 4,680 state entries and 1,440 output coordinates | Exact equality and identical canonical bytes across widths |
| Orthogonal memory | 36 streams, 120 overwrites, 2,160 slot checks | Zero delta error, additive overwrite error equal to the old value |
| Capacity | $d+1$ keys for each $d=1,\ldots,8$ | A key dependence maps to a nonzero value combination |
| Spectrum | 56 eigenbases, seven rates per dimension | Correct determinant, projection, reflection and 32-step growth witnesses |
| Rounding | 1,024 reflections in 256 chunks | Zero exact drift and two strictly positive binary32 errors |

With unit gate and zero forcing the homogeneous transition is nonexpansive
exactly when $0\le\beta\|k\|^2\le2$. At the upper boundary, repeated
reflections in the rounding example give a binary32 Gram error of
$3.7894\times10^{-6}$ and a sequential versus WY gap of $6.0528\times10^{-6}$
in Frobenius norm. [drift.py](drift.py) checks both squared norms as dyadic
rationals.

## Certificate files

The producers and verifiers share no implementation code. Each JSON line
is one certificate with reduced rational strings such as `"0"` and `"-2/3"`.

- [produce_wy.py](produce_wy.py) computes triangular factors, scans affine
  chunk maps by doubling and evaluates the masked output matrix.
  [data/wy.jsonl](data/wy.jsonl) stores the initial state, tokens in
  `[key, value, query, beta, alpha]` order, and `T`, `U`, `W`, states and
  outputs for each block. [verify_wy.py](verify_wy.py) checks the system,
  multiplies the full transitions and replays the sequential update.
  Cases include partial final blocks, nonzero initial states, repeated keys,
  signed rates, zero keys and gates above one.
- [produce_algebra.py](produce_algebra.py) uses closed forms for the memory
  states, dependence witnesses and spectra in [data/algebra.jsonl](data/algebra.jsonl).
  [verify_algebra.py](verify_algebra.py) replays both memory rules and
  checks ranks, eigenvectors, determinants and growth by exact arithmetic.

The Python suite injects 531 faults per mode. These include every rational
entry and every field deletion in the dimension-three algebra records,
altered WY factors and traces at all widths, and corrupted drift witnesses.

## Native verifier and benchmark

[native/main.c](native/main.c) generates 2,051 independent cases per width
and compares every backend byte for byte with a separate 64-bit reference.
[native/kernel.h](native/kernel.h) implements scalar, eight-lane AVX2 and
sixteen-lane AVX-512F arithmetic. Runtime CPU feature checks enable supported
paths. Three trailing cases exercise scalar cleanup. Each backend must detect
14 injected faults and pass again after restoration.

The kernel checks scaled spectra and Gram matrices, recall and overwrite of
four orthogonal keys, the full triangular residual and every prefix state
and output of a two-dimensional gated block. [Scaling and bounds](PROOFS.md#native-integer-scaling)
describe the exact integer domain.

`make bench` times that combined kernel at width 16. It reports median CPU
time per batch over seven samples of eight calls after warmup. Speedups use
the scalar kernel with automatic vectorization disabled as baseline.
Generation, reference evaluation, comparison and printing are outside the
timed region. Results depend on the processor and compiler.

[Apache-2.0](LICENSE)
