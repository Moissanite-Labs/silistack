# sparse-obs-certs

This repository checks exact quadratic pruning decisions and the integer
matrix-vector product for a packed 2:4 matrix. Given a pruning mask, the
verifiers prove that the compensated weights minimize the specified loss.
For a group of four weights they can also prove which pair to remove.

The [reference corpus](data/certificates.txt) contains 36 synthetic records.
The [Python verifier](python/verify.py) uses integers and `Fraction`. The
[independent C11 verifier](c/verify.c) uses checked `__int128` rationals
and its own SHA-256. They share the file format and no verification code.
All checks use exact arithmetic. The only floating-point example is a
separate [binary64 control](python/binary64_demo.py).

## Reproduce the results

Use Linux, Python 3.10 or newer, GNU Make and GCC with `__int128`, ASan
and UBSan support. There are no Python packages or numerical libraries
to install. The x86 build selects AVX-512F at runtime and falls back to
scalar kernels on other CPUs. The Makefile sets `OMP_NUM_THREADS=1`
and `CUDA_VISIBLE_DEVICES=""`.

```sh
make test
make bench
make demo
sha256sum -c SHA256SUMS
```

`make verify` regenerates the corpus in memory, compares the verified
digests, tests the kernels and checks the arithmetic of the recorded
timings. `make audit` runs the mutation suite. `make test` runs both.
To run just the verifiers or force scalar execution, use the commands below
after `make`.

```sh
python3 -I -B python/verify.py data/certificates.txt
./build/verify data/certificates.txt
./build/verify-san data/certificates.txt --scalar
./build/bench --scalar --check
```

All three verifier commands print the same digest.

```text
1f65fa28a8aceb546217f54803dc5cfc2bdfdc3dc927e3c54f73af7d291afc23
```

See the [format and single-record example](FORMAT.md) to certify a new
instance with `--one`. Fixed-mask OBS supports arbitrary subsets in up to
eight dimensions, including N:M masks. Exhaustive mask search covers a
single 2:4 group and two independent 2:4 groups. The large matrices below
test integer inference separately from the small rational optimizations.

## What proves the minimum

Let $M$ index the pruned coordinates, $K$ the others, $G=H^{-1}$ and
$q(\delta)=\delta^T H\delta/2$. The verifiers check symmetry and reconstruct
$H=LDL^T$ with strictly positive pivots. They verify inverses by multiplication
and compute the Schur complement by two routes.

$$
S=H_{MM}-H_{MK}H_{KK}^{-1}H_{KM}=(G_{MM})^{-1}.
$$

The block Optimal Brain Surgeon (OBS) update must satisfy all three equalities.

$$
\delta^*_M=-w_M,\qquad
\delta^*_K=H_{KK}^{-1}H_{KM}w_M,\qquad
\delta^*=-G_{:,M}S w_M.
$$

The verifiers check $q(\delta^*)=w_M^T S w_M/2$ and the KKT condition
$(H\delta^*)_K=0$. For **every** feasible perturbation $v_M=0$ the linear
cross term therefore vanishes, giving

$$
q(\delta^*+v)=q(\delta^*)+\tfrac12 v_K^T H_{KK}v_K.
$$

The free principal block is positive definite, so any nonzero feasible
change strictly increases the loss. All residuals must vanish exactly.
The C implementation reduces fractions and cancels common factors before
multiplication. It rejects intermediates outside $[-(2^{127}-1),2^{127}-1]$.
A larger exact instance may succeed in Python and exceed the C bound.

### Magnitude and greedy selection

For the single-deletion `MAG` example, $w=(1,2,3,4)$ and

$$
H=\begin{pmatrix}
1000&0&0&0\\
0&1000&999&0\\
0&999&1000&0\\
0&0&0&100
\end{pmatrix}.
$$

Deleting the smallest weight at coordinate 0 costs $500$ even with optimal
compensation. Minimizing $w_i^2/(2G_{ii})$ instead deletes coordinate 1.
The update $(0,-2,999/500,0)$ costs $1999/500$. The ratio is
$250000/1999>125$.

For `GAP`, use the same weights and $H=I+X^T X$ with

$$
X=\begin{pmatrix}4&4&-1&1\\-4&3&-3&-2\end{pmatrix}.
$$

The six jointly compensated losses make the selection error visible
even when the competing masks get the best possible compensation.

| Pruned coordinates | Exact loss | Selection |
| --- | ---: | --- |
| 0, 1 | 2185/82 | Smallest magnitudes |
| 0, 2 | 1209/76 | Greedy OBS |
| 0, 3 | 8677/234 | |
| 1, 2 | **283/36** | **Joint minimum** |
| 1, 3 | 4586/299 | |
| 2, 3 | 30477/1684 | |

Greedy OBS chooses 0 first. Even the cheapest continuation containing 0
costs more than twice the joint optimum. Starting with 1 would allow the
second deletion to reach the optimum at 2.

### Sequential elimination

At each step the SparseGPT-style update uses the **current** weights and
inverse. After deleting $j$, restrict the following quantities to the
remaining indices $R$.

$$
w'=w-G_{:,j}w_j/G_{jj},\qquad
G'_{RR}=\left(G-G_{:,j}G_{j,:}/G_{jj}\right)_{RR}=(H_{RR})^{-1}.
$$

Both verifiers compare the downdate to a fresh exact inverse. For a
fixed optimal mask, forward and reverse deletion orders must each give
the same final update and accumulated loss as joint compensation. The
corpus exercises 46 sequential paths and 100 inverse downdates.

When $H$ is block diagonal, losses add across groups. Both `BLOCK` records
check all 36 global combinations against the two local cost tables.
Solving each group exactly and applying the deletions sequentially gives
zero gap to the global minimum. One example is diagonal. The other contains
the `GAP` block, so block independence alone cannot guarantee that greedy
coordinate selection is optimal within a group.

### Ridge stability and a binary64 failure

The three `RIDGE` records use rank-deficient empirical Gram matrices
$H_0=X^T X$. For example, with rows $(1,2,3,4)$ and $(0,1,1,0)$ the
nonzero vector $(1,1,-1,0)$ is in the nullspace. At zero damping the
inverse needed by OBS is undefined. The records concern deterministic
Gram matrices of the form used in Wishart models. They make no distributional
or sampling claim.

For $H_a=H_0+aI$ and $0<a<b$, let $G_t=H_t^{-1}$. Both shifted matrices
and the following difference have positive exact LDL pivots.

$$
G_a-G_b=(b-a)G_aG_b\succ0.
$$

Differentiating $H_tG_t=I$ gives
$\frac{d}{dt}(G_t)_{ii}=-(G_t^2)_{ii}=-\sum_j(G_t)_{ij}^2<0$.
The verifiers also check the squared-inverse diagonals at both shifts.

In `ILL` the leading block is
$\left(\begin{smallmatrix}191545601&191559441\\191559441&191573282\end{smallmatrix}\right)$.
Its determinant is 1. Exact arithmetic gives the second pivot
$1/191545601$, inverse entry $G_{11}=191545601$ (zero-based), and optimal
pruned pair $(0,2)$. On the measured host, `make demo` gave a negative
Cholesky radicand $-2^{-25}$ and naive inverse entry $-33554432$.
The demonstration runs outside the verifier and cannot influence acceptance.

## Packed 2:4 matrix-vector product

Each group stores two nonzero `int16_t` values and two ordered 2-bit
indices. The [kernel](c/spmv.c) decodes eight groups at a time. It
selects 16 activations from 32 by a two-source permutation, multiplies
sign-extended operands in 32-bit lanes, and widens each product before
adding. This last step matters because two products of `INT16_MIN` by
itself sum to $2^{31}$. For every accepted row, $k\le 2^{31}-1$, so
even the dense sum of absolute products is at most $k\,2^{30}<2^{61}$.
Every partial sum and result fits in signed 64 bits.

The tests cover all 256 metadata bytes for both one and two groups, zero
values, all 16 dense presence masks and five invalid shapes. These 535
boundary checks precede 32 small matrices with scalar tails and extreme
operands, and three square matrices. For each of the 7,264 rows, dense
scalar, sparse scalar, dense AVX-512F and sparse AVX-512F outputs matched
an independent dense `__int128` reference byte for byte. Unpacking also
reconstructed the original matrix exactly. Forced scalar mode ran separately
in both optimized and sanitized builds.

### Single-thread timings

The [raw timings](results/benchmark.txt) came from a Core i9-11900H on
Linux x86-64 using GCC 16.2.1 `-O3`, pinned to logical CPU 2. One untimed
warmup per kernel preceded five interleaved `CLOCK_MONOTONIC` measurements,
rotating the starting method. Each table cell below gives **median ns**
and **effective matrix GB/s**.

| Square size | Dense scalar | Sparse scalar | Dense AVX-512F | Sparse AVX-512F |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 742775 / 2.823 | 450159 / 2.621 | 185001 / 11.336 | 128823 / 9.157 |
| 2048 | 3101888 / 2.704 | 1868188 / 2.526 | 999563 / 8.392 | 612130 / 7.708 |
| 4096 | 12775287 / 2.627 | 7561036 / 2.496 | 4229261 / 7.934 | 2517260 / 7.498 |

Speedup is the baseline median divided by the sparse AVX-512F median.

| Square size | vs sparse scalar | vs dense scalar | vs dense AVX-512F |
| ---: | ---: | ---: | ---: |
| 1024 | 3.494× | 5.766× | 1.436× |
| 2048 | 3.052× | 5.067× | 1.633× |
| 4096 | 3.004× | 5.075× | 1.680× |

Bandwidth counts matrix bytes per nanosecond, including sparse metadata
and excluding input and output vectors. The timed region covers dispatch
and one matrix-vector product on prepared buffers. Packing, allocation,
reference calculation and comparisons happen outside the timer. Inputs
use deterministic synthetic data with seed 2026. Cache state, scheduling
and CPU frequency can affect these measurements. They do not predict
end-to-end model throughput or physical memory traffic.

## Verification and mutation tests

The [recorded run](results/verification.txt) used Python 3.14.8. The four
Python modes used `-I -B`, `-I -O -B`, `-I -B -W error` and
`-I -O -B -W error`. Both the optimized C11 build and the ASan/UBSan
build ran with automatic dispatch and forced scalar execution. Each
output had to equal the SHA-256 of the regenerated bytes. Four additional
valid corpora exercised SHA-256 padding boundaries.

[The mutation suite](tests/mutations.py) detected **105 of 105** defined
mutants. All 77 corrupt inputs were rejected cleanly by Python and both
C builds (231 rejections). It also detected 13 Python source changes,
11 C verifier changes and 4 C kernel changes. Weakened checks must admit
a particular bad input while still passing a positive control, or a
changed identity must produce its expected diagnostic. Crashes, build
failures and sanitizer reports fail the suite. One kernel mutation
requires AVX-512F and is skipped when unavailable. This score applies
only to the listed mutants.

The clean build and test run peaked at 144,004 KiB per process on Linux
(`ru_maxrss`). The benchmark peaked at 85,820 KiB. Both were below
250 MiB. The sanitizer runs reported zero errors.

## Scope and license

`WEIGHTS=0`. All matrices and vectors are generated locally.

**Law-4 novelty tag**

N0 mathematics, N1 engineering candidate for exact OBS/2:4 certification & verified AVX-512F integer 2:4 SpMV kernel.

[Apache-2.0](LICENSE) © 2026 Moissanite-Labs Contributors.
