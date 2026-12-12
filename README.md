# Exact certificates for structured pruning

This suite certifies the smallest reconstruction loss after a pruning mask
forces selected weights to zero. It also implements packed 2:4 integer products.
All inputs are small synthetic examples. `WEIGHTS=0`. No download, training
run or external numerical package is required.

The examples separate two decisions. For a **fixed support**, exact Hessian
compensation gives the unique least-squares solution. **Choosing the support**
can still go wrong. In one four-channel example, greedy removal costs 109/10
while the best pair costs 8.

## Reproduce

Use Python 3.10 or newer, a C11 compiler, Make and `sha256sum` on Linux.
The full check needs address and undefined-behavior sanitizer support.
The Makefile sets `OMP_NUM_THREADS=1`. The kernels are single-threaded.

```sh
make verify       # check the 193 records with Python alone
make check        # checksums, native tests, three Python modes and sanitizers
make bench        # local throughput and ratios for every available path
```

`make test` runs the native and Python suites without sanitizers.
`make adversarial` runs the two fault campaigns alone. The Python modes are
`python3 -I -B`, `python3 -I -O -B` and `python3 -I -B -W error`.
`make regenerate` rewrites [the catalogue](data/certificates.jsonl).
The tests regenerate it in memory and require identical bytes.
After intentional changes, stage the files and use `make sums` to refresh
`SHA256SUMS`, which covers every tracked file except itself.

## What the optimum certifies

Let $X$ contain calibration rows, $H=X^T X$, $w$ be the original row written
as a column and $d=w_{new}-w$. The loss is
$L(d)=\tfrac12\|Xd\|_2^2=\tfrac12 d^T H d$.
[The solver](src/exact.py) factors $H=LDL^T$ over rational numbers and requires
every diagonal pivot of $D$ to be positive.

For a forced zero at $q$, solve $Hz=e_q$. The Optimal Brain Surgeon (OBS)
update and its loss are

$$
d=-w_q z/z_q, \qquad L^*=w_q^2/(2z_q).
$$

For a set $S$ of forced zeros, let $F$ be its complement. The block solve is

$$
d_S=-w_S, \qquad H_{FF}d_F=H_{FS}w_S.
$$

The right side is positive in this sign convention because $d_S=-w_S$.
The correction written as old minus new has the opposite sign. For example,
$H=((2,1),(1,1))$, $w=(2,3)$ and $S=\{0\}$ give $d=(-2,2)$ and loss 2.
Using $d=(-2,-2)$ gives a survivor gradient of $-4$ and loss 10.

The checker evaluates $X^T(Xd)$ directly. Its entries on $F$ must vanish
by the KKT equations. Every feasible change $u$ from this candidate has
$u_S=0$, so the cross term vanishes and

$$
L(d+u)-L(d)=\tfrac12\|Xu\|_2^2 > 0 \quad (u\ne 0).
$$

This proves global optimality on that support, including vectors with extra
zeros. The gap against zeroing without compensation is strict exactly when
the survivor correction is nonzero. **92 of 96** certificates have a positive
gap. Four have equality. For a singleton in the banded example, pruning
index 0 lowers loss from 1/18 to 32/765, a gap of 7/510.

This covers the local quadratic compensation step used in SparseGPT.
The claim concerns a row and its calibration objective. Selecting an optimal
mask by enumeration scales combinatorially. No end-to-end accuracy claim
follows from these certificates.

### Try a different row

```sh
python3 -I -B - <<'PY'
import sys
sys.path.insert(0, "src")
from exact import gram, joint, obs
x = ((1, 0, 0, 0), (0, 2, 2, 0), (0, 0, 1, 0), (0, 0, 0, 1))
w = (3, 4, -4, 5)
h = gram(x)
print(obs(h, w, (0, 1)).loss)  # 109/10
print(joint(h, w, 2).pruned)   # (1, 2)
PY
```

Use integers or `fractions.Fraction` for entries. All indices start at zero.
The Python solver accepts rectangular calibrations of full column rank.

## Two support-selection failures

On the row above, columns 1 and 2 share a component that cancels in the
weighted sum. The singleton costs are $(9/2,32/5,8,25/2)$. Both taking the
two lowest costs and recomputing after the first removal select $(0,1)$.
The six exact refits show why that choice loses.

| Removed pair | (0,1) | (0,2) | (0,3) | (1,2) | (1,3) | (2,3) |
|---|---:|---:|---:|---:|---:|---:|
| Compensated loss | 109/10 | 25/2 | 17 | **8** | 189/10 | 41/2 |

In the outlier example, $w=(1,4,3,2)$ and the squared column norms are
$(10000,1,1,2)$. Squaring the nonnegative Wanda metric gives
$w_j^2 H_{jj}$, which preserves the order exactly. Ties prune the lower
index first. Magnitude discards channel 0 even though it contributes most
of the signal.

| Ranking | Scores | Removed | Zeroing loss | OBS loss |
|---|---|---|---:|---:|
| Squared magnitude | 1, 16, 9, 4 | (0,3) | 5004 | 5002 |
| Squared Wanda | 10000, 16, 9, 8 | (2,3) | 17/2 | **13/2** |

Here Wanda and sequential rescoring both choose the joint optimum.
The [policy checker](src/verify.py) independently measures the distance
from $Xw$ to each surviving column span using the last elimination pivot
of the augmented Gram matrix.

## Singular and rounded Hessians

For $X=((1,0,1),(0,1,1))$, the nonzero vector $(1,1,-1)$ lies in the
nullspace of $H$. Inversion fails. Adding $I/2$ gives positive pivots
$(3/2,3/2,7/6)$. The ridge changes the objective by $\|d\|^2/4$.

[The rounding experiment](src/drift.py) rounds the exact Gram matrix once,
then rounds each unfused Cholesky operation, triangular solve and inverse
column normalization to nearest with ties to even. Integer square roots
and rational midpoint comparisons avoid host floating-point arithmetic.
The two precisions use different calibrations with $p$ significand bits,
$u=2^{1-p}$ and $t=3\cdot 2^{-p/2}$.

$$
X=\begin{pmatrix}3&7/4+2u&0\\0&t&1\\0&0&2\end{pmatrix},
\qquad w=(2,2,1), \qquad q=2.
$$

The first two columns are nearly parallel. The largest eigenvalue of $H$
is at least 9 and the Rayleigh quotient of $(-X_{01}/3,1,0)$ is at most
$t^2$, so $\kappa_2(H)\ge 2^p$. Both rounded matrices remain positive
definite. The second squared Cholesky pivot shrinks from $9u/2$ to $2u$.
The rounded updates still zero the requested weight. Scoring them on the
original calibration reveals a nonzero survivor gradient and a loss increase.

| Precision | Survivor gradient | Exact optimum | Zeroing | Rounded update |
|---|---|---:|---:|---:|
| binary32 | (0, 15/16384) | 2 | 5/2 | 89/32 |
| bfloat16 | (0, 15/64) | 2 | 5/2 | 89/32 |

These are finite arithmetic witnesses for this operation order. The simulator
rejects overflow and collapses signed zero.

## Packed masks and actual storage

[The row codec](src/packing.py) stores $N$ values in increasing index order
and concatenates $N$ base-$M$ index digits, least significant first. The
digits uniquely recover the mask. Placing the values at those indices and
filling the other slots with zeros recovers the masked row. A retained zero
keeps its slot. Packing rejects any nonzero outside the supplied support.

For 2:4, $0\le i<j<4$ gives the nibble `i | (j << 2)`. The six codes are
`4, 8, 9, 12, 13, 14`. All ten other nibbles fail. A pair containing an
out-of-range index must be rejected **before** truncation. Groups start in
the low bits of a byte and each row ends with zero padding.

| Pattern | Valid masks | Index bits/group | Value savings | int8 total savings | int16 total savings |
|---|---:|---:|---:|---:|---:|
| 1:4 | 4 | 2 | 75% | 68.75% | 71.875% |
| 2:4 | 6 | 4 | 50% | 37.5% | 43.75% |
| 4:8 | 70 | 12 | 50% | 31.25% | 40.625% |

Total savings assume byte-aligned metadata with no partial last byte.
For $g$ groups of $b$-bit values and $r$ index bits per group, the exact
packed row costs $gNb+8\lceil gr/8\rceil$ bits versus $gMb$ dense.
These counts exclude container overhead.

## Native checks and timings

[The C11 interface](csrc/nm24.h) multiplies a packed row-major $m\times k$
matrix by a dense $k\times n$ right side. Use `n=1` for a vector. Both
operands use the same signed width. Products widen before addition and
the output is signed int64. Dimensions must be positive and $k$ divisible
by four. The API checks arithmetic bounds and all metadata before writing.
Callers provide full-length buffers with disjoint output.

The default dispatcher uses AVX-512F with AVX2, AVX2 alone or scalar code.
Each path can be requested explicitly. The portable build disables intrinsics.
On a machine with both extensions, 516 native matrices gave **2,064**
comparisons including automatic dispatch, with **zero differing bits**.
Another 304 matrices were compared against Python integer products and
the dense C path. Small cases also use rational dot products.

The separate [C certificate checker](csrc/obs_check.h) clears denominators
at its input boundary. It verifies full rank by determinant expansion,
feasibility, stationarity and scaled energies for all 96 solutions.
It accepts square matrices up to order 8 with bounded integer entries.
The header specifies the bounds. The Python solver and the C verifier
share no arithmetic implementation.

Sample single-thread run on x86-64 with `-std=c11 -O3 -Wall -Wextra -Werror`.
Each cell reports **packed GMAC/s and speedup over the dense C reference**.
A MAC counts one retained multiply-add. The benchmark takes the median
of five CPU-time batches after calibrating to at least 10 ms. It includes
metadata validation and excludes packing.

| Input | m × k × n | Packed scalar | AVX2 | AVX-512F |
|---|---|---:|---:|---:|
| int8 | 256 × 4096 × 1 | 1.45 / 0.51× | 3.33 / 1.16× | 4.65 / 1.63× |
| int16 | 256 × 4096 × 1 | 1.42 / 0.39× | 3.30 / 0.91× | 4.57 / 1.26× |
| int8 | 128 × 1024 × 64 | 1.39 / 0.56× | 8.75 / 3.49× | 16.42 / 6.55× |
| int16 | 128 × 1024 × 64 | 1.23 / 0.49× | 7.88 / 3.13× | 15.40 / 6.12× |

Timing varies with compiler, hardware and shape. The int16 AVX2 vector
case was slower than dense in this run.

## Verification scope

The ordered JSONL catalogue contains 80 masks, 12 illegal pairs, 96 OBS
solutions, two ranking comparisons, one ridge example and two drift traces.
The checker binds each slot to its synthetic inputs. It requires canonical
ASCII JSON with sorted keys, reduced rational strings and a final newline
per record. It replays the rounding simulator and checks the resulting losses
and residuals in calibration space. Run `python3 -I -B src/verify.py FILE`
to verify a copy of this catalogue.

The 40 unit tests include all 4,116 metadata fields across the three
formats. [Mutation testing](tests/mutate.py) compiles one source change at
a time and runs the corresponding original tests. All 160 changes were
detected across the solver, codec and rounding code. [Corruption testing](tests/corrupt.py)
rejects 2,140 distinct modified records, including 96 feasible updates with
consistently forged loss and gap fields. These counts cover the listed
campaigns only.

Licensed under [Apache-2.0](LICENSE).
