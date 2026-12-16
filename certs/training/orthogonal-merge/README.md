# Orthogonal merge certificates

An orthogonal adapter can preserve every singular value of a weight matrix
and still change the answer when applied in a different order. This repository
checks both claims with exact rational arithmetic. It also certifies polar
Procrustes optima and executes paired rotations with bit-identical Q30 kernels.

All examples use synthetic matrices. `WEIGHTS=0`. There are no checkpoints,
training runs, network calls or third-party Python dependencies.

## Reproduce

Use Python 3.10+, a C11 compiler, Make and `sha256sum` on Linux.

```sh
make verify       # build, reproduce the data byte for byte, replay the proofs
make test         # add unit tests, source mutations and corrupt records
make bench        # time application and fusion
make check        # checksums, all three interpreter modes and scalar-only build
```

For a standard-library-only check, run
`python3 -I -B tools/verify.py --python-only`. To check another file, pass
its path to the same command. `tools/generate.py` compares against the corpus
by default. Passing `--write` replaces it.

From the repository root, this example computes the order defect and
checks a singular polar optimum.

```python
from src.exact import eye, frob2, holonomy, plane, polar

h, gap = holonomy(plane(3, 0, 1, 1), plane(3, 1, 2, 1))
print(frob2(h), gap)  # 6 8/3
s, lower, pivots = polar([[1, -2], [-2, 4]], eye(2))
print(*pivots)        # 1 0
```

## What the certificates prove

### Cayley rotations and adapter order

For rational skew $A$, let $Q(A)=(I-A)(I+A)^{-1}$. If $(I+A)x=0$, taking
the inner product with $x$ gives $x^T x=0$. A singular forward denominator
therefore requires leaving the real skew domain. The boundary records
include a non-skew example, a reflection and a half-turn. The latter two
have eigenvalue $-1$ and lie outside the inverse chart.

The generator uses rational Gauss–Jordan elimination. Replay checks
$Q+QA=I-A$, $Q^TQ=I$, $\det Q=1$ and the squared norm of a test vector.
For rectangular $W$, it checks every entry of $(QW)^T(QW)=W^TW$. The
identical Gram matrices give the same squared singular values, including
multiplicities, without approximating any square roots.

Write $E_{ij}(t)$ for a skew plane with entry $t$ at $(i,j)$ and $-t$ at
$(j,i)$, using zero-based indices. Put $H=Q(A)Q(B)-Q(B)Q(A)$ and
$G=Q((A+B)/2)-Q(A)Q(B)$. The squared norms below use all entries.

| A | B | $\lVert H\rVert_F^2$ | $\lVert G\rVert_F^2$ |
|---|---|---:|---:|
| $E_{01}(1/2)$ | $E_{01}(1/3)$ | 0 | 196/169 |
| $E_{01}(2/3)$ | $E_{01}(-2/3)$ | 0 | 0 |
| $E_{01}(1)$ | $E_{12}(1)$ | 6 | 8/3 |
| $E_{01}(1)+E_{23}(1/3)$ | $E_{12}(1)$ | 168/25 | 3296/1105 |

In a common set of disjoint planes, compose the tangent half-angles
with $(a+b)/(1-ab)$ in each plane. The first row gives parameter 1.
A product $ab=1$ gives a half-turn. Even commuting rotations generally
disagree with the arithmetic mean. In the last two rows the product
itself depends on the order.

### Polar Procrustes

For $M=US$ with $U^TU=I$ and symmetric $S=L\operatorname{diag}(d)L^T$,
replay requires every $d_i\ge 0$. For any real orthogonal $V$, the gap is

$$
\operatorname{tr}(U^TM)-\operatorname{tr}(V^TM)
=\tfrac12\sum_i d_i\lVert(U-V)L_{:,i}\rVert_2^2 \ge 0.
$$

Thus $U$ is a global maximizer over $O(n)$. A singular $S$ permits ties.
The factorization accepts a zero pivot only when its remaining Schur
column vanishes. The C checker independently tests all principal minors.

| $S=U^TM$ | Evidence | Candidate score | Better score |
|---|---|---:|---:|
| `[[2,1],[1,2]]` | pivots 2, 3/2 | 4 | optimal |
| `[[1,-2],[-2,4]]` | pivots 1, 0 | 5 | optimal |
| `[[3,0],[0,-2]]` | $v=(0,1)^T$, $v^TSv=-2$ | 1 | 5 |
| `[[2,1],[0,3]]` | asymmetric | 5 | 187/37 |

For a negative direction, right-multiplying $U$ by the reflection in
$v^\perp$ gains $-2v^TSv/(v^Tv)$. For an asymmetric factor, a rational
plane rotation gives a strict gain. Each obstruction stores the better
matrix so its feasibility and objective can be checked directly.

### Deep compositions

Each experiment repeats $Q(E_{01}(a))$ close to a half-turn. The generator
accumulates integer numerators over a common denominator. Replay raises
the rational matrix by repeated squaring. **All three exact errors are
zero** at every reported depth. The binary64 comparison multiplies from
the identity one step at a time, without reorthogonalization. Here
$x=(3,-4)^T$ and $P$ is the final product.

| a | Steps | $\lVert P^TP-I\rVert_F$ | det P − 1 | ‖Px‖² − 25 |
|---:|---:|---:|---:|---:|
| 64 | 200 | 2.19813e−15 | +1.55431e−15 | +4.26326e−14 |
| 100 | 300 | 2.85757e−14 | −2.02061e−14 | −4.97380e−13 |
| 128 | 500 | 4.08224e−14 | −2.88658e−14 | −7.21201e−13 |

Q30 replay checks all 1,000 fusion steps on each available native path.
Quantization changes the norm. At depth 500 the encoded first column
satisfies $c^2+s^2-2^{60}=-3188481670$. The integer certificate guarantees
reproducible rounding. Exact orthogonality belongs to the rational product.

## Native execution

[The C interface](csrc/blocks.h) operates on separate arrays of block
components. For each pair it computes $(cx-sy,sx+cy)$ in signed 64-bit
arithmetic, divides by $2^{30}$ and rounds once per component to nearest
with ties away from zero. Application saturates to signed 32-bit range.
Fusion takes two Q30 pairs and clamps outputs to $[-2^{30},2^{30}]$.
The Python wrapper preserves an unpaired final coordinate. Fusion requires
matching planes. Intermediate rounding can make two sequential applications
differ from one fused application.

Runtime dispatch selects AVX-512F, AVX2 or scalar in that order when
supported by the build and host. No global ISA flag is needed. The
scalar-only build uses `-DOM_SCALAR_ONLY`. A separate quotient/remainder
verifier checks the native result against the prescribed rounding rule.

One single-thread run on x86-64 used Python 3.14.8, C11 at `-O3` and
32,771 blocks. Entries are medians of seven interleaved samples, each
with one Python pass or 256 native passes. The inputs are prepacked.
Native timings include dispatch and range checks. Conversion and output
verification are outside the timed loop. Peak benchmark RSS was 35.74 MiB.

| Operation | Path | ns/block | vs Python | vs scalar |
|---|---|---:|---:|---:|
| Apply | Python | 1956.31 | 1× | — |
| Apply | Scalar | 3.92 | 499.11× | 1× |
| Apply | AVX2 | 1.22 | 1605.47× | 3.22× |
| Apply | AVX-512F | 0.88 | 2220.12× | 4.45× |
| Fuse | Python | 1794.40 | 1× | — |
| Fuse | Scalar | 4.87 | 368.20× | 1× |
| Fuse | AVX2 | 1.34 | 1342.82× | 3.65× |
| Fuse | AVX-512F | 0.89 | 2027.42× | 5.51× |

These are kernel measurements. Small calls can be dominated by packing
and dispatch. Timings vary with hardware and system load.

## Verification coverage

- [52 records](data/certificates.jsonl) cover 12 group proofs, 6 commuting
  and 6 noncommuting pairs, 6 optima, 6 strict improvements, 3 boundary
  cases, 3 deep products and 10 fixed-point examples.
- 43 unit tests include all 729 symmetric ternary 3×3 matrices. The
  81-dimension grid produced zero differing bits in 648 comparisons of
  application and fusion across scalar, AVX2, AVX-512F and auto dispatch.
  Separate native checks rejected 8,704 single-bit output changes.
- 150/150 executable single-site source mutations were killed. The
  tests rejected 2,609/2,609 distinct record corruptions, including
  2,038 changes to claims, without consulting any checksum.
- `make check` runs single-threaded with `-I -B`, `-I -O -B` and
  `-I -B -W error`. `SHA256SUMS` covers every tracked file except itself.

Records use sorted, compact ASCII JSON with one LF-terminated object per
line. Rational entries are reduced strings with positive denominators.
Binary64 results use hexadecimal strings. The parser caps records at
16 KiB, matrix dimensions at six and block vectors at 256 coordinates.
[The independent C checker](csrc/cert.c) replays group, pair and polar
claims with checked 64-bit fractions. It rejects unrepresentable
intermediates. Python handles arbitrary-precision proofs and the chart
boundaries. The dense routines are intended for small witnesses.

Licensed under [Apache-2.0](LICENSE).
