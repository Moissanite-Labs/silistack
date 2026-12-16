# LoRA rank certificates

Verify a low-rank update over the rationals, then compare single-vector inference
across scalar C11, AVX2 and AVX-512F. All examples are synthetic. `WEIGHTS=0`.
The Python code uses only the standard library.

Two small examples explain why the evaluation path matters. Averaging adapter
factors can change the update even when the two adapters occupy orthogonal
subspaces. Rounding a merged matrix can erase every update entry even when the
adapter itself is exactly representable.

## Run

Use Python 3.10 or newer, a C11 compiler, make and the standard Linux checksum
utilities. The default build uses `-O3 -std=c11 -Wall -Wextra -Werror` and disables
automatic vectorization so that the scalar baseline stays scalar.

```sh
make verify     # Check the rational corpus and expected failures without compiling C
make check      # Verify checksums, build and run all three isolated Python modes
make bench      # Time both inference paths, including the Python baselines
```

`make check` sets `OMP_NUM_THREADS=1` and runs verification, benchmark preflight
and the test suite with `-I -B`, `-I -O -B` and `-I -B -W error`. All computations
are single-threaded. To exercise the portable build, run
`make clean && make CPPFLAGS=-DLORA_NO_SIMD check`. Clean again before switching
back to runtime dispatch.

## Exact results

[The corpus](data/certificates.jsonl) contains 33 valid records. Each row below
gives a result from that family. Squared norms keep the arithmetic rational even
when the norm itself is irrational.

| Family | Records | Example |
|---|---:|---|
| LoRA | 13 | Rank 1, pivot minor 3, squared Frobenius norm 50, zero forward residual |
| Two-adapter mean | 6 | Squared averaging defect 5/2, block residual 0 |
| rsLoRA | 3 | For α = 1, the variance multiplier stays at 1 across five ranks |
| PiSSA | 7 | Spectrum (5, 3, 1), rank 1, squared energy 35 = 25 + 10 |
| DoRA | 2 | Column lengths (5, 13, 17) become (2, 3/2, 7), all cosines 1 |
| Absorption | 2 | Both formats yield [0, 0] after merging and [2, −2] when separate |

### Rank and crossover

For a base matrix $W$ of shape $m \times n$, let $A$ have $r$ rows and $B$ have
$r$ columns. The verifier forms $D=BA$, evaluates $(W+D)x$ and $Wx+B(Ax)$
separately and checks the residual entry by entry. It computes the reduced row
echelon form of $D$ and a pivot minor of the same rank. Fraction-free Bareiss
elimination checks the minor after clearing row denominators. Rank zero uses
the empty determinant 1.

The two factors take $r(m+n)$ parameters and that many multiply-accumulates
per adapter matvec. A dense **update** takes $mn$ of each. Strict savings end
at $\lfloor(mn-1)/(m+n)\rfloor$. For a 4 × 6 update, rank 2 costs 20 versus
24, while rank 3 costs 30. For 4 × 4, rank 2 ties at 16. This comparison
excludes the common base. A premerged matrix needs only one dense matvec.

### Why factor averaging fails

The error relative to the mean of the two updates is

$$
\frac{B_1+B_2}{2}\frac{A_1+A_2}{2}
-\frac{B_1A_1+B_2A_2}{2}
=-\tfrac14(B_1-B_2)(A_1-A_2).
$$

One record gives the defect $\left(\begin{smallmatrix}1&1\\-1/2&-1/2\end{smallmatrix}\right)$.
Concatenating $[B_1\ B_2]/2$ horizontally and stacking the two $A$ factors
vertically gives the exact mean without mixed products. A shared factor also
makes the averaging defect vanish.

When $B_1^T B_2=0$ and $A_1 A_2^T=0$, the updates have zero Frobenius inner
product and their energies add. In the coordinate-axis example, the exact
mean is $I/2$ but factor averaging gives a matrix filled with $1/4$.
Orthogonality alone therefore leaves a squared averaging defect of $1/4$.

### Scaling, initialization and direction

For a sum of $r$ uncorrelated terms of equal variance, scaling by $s$ multiplies
the single-term variance by $rs^2$. These are exact multipliers for $\alpha=1$.

| $r$ | 1 | 4 | 16 | 64 | 256 |
|---|---:|---:|---:|---:|---:|
| $s=\alpha/\sqrt r$ | 1 | 1 | 1 | 1 | 1 |
| $s=\alpha/r$ | 1 | 1/4 | 1/16 | 1/64 | 1/256 |

The corpus also uses $\alpha=3/2$ and $8$. Square ranks allow rational scales.
The identities make no prediction about correlations or training outcomes.

**PiSSA.** The verifier checks a supplied rational thin SVD, including both
orthonormality identities, reconstruction and descending nonnegative singular
values. It sets $B_0=U_k\Sigma_k$ and $A_0=V_k^T$. The remaining matrix $R$
is orthogonal to $B_0A_0$ in the Frobenius inner product. The initial forward
perturbation vanishes.

For the Eckart–Young bound, project onto the column space of any candidate
of rank at most $k$. Its projector $P$ captures energy
$\sum_i \sigma_i^2 \lVert P u_i\rVert^2$. Each coefficient lies in $[0,1]$ and
their sum is at most $k$. The maximum is bounded by the first $k$ squared
singular values. Projection minimizes error within that space, so the tail
sum is a lower bound on every candidate's squared error. The verifier checks
that $\lVert R\rVert_F^2$ attains it. Computing an SVD from arbitrary input
is outside scope.

**DoRA.** For each nonzero column $v_j$ of $W+BA$, the verifier requires a
rational length and a positive target magnitude $m_j$. It checks unit length,
the normalized direction, squared output length $m_j^2$ and cosine 1 with
$v_j$. The direction check rejects a sign flip even if the magnitude is right.

### Absorption at merge time

Both examples use $W=((h,h),(-h,-h))$, $B=(1,-1)^T$, $A=(1,-1)$ and
$x=(1,-1)^T$. With $h=1024$ for bf16 or $8192$ for fp16, all four changes
of ±1 round away. The base dot products cancel. The merged path loses 100%
of the update, while the separate path preserves 100% even with each product
and addition rounded in the target format.

This is absorption due to spacing near the base value. The updates are far
above the underflow range. The simulator rounds exact rationals once to nearest,
ties to even, with subnormals. It treats both zeros alike and rejects overflow.
Tests check 64,382 positive finite encodings and their midpoints with the
preceding value. Other inputs can lose information on either path.

## Native contract

[The C header](csrc/lora.h) defines the row-major API and return codes.
`lora_fused` reads an int8 base, int16 $A$ and $x$, and int32 $B$. It writes
$r$ int64 scratch values for $Ax$ and $m$ int64 outputs. Fixed-point inputs
must share a consistent scale so $W$ and $BA$ have matching units. The kernel
applies no requantization. `lora_merge` and `lora_dense` provide an int64 dense
baseline. `lora_verify` independently builds each merged coefficient inside
the dot product. Python evaluates both orders with arbitrary-precision integers.

The checks use $S=\sum_j |x_j|$ and $M=128+r\max|A|\max|B|$. Merge requires
$M\le 2^{63}-1$. Fused inference and verification also require
$MS\le 2^{63}-1$. Dense evaluation checks $S\max|W+BA|\le 2^{63}-1$.
These conservative bounds can reject a result that would fit after cancellation.
Use only outputs from successful calls. Callers provide correctly sized,
disjoint output and scratch buffers.

On x86-64 with compiler support, automatic dispatch prefers AVX-512F, then
AVX2, then scalar. The SIMD base dot products widen bounded 32-bit subtotals
to 64 bits. Products involving 64-bit inputs use 32-bit halves and require no
AVX-512BW or AVX-512DQ. Scalar tails cover odd widths and ranks.

## Verification and measurements

| Check | Result on the test host |
|---|---|
| Unit tests | 34 passed in each mode |
| Source mutations | 122 of 122 detected |
| Distinct corrupt records | 2,008 of 2,008 rejected, including 1,528 numeric edits |
| [Explicit forgeries](data/forgeries.jsonl) | Over-rank update, false zero defect, nonorthogonal residual and nonunit direction rejected |
| Native parity | 105 cases, 1,820 output words per path, zero differing bits |
| Native verifier | 105 single-bit output changes rejected |

The mutation suite rewrites one arithmetic expression at a time in the
rational builders and compares results with the stored records. Corruption
tests bypass regeneration and send altered records directly through parsing
and verification. Native tests compare output bytes for scalar, AVX2,
AVX-512F and automatic dispatch where available. They cover ranks 4, 8, 16
and 32, odd ranks and dimensions, signed extrema and overflow rejection.
Four cases also check a rational fixed-point interpretation.

One Linux x86-64 run with Python 3.14.8 and C compiler version 16.2.1 gave
the following rates in vectors per second. Ratios compare each fused path to
fused Python, fused scalar C, and its own premerged dense path, respectively.

| $m × n$, $r$ | Path | Fused/s | Dense/s | vs Python | vs scalar | vs dense |
|---|---|---:|---:|---:|---:|---:|
| 129 × 257, 8 | Python | 684.1 | 704.7 | 1.00× | 0.01× | 0.97× |
| | Scalar | 50,078.6 | 47,279.8 | 73.21× | 1.00× | 1.06× |
| | AVX2 | 176,939.5 | 70,010.9 | 258.66× | 3.53× | 2.53× |
| | AVX-512F | 175,023.7 | 86,157.0 | 255.86× | 3.49× | 2.03× |
| 512 × 1,024, 16 | Python | 50.0 | 46.4 | 1.00× | 0.01× | 1.08× |
| | Scalar | 4,288.2 | 3,387.3 | 85.77× | 1.00× | 1.27× |
| | AVX2 | 28,556.2 | 5,128.3 | 571.17× | 6.66× | 5.57× |
| | AVX-512F | 24,395.7 | 6,290.5 | 487.95× | 5.69× | 3.88× |

The benchmark rotates execution order and reports the median time across seven
warmed batches per path. Timing includes the Python-to-C call and range checks.
It excludes input construction and the one-time merge. The dense baseline reads
eight bytes per coefficient. Throughput depends on memory traffic and hardware.
Automatic dispatch selects by ISA availability, so it can miss the fastest path.
Peak RSS for the whole benchmark process, including Python matrices, was 54.80 MiB.

## Records and integrity

`python3 -I -B verify.py --file data/certificates.jsonl` checks individual records.
Use the bundled rows as schema examples. Encode rational inputs as integers or
reduced nonintegral strings such as `"-3/5"`. The parser rejects duplicate keys
and floating-point numbers. Keep records within 1,000,000 bytes and 12 nesting
levels. Rational input matrices are limited to 256 rows and columns. These
routines target small certificates where exact elimination is practical.

`make regenerate` rewrites both datasets. `make verify` checks their exact
bytes against regeneration and verifies each row. After staging intentional
changes, `make manifest` hashes every tracked file except `SHA256SUMS` itself.
`make checksums` validates the digests and checks coverage in a Git checkout.

Licensed under [Apache-2.0](LICENSE).
