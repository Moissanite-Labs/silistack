# Reproducing the results

From the repository root, run

```sh
OMP_NUM_THREADS=1 make check
```

The full check needs a 64-bit x86 Linux system with AVX2 and AVX-512F
enabled, GCC with address and undefined-behaviour sanitisers, GNU Make,
`cmp`, `sha256sum` and Python 3.10 or later. All Python code uses the
standard library. The baseline driver checks both instruction sets before
calling any vector kernel. It exits with status 77 if either is unavailable
and the full check fails. The certificates alone run on other processors
with `make python`.

| Target | Work performed |
|---|---|
| `make python` | Regenerate four files in memory, compare every byte, verify the mathematics, compare mode outputs and check [SHA256SUMS](SHA256SUMS) |
| `make native` | Run the integer reference and all three back ends, then export six fixtures for a second check in Python |
| `make sanitize` | Recompile every back end and the driver with ASan and UBSan and run the full native suite |
| `make mutations` | Check 22 Python source mutations and 12 C source mutations |
| `make bench` | Print seven-trial process CPU-time medians and speed-ups |
| `make regenerate` | Deliberately replace the four JSON files and the manifest |
| `make clean` | Remove the build products |

The default target runs the first five stages in order. The checks leave the
tracked files untouched. The build exports `OMP_NUM_THREADS=1` and uses
one thread.

## Certificate format

Both [generation](generate.py) and [verification](verify.py) run under
`python3 -I -B`, `python3 -I -O -B` and `python3 -I -B -W error`.
Each mode must succeed and produce the same text. The verifier checks
the manifest and canonical JSON independently of regeneration. It rejects
floating-point numbers, non-finite values and non-canonical serialisations.
Rational values are reduced fractions in strings or integer literals.
The [drift traces](drift.py) also use strings for integral rational values.
In [spread.json](data/spread.json), a null divisor records an irrational
square root. The order gives its square.

For a short manual inspection, the first row of the order-two rotation is
$(3/5,-4/5)$. In the first [network](data/network.json) counterexample the
constant row becomes $(7/5,-1/5)$ before centring. Subtracting its mean
$3/5$ gives $(4/5,-4/5)$, whose squared length is $32/25$.

## Integer contract

The [internal interface](native/kernels.h) expects disjoint arrays, widths
16, 32 or 64, and signed 32-bit entries. The [kernels](native/kernels.c)
compile in three separate translation units with the same strict C11
warnings. The scalar unit uses `-fno-tree-vectorize`, the others `-mavx2`
and `-mavx512f`. The caller supplies valid dimensions, buffers and bounds.

For $|x_i|\le32767$, a butterfly after $k$ stages is a signed sum of
$2^k$ distinct inputs. Its magnitude is bounded by $64\cdot32767$.
At stride $2^k$, lanes whose indices differ in bit $k$ exchange values.
For an input pair $(a,b)$ the lower lane adds its peer and the upper
lane subtracts itself from its peer, giving $(a+b,a-b)$. Register
shuffles and the later whole-register pairs implement precisely these
same stages. The returned numerator is $xH_d$ with squared divisor $d$.

Dense application computes $y_j=\sum_i x_i M_{ij}$ in row-major order.
Each SIMD lane accumulates one output column in the same row order as the
scalar path. With $|M_{ij}|\le25$ every partial sum is bounded by
$64\cdot32767\cdot25=52\,427\,200$, within signed 32-bit range. A dense
stress test attains this bound at width 64. In the orthogonality checks
the following two numerator matrices use $R$ from [Theorem 1](PROOFS.md).

| Matrix $M$ | Divisor $s$ | Skew parameter of $M/s$ |
|---|---:|---|
| $I_{d/2}\otimes R$ | 5 | $I_{d/2}\otimes(J/2)$ |
| $R\otimes R\otimes I_{d/4}$ | 25 | $\frac23(J\otimes I_2+I_2\otimes J)\otimes I_{d/4}$ |

The verifier checks the second Cayley equation on its four-dimensional
factor. Tensoring with an identity preserves that equation. The native
driver checks $MM^\top=s^2I$ and $\|xM\|_2^2=s^2\|x\|_2^2$.

For each numerator $y$, the measured pair is
$(\max_j |y_j|^2,\sum_j y_j^2)$. The scale cancels in the ratio. A zero
row returns $(0,0)$ and has no defined ratio. The metric kernels widen
before squaring and accumulate even and odd lanes in 64 bits. The entire
sum and $d$ times the squared peak are bounded by $64\cdot52\,427\,200^2<2^{63}$.
Integer addition is exact under these bounds, so changing the reduction
order leaves every bit unchanged.

## Cross-checks and fault injection

[The native driver](native/check.c) constructs the Sylvester signs by
parity and performs direct 64-bit dot products. Per width it checks 4,096
synthetic activation rows and 4,096 synthetic weight rows. The corpus
includes zeros, maximal rows, alternating signs, every single-channel
spike, sparse outliers and deterministic pseudo-random rows. Each row
passes through all three transforms on each back end. Every output lane,
the unused tail of the output buffer and both metrics are compared.
The six exported cases additionally compare the C results to independently
assembled matrices and integer products in the exact verifier.

The [Python mutation driver](mutate_python.py) changes one site at a time
in a temporary generator or rounding module. Each variant must successfully
write fresh data with a valid manifest. The original verifier must reject
the altered mathematics with the expected diagnostic. The
[native mutation driver](mutate_native.py) compiles and links each variant
against the original test harness. It changes a butterfly, matrix
accumulation, energy calculation or peak calculation in each back end.
A kill requires exit status 1 and a mismatch in the expected operation
and back end. Compilation errors and crashes fail the suite.

## Interpreting timings

[The benchmark](native/bench.c) times batches of 64 rows with the C process
CPU clock. It rotates the order of the three back ends across seven trials
and checks their checksums. The table reports the fourth sorted time in
nanoseconds per block for each path and divides the scalar median by
each vector median. The application benchmark uses the second matrix
above, stored densely. The measurement benchmark times the peak and
energy together. Only the timing code uses floating-point arithmetic.

The inputs and matrices are reused. Results depend on the processor,
clock policy and compiler. These timings measure individual kernels
with warm data and exclude overheads such as loading weights.
