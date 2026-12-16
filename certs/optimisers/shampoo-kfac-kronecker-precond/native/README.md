# Integer verification kernels

Each batch holds 64 independent cases. The nine positions in a 3 × 3 matrix
occupy nine arrays, so a single instruction handles the same position in
one, eight or sixteen cases. All three paths use the same kernel source.
The scalar build disables both loop and straight-line vectorisation.
The full check requires AVX2 and AVX-512F and fails if either is unavailable.

## What the integers mean

For the vec identity, the kernel forms `(AX)B`. The reference evaluates
the action of `Bᵀ ⊗ A` on the columns of `X` in 64-bit arithmetic. For
output position `(i,j)` it sums `B[r,j] A[i,k] X[k,r]` over both indices.
Each input has magnitude at most 64. The largest possible partial sums
are bounded by `3 × 64²` and `9 × 64³ = 2,359,296` in the two products.

For the coupled Newton–Schulz step, let `q = 32` and take a matrix `G`
and a column `h` with integer entries between −2 and 2. Define

```
Y = (GGᵀ + 4I) / q       Z = (qI + hhᵀ) / q
T = (3I − ZY) / 2        Y′ = YT       Z′ = TZ
```

Both inputs are positive definite. The product `ZY` is similar to a
positive definite matrix. Its spectral radius is bounded by the product
of the two operator norms, at most `(36 + 4)(32 + 12)/32² < 2` by the
squared Frobenius norm bounds on `G` and `h`. The step tests order of
multiplication even when the inputs do not commute. It certifies one
transition of the coupled square-root iteration. The exact fourth-root
certificates are separate.

The input numerators `U = qY` and `V = qZ` have entries of magnitude at
most 16 and 36 respectively. The kernel forms `W = 3q²I − VU`, bounded
entrywise by `3q² + 3 × 36 × 16 = 4,800`. It returns `UW` and `WV` over
the common denominator `2q³ = 65,536`. Even a partial dot product has
magnitude at most `3 × 36 × 4,800 = 518,400`. All intermediates therefore
fit signed 32-bit lanes. The reference expands `3q²U − UVU` and
`3q²V − VUV` as direct sums, without forming the correction matrix.

## Reproduction

The `check` target runs both the sanitised and optimised builds. The first
three cases use the lower limits, zero and the upper limits. A fixed
32-bit xorshift sequence supplies the rest. Each path is checked against
every reference bit. The sanitised build then injects eight faults per path.
They exchange `A` and `X`, transpose `B`, omit damping, use the opposite
Gram matrix, reverse `ZY`, change the coefficient 3 to 2, reverse `YT`
or reverse `TZ`. A fault counts as detected only on an output mismatch.

The `--dump` option emits all 16,384 scalar cases, one per line. The 66 integers
are `A X B AXB G h UW WV` in that order, with each matrix in row-major order.
The `--bench` option verifies the optimised paths first, then rotates their
order over seven trials. Each trial times 64 passes over 16,384 cases
after a warm-up, using process CPU time on one thread. Comparison and data
generation are outside the timed interval. Speedups divide the scalar
median by each path's median. Only the timing report uses floating point.
