# Fixed-point verifier

Run `make native-check`, `make sanitize` or `make bench` at the repository root.
The C program generates its own systems from a fixed integer recurrence. It
uses no Python data. On x86 the runtime CPU checks enable each supported
target. Scalar code handles the last 3 or 7 systems of each 263-system batch.

## Integer construction

Take an 8 by 8 unit upper triangular matrix `U` with entries in
`{-1, 0, 1}`, set `V = U^-1`, and choose each `s_i` from the positive
divisors of 12. Construct

```
H = V diag(s) V^T
G = U^T diag(12/s) U = 12 H^-1
```

This gives positive definiteness by congruence and integral Schur updates.
The oracle verifies `HG = 12 I` and eliminates one column at a time from
`G`, checking every division. It never reads the precomputed factors while
quantizing. It rounds with signed quotient and remainder. The kernels use
bit operations and the factor rows. Both round to the nearest integer with
ties to even. Input batches include diagonal systems, signed half steps,
exact grid points and dense couplings.

Weights use units of `1/S`, with `S = 8192`. For each possible first column
`q`, let `r` be its rounding residual in these units. The kernels compute
`a = -r G[:,q]`, so the correction is `a / (S G[q,q])`. They return every
component of `a` and `Ha + 12 r e_q`, and the margin `H[q,q] G[q,q] - 12`.
The oracle checks that the margin is positive exactly for coupled columns.

Each kernel also quantizes in natural order. The eager path updates all
remaining columns at each step. The lazy path computes its own residuals,
updates within the block, then subtracts the batched product
`residuals[block] U[block,tail]` once. A bitwise OR of XORs compares all
live coordinates at each block boundary. Both paths return all rounded
coordinates and all step residuals. With total error vector `e` and
compensated residuals `r_i` in fixed-point units, the two reported costs
are `e^T H e` and `sum_i s_i r_i^2`, each scaled by `S^2`.

## Bounds and checks

For `j > i`, back substitution gives `|V_ij| <= 2^(j-i-1)`. Thus
`|H_ij| <= 12 (1 + 1 + 4 + ... + 4096) = 65544` and `|G_ij| <= 96`.
Initial magnitudes are at most `4 S`. Each previous step contributes at
most `S/2`, so all pre-rounding magnitudes stay below `8 S` and
`|e_i| <= 32768`. The largest product fed into another multiply,
`|e_i e_j|`, is at most `2^30`. The step numerator has magnitude at most
`96 S/2`. All SIMD multiplications therefore widen signed 32-bit operands
to exact 64-bit products. Every sum fits in 64 bits, including the direct
quadratic sum bounded by `64 * 65544 * 2^30`.

Each path compares all 52 output words per case to the oracle byte for
byte. Five input faults perturb the Hessian, scaled inverse, pivot scale,
factor and row independently. Single-bit flips cover all 52 fields at
three positions including the scalar tail. A separate binary32 test checks
each intermediate word, executes the failing square root and checks recovery
with a unit ridge. Only the NaN class matters for the invalid square root.

The benchmark times the complete kernel, including output stores and the
scalar tail, for `q = 3` and block size 4. It excludes generation, oracle
work and comparison. It rotates the order of the paths, checks outputs
before and after timing and reports the median of seven trials, each
with 512 calls on the same 263 systems. Speedup is the scalar median
divided by the path median.
