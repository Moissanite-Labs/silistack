# Exact certificates for Shampoo and K-FAC

How much curvature can a Kronecker factorisation miss? Two finite
distributions here have identical activation and backpropagation covariances.
K-FAC recovers the Fisher matrix exactly for one. For the other, the
largest curvature eigenvalue is **three halves of the K-FAC estimate**.

A separate Shampoo example has rational fourth roots on both sides
of the gradient. Two-sided preconditioning reduces the spectral condition
number from **4,096 to 1** on a specified quadratic. Both results can be
checked with integer arithmetic, including the comparisons of eigenvalues.

## Certificates

The [derivations](PROOFS.md) explain the general identities and the
assumptions behind each example. The tables contain nine theorem records
and five counterexamples. Each row of the summary counts a claim once,
irrespective of how many matrices the verifier checks.

| Exact evidence | Theorems | Counterexamples | What to look for |
| --- | ---: | ---: | --- |
| [Kronecker algebra](certificates/algebra.json) | 5 | 0 | All nine pairs of orders 2, 3 and 4, cleared inverses and rectangular vectorisation |
| [Fisher and Gauss–Newton blocks](certificates/fisher.json) | 1 | 1 | Dependence between squared lengths changes all four eigenvalues |
| [Shampoo](certificates/shampoo.json) | 3 | 2 | Four pairs of Gram sums, the update, conditioning, singularity and unstable iteration |
| [Binary32 inversion](certificates/precision.json) | 0 | 2 | One indefinite inverse and one loss of symmetry, even with exactly representable inputs |

All proof calculations use integers and reduced fractions. Integers appear
as JSON numbers and other rationals as strings such as `"3/5"`. The
binary32 examples model each rounding decision by comparing exact
quantities. Only the timing report uses floating point.

## Reproduction

Run the default `check` target in the [Makefile](Makefile). The complete
build needs Python 3.10 or later, the standard library, a SHA-256 file
checker and an x86-64 C11 toolchain with address and undefined behaviour
sanitisers. The processor and operating system must support AVX2 and
AVX-512F. No network access is needed. The `verify` target runs the
mathematical checks alone on any architecture.

1. The [verifier](verify.py) reads the evidence and tests the equations.
   It [regenerates](generate.py) all four tables in memory and compares their
   bytes and [SHA-256 manifest](SHA256SUMS). The isolated runs use `-I -B`,
   `-I -O -B` and `-I -B -W error`.
2. The [mutation tests](mutations.py) alter 158 numeric fields and 15
   generating formulae. Each altered result must fail a mathematical
   check independently of the file hashes.
3. The [native engine](native/README.md) checks 16,384 cases each of
   $AXB$ and a damped coupled Newton–Schulz step. Scalar, AVX2 and
   AVX-512F must match every bit of the 64-bit reference sums. The
   sanitised build injects eight arithmetic faults per path. The
   [rational oracle](crosscheck.py) also checks every scalar result.
4. The optimised build reports median process CPU time per matrix over
   seven trials with `OMP_NUM_THREADS=1`. Speedups are relative to the
   scalar path with automatic vectorisation disabled.

The `bench` target repeats the timings, `regen` rewrites the verified
tables and manifest, and `clean` removes the native build products.

[Apache License 2.0](LICENSE) · `WEIGHTS=0`
