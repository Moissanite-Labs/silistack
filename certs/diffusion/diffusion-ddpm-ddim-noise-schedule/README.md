# Exact DDPM and DDIM noise schedules

This repository checks forward Gaussian composition, the reverse posterior,
prediction conversions and DDIM marginal preservation. Integer polynomial
identities cover arbitrary admissible steps. Rational transcripts exercise
complete schedules. Independent C11 kernels check fixed-point rotations
and variance identities on scalar, AVX2 and AVX-512F paths.

## Reproduce

Use Linux, Python 3.10 or later, GNU Make, a C11 compiler with the flags
in the Makefile, ASan, UBSan, `diff` and `sha256sum`. Python uses only the
standard library. The checks run offline.

```sh
make check
```

The target sets `OMP_NUM_THREADS=1`. It regenerates the tables in fresh
directories and checks byte equality, SHA-256, algebra and fault detection
under `python3 -I -B`, `python3 -I -O -B` and `python3 -I -B -W error`.
It runs the optimized native checks, benchmarks and a separate sanitizer
build. Runtime CPU detection selects every supported vector path. The
scalar path always runs.

| Check | Coverage per run |
| --- | --- |
| [Polynomial expansion](identities.py) | 17 identities and 17 rejected formula changes |
| [Rational verification](verify.py) | 136 steps in four schedules, 132 nondegenerate posteriors, 816 DDIM cases, 136 Gaussian and 136 mixture inversions |
| [Expected negative ELBO](vlb.py) | 24 path laws, two factorizations, 76 rejected faults |
| [Endpoint witnesses](obstructions.py) | Linear and zero-SNR terminals, 64 scales, overshoot and binary32 cancellation |
| [Transcript mutations](tests/mutate.py) | All 10,200 fields and 15 file corruptions |
| [Native checks](native/README.md) | 21,142 rotations, 2,079 variance cases and 234 rejected faults per backend |

`make bench` reports median CPU nanoseconds per row over nine rounds and
speedups relative to scalar. The optimized build disables automatic
vectorization. Explicit vector instructions operate on four or eight
signed 64-bit lanes. Timings depend on the machine and compiler.

## Reading the results

- At fixed noisy input the velocity MSE per unit clean MSE is
  $1+\mathrm{SNR}=1/s_t^2$. It diverges at the clean endpoint. The inverse
  error gain $s_t$ stays at most one.
- At zero terminal SNR, noise prediction loses the clean coordinate.
  An exact velocity target gives $x_0=-v$. The terminal observation alone
  cannot determine that target.
- Nonzero terminal SNR can cause a mean bias. A Gaussian example takes
  a data mean of 2 to a generated mean of 1.98 under exact reverse sampling
  from a mismatched standard normal.
- Rounding $1-\beta$ to binary32 then subtracting from one gives $2^{-23}$
  at $\beta=10^{-7}$ and zero at $10^{-8}$. The logarithmic numerical
  diagnostic runs separately from the exact algebra.

See [derivations and scope](PROOFS.md) for the continuous DDIM range,
KL representation and counterexamples. [generate.py](generate.py) and
[verify.py](verify.py) share no implementation. The C fixtures are independent
of both. To inspect a new transcript without changing the committed data, run

```sh
python3 -I -B generate.py build/sample
python3 -I -B verify.py build/sample
(cd build/sample && sha256sum -c SHA256SUMS)
```

The three [JSONL tables](data/) contain 1,088 rows. Rational fields are
reduced strings, step indices are integers and inapplicable likelihood
terms are null. [SHA256SUMS](data/SHA256SUMS) covers all three tables.

## License

[Apache-2.0](LICENSE)
