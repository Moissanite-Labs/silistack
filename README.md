# Optimizer conditioning certificates

This suite certifies small optimizer problems and counterexamples with exact rational arithmetic. It also measures the cost of a fixed-point Newton–Schulz step and a fused momentum-sign update.

Python and C11 independently reconstruct [528 certificate records](data/README.md). The Python implementation uses integers and `Fraction`. C uses bounded integer calculations, with binary floating point confined to the rounding experiments. Both verifiers check every byte, including record order and end of file. Neither reads coefficients or expected results from the other implementation.

## Run the suite

Use Python 3.10 or later, a C11 compiler with a compatible shared-library toolchain, Make and `sha256sum` on Linux. No package installation, network access, weights or training data are needed.

```sh
make check
```

This checks the manifest, builds both C targets, then runs the tests, certificates, adversarial suites and benchmarks in three isolated Python modes. The Makefile sets `WEIGHTS=0` and `OMP_NUM_THREADS=1`. All calculations run on one thread.

| Command | Purpose |
|---|---|
| `make verify` | Check the committed records with both implementations |
| `make test` | Run 49 unit tests |
| `make adversarial` | Inject 122 source mutations and reject 586 distinct corrupt files |
| `make bench` | Measure available native paths and the Python integer oracle |
| `make regenerate` | Replace the fixture only after the two generated streams agree |
| `make clean && make CPPFLAGS=-DCERT_SCALAR_ONLY test` | Build and exercise the scalar fallback |

Run `make clean` when changing build flags. For a separate file, build with `make` and run `python3 -I -B verify.py FILE` or `build/verify FILE`. Acceptance means the file is the complete canonical corpus. The Python modules in [src/certs](src/certs) also accept new exact inputs.

## Results

| Problem | Exact result |
|---|---|
| Cubic polar step | For $0<s<\sqrt{3}$, the absolute Gram defect strictly decreases unless $s=1$. |
| Wrong polar direction | $7/4\mapsto-7/128\to-1$. The iterates remain bounded. |
| Unbounded polar step | From $5/2$, signs alternate and each magnitude grows by at least $13/8$. |
| Separable curvature | For SPD factors, $(L^{-1}\otimes R^{-1})(L\otimes R)=I$ and $\kappa=1$. |
| Nonseparable curvature | For $\operatorname{diag}(7,1,1,7)$, rearranged singular values are $8,6,0,0$. The distance bound gives $\kappa\ge4$. The exact optimum is $7$. |
| Quadratics with $m=1,L=25$ | Optimal GD and heavy-ball spectral radii are $12/13$ and $2/3$. Nesterov's energy satisfies $V_{k+1}\le 4V_k/5$. |
| Nonquadratic heavy-ball | The cycle $(792,-2208,2592)/1225$ closes exactly. A zero-velocity start at $33/10$ approaches it. |
| Oversized GD step | With $\alpha=3/L$, the mode of curvature $L$ has multiplier $-2$. |
| SignSGD and Lion | Of 50 sign steps, 34 have a strictly positive descent guarantee, 10 increase the objective and 6 leave it unchanged. |

The [derivations](PROOFS.md) give the invariant intervals, the condition-number obstruction, the [Lessard–Recht–Packard example](https://arxiv.org/pdf/1408.3595#page=39) and the dissipation identity. The Muon-style polar code accepts rectangular thin factorizations and rational odd polynomials through degree five. The fast quintic is a finite-step example with $p(1)=701/1000$.

The Kronecker results address the factored inverse used in K-FAC and the two-sided algebra behind Shampoo. They do not certify fractional matrix powers or a full training run. Momentum rates requiring a square root use parameters with rational $\sqrt{m/L}$. The sign bounds are one-step guarantees without weight decay.

## Rounding failures

Take $X_0=\operatorname{diag}(1.7320508,2^{-16})$, interpreting the decimal exactly. Both directions converge to $+1$ in rational arithmetic. Rounding the input, square, subtraction and final product to nearest with ties to even changes the limit.

| Arithmetic | First leading mode | Diagonal after 60 steps | Maximum absolute Gram defect |
|---|---|---|---|
| bf16 | $-111/8192$ | $(-1,255/256)$ | $511/65536$ |
| fp32 | $0$ | $(0,1)$ | $1$ |

Both rounded outputs are fixed points of that evaluation order. Near $\sqrt{3}$ this is a loss of orientation or rank. Unbounded growth begins beyond $\sqrt{5}$. The Kronecker examples isolate input rounding. A positive determinant can disappear entirely, or the preconditioned eigenvalues can split into $1$ and $3/4$ even with exact subsequent solves.

## Native kernels

[The C API](csrc/kernels.h) takes signed Q10 integers in row-major buffers. The dense update computes $(3X-XX^\top X)/2$. The spectral update applies the scalar polynomial lane by lane. Both accumulate before rounding once to nearest with ties away from zero. Lion takes the sign before rounding, uses the old momentum for both blends and treats zero as no step. Set both momentum coefficients to zero for SignSGD.

The checked ranges bound all intermediates. Dense shapes are limited to $256\times256$ with entry magnitudes at most 2. Spectral inputs have magnitude at most 32. Outputs can exceed the next call's input range. See the header for all bounds and the nonoverlap contract.

On supported x86 compilers, runtime dispatch selects AVX-512F, AVX2 or scalar code. The tests explicitly call every available path, including odd lengths, extreme values and all 65,537 legal spectral inputs. The reference run had zero differing bits.

### Example measurements

A single x86-64 Linux run with Python 3.14.8 and `-O3` gave the following throughput in millions of output entries per second. The final two columns compare AVX-512F with each baseline.

| Workload | Python | Scalar C | AVX2 | AVX-512F | vs Python | vs scalar |
|---|---:|---:|---:|---:|---:|---:|
| Spectral, 65,539 entries | 2.70 | 677.37 | 2520.82 | 3846.54 | 1424.75× | 5.679× |
| Dense, 96 × 96 | 0.12 | 11.29 | 44.35 | 61.73 | 500.23× | 5.467× |
| Lion, 65,539 entries | 2.20 | 277.51 | 1212.14 | 1399.37 | 636.70× | 5.043× |

Peak benchmark RSS was 37.58 MiB. [bench.py](bench.py) checks outputs before timing, warms each path and reports the median of five calibrated batches. Native timings include the call, range checks and dense workspace allocation. They exclude packing and unpacking Python buffers. Python allocates its own output lists. Scalar auto-vectorization is disabled. Ratios use unrounded times and vary with hardware and load.

## Verification and integrity

`make parity` uses `python3 -I -B`, `python3 -I -O -B` and `python3 -I -B -W error`. The mutation suite edits one formula at a time in memory. On the reference run, 78 changes failed proof or domain checks and 44 disagreed with C. All 122 were caught. Each verifier rejected all 586 corruptions, including a numerical edit in every row.

`SHA256SUMS` covers every tracked file except the manifest itself. After intentional edits, stage all paths and run `make manifest` to refresh it.

Licensed under [Apache-2.0](LICENSE).
