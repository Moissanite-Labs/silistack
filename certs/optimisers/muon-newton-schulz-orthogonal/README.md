# Muon and Newton–Schulz polar-factor certificates

Exact arithmetic separates three questions about an orthogonalized matrix
update. Which direction maximizes the gradient pairing? When do iterations
converge to that direction? How close is a five-step tuned update?

For a compact SVD $G=U_r\Sigma_r V_r^\top$, the polar factor $Q=U_r V_r^\top$
achieves $\langle G,Q\rangle=\|G\|_*$ over the spectral unit ball. It is
the unique maximizer at full rank. Descent uses the negative direction.
After Frobenius normalization the classical cubic and quintic converge to
$Q$ with orders two and three. Zero singular values stay zero.

| Question | Certified result |
| --- | --- |
| How far can the cubic start from one? | A positive coordinate below $\sqrt{3}$ converges to one. At $\sqrt{3}$ it vanishes. Above that it changes sign on the first step. Escape requires magnitude above $\sqrt{5}$. |
| What happens at $9/5$? | The cubic gives $-27/125$ and converges to $-1$. Starting at $5/2$ gives $-65/16$, then $224705/8192$, then unbounded growth. |
| Where does the tuned quintic send $[0.01,1]$? | By step four all coordinates enter $[0.681,1.203]$ and stay there. Starting at one gives $0.701$ and persistent oscillation. |
| Does step five guarantee $[0.7,1.3]$? | No. From $0.01$ the tuned value lies in $(0.698917,0.698918)$. From the same seed the cubic first exceeds $0.7$ at step 11. |
| Does five-step conditioning extend to $\kappa=10^4$? | The smallest normalized mode stays below $0.00076$ for the cubic and $0.0485$ for the tuned map, even with a tuned gain above 484 on the two-mode witness. |

[Proofs and counterexamples](PROOFS.md) derives the signed SVD identity,
the equality cases for steepest descent, the convergence orders, both
thresholds and the interval bounds.

## Reproduce

Use Python 3.10 or newer with the standard library, Make, `sha256sum`,
`cmp`, and a C11 compiler with POSIX clocks, function target attributes
on x86 and address and undefined-behavior sanitizers.

```sh
make check
make bench
```

`make check` sets `OMP_NUM_THREADS=1`, checks [SHA256SUMS](SHA256SUMS),
regenerates data under `build/`, and requires identical data and verifier
output in three isolated Python modes. It runs the optimized native verifier
and a separate ASan + UBSan build. Unsupported vector paths are skipped.
`make regenerate` rewrites the tracked data and manifest. `make clean`
removes build outputs.

## Certificate coverage

The generators and verifiers share no project code. The mathematical checks
use integers and exact fractions. The native engine constructs its own
inputs. Only the benchmark converts timing measurements to floating point.

| Data | Producer | Independent verification |
| --- | --- | --- |
| [12 matrices](data/matrices.jsonl) | Householder and Cayley bases, left Gram products | Right Gram products, 48 signed diagonal comparisons, elimination ranks, both kernels, polar pairing and squared norm ratios |
| [350 scalar records](data/spectra.jsonl) | Horner evaluation, power-to-Bernstein conversion, rational interval propagation | 331 rational points, 14 polynomial pieces expanded back into powers, five traces checked by integer inequalities |
| [225 rounding traces](data/rounding.jsonl) | Integer division and remainder for nearest-even rounding | Exact midpoint tests on 2,850 encoded words across three formats and three maps |

Each Python pass perturbs all 6,428 scalar fields individually and requires
rejection. The native verifier injects six input faults per backend and
flips all 64 bits individually in eight output fields across eight rows
and the last scalar tail row, for 4,614 faults per backend.

## Cancellation near one

At $t=123/128$, the tuned quintic has exact value $50679199225941/68719476736000$.
The calculation rounds coefficients and each unfused operation to nearest
with ties to even. It forms $t^2=t\cdot t$, $t^3=t^2t$, $t^5=t^3t^2$,
multiplies by the coefficients and adds left to right. All trace operands
and results are normal. The table gives output words. The middle column
of evaluations isolates coefficient conversion by otherwise evaluating
exactly before the final rounding.

| Format | Exact, rounded once | Rounded coefficients | Every operation rounded | Drift from first column |
| --- | --- | --- | --- | --- |
| bfloat16 | `0x3f3d` | `0x3f3a` | `0x3f34` | −9 ULP |
| binary16 | `0x39e6` | `0x39ea` | `0x39ec` | +6 ULP |
| binary32 | `0x3f3ccb73` | `0x3f3ccb73` | `0x3f3ccb74` | +1 ULP |

The bfloat16 cubic gives `0x3f7e` against `0x3f7f` at the same input.
Binary32 evaluates that cubic exactly. The traces specify one evaluation
order, so reassociation and fused operations may give different words.

## Native engine

[The kernels](native/kernels.h) use scalar C11, four AVX2 lanes or eight
AVX-512F lanes. Runtime CPU detection selects the widest available path.
[The verifier](native/verify.c) checks each available path against an
independent integer oracle on 50,103 rows and 18 short unaligned lengths.

* The maps kernel accepts $x/d$ with $-250\le x\le250$ and $1\le d\le100$.
  It returns cubic, classical quintic and factored cubic-error numerators
  over $2d^3$, $8d^5$ and $2d^3$. The grid covers all 50,100 pairs.
* The bounds kernel takes nonnegative triples over a common positive
  denominator, with all four integers at most $10^9$. It returns the sum
  and maximum of squared numerators, normalization eligibility, sign loss
  and escape flags. The oracle's largest intermediate is at most
  $9\cdot10^{18}$, within signed 64-bit range.

`make bench` reports median nanoseconds per row and speedups relative to
scalar code with automatic vectorization disabled. Each of seven samples
uses 512 calls on 8,192 rows. These are kernel timings on reused data.

[Apache-2.0](LICENSE)
