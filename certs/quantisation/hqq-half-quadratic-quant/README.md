# Exact certificates for Half-Quadratic Quantisation

How far can one weight move the reconstruction of its neighbours? With fixed
codes and scale, increasing a single weight by $M$ moves every fitted value
under squared loss by $M/n$. Under absolute loss, a strict majority that
agrees on a zero-point pins it exactly, however far the remaining weights
move.

A minority can still change a median. Take three weights $(0,1,2)$, all
codes zero and scale one. Replacing the first weight by $10$ moves the
optimal zero-point from $-1$ to $-2$. The distinction between **bounded
movement** and **exact invariance** matters when assessing outlier robustness.

[Read the proofs](THEORY.md) · [Reproduce the checks](BUILD.md) · [Inspect the certificates](certificates)

## What the certificates establish

The seven theorems and five counterexamples cover fixed integer codes.
All numerical witnesses use integers and reduced fractions. No calibration
data or learnt parameters are needed. `WEIGHTS=0`.

| Question | Exact result |
| --- | --- |
| How large is the separation? | One family has zero absolute error on every inlier under the median fit. Each inlier incurs $M/n$ error under the mean fit. Trimmed and Huber losses are both strictly smaller for the median. |
| Can the scale vary too? | A six-weight group has the same unique scale $2/3$ and zero-point $1/3$ for every power $0<p\leq1$. Its least-squares scale grows with the outlier. |
| When does an alternating update help? | At fixed positive penalty the objective decreases strictly whenever either block changes. A stationary point can differ from the median. |
| What does storage cost? | Two 16-bit fields per group of 64 give **4.5** or **2.5** bits per weight. Quantising the metadata again reduces these to $1089/256$ or $577/256$ in the specified layout. |
| Can rounding spoil an exact fit? | Storing both parameters in binary16 raises the total absolute error of a two-weight group from zero to $1/6144$. |

## Native verification

The scalar, AVX2 and AVX-512F kernels unpack two four-bit codes per byte.
They compute the dequantised dot product, residuals, soft thresholding and
the next zero-point using bounded integer arithmetic.

Each verification run compares **204,472,320 bits** across 16,384 groups
against an independent wide-integer calculation. A separate rational check
covers 128 groups. The suite also changes 16 expressions in the certificate
generator and 12 in the native kernels, then checks that each change is
detected. Timings are single-threaded medians over seven trials.

The [build guide](BUILD.md) gives the processor requirements, input bounds,
test procedure and timing method. The mathematical checks run independently
of the vector instructions.

## Licence

[Apache-2.0](LICENSE)
