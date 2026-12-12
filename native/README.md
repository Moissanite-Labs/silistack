# Native integer checks

Build from the repository root. The verifier accepts one fixture path or
`--bench`. It selects the widest available implementation at runtime and
checks every supported path against a separate integer oracle. The baseline
uses scalar C11. On x86, function target attributes isolate AVX2 and AVX-512F
instructions. Unsupported paths are omitted from the report.

## Fixture contract

`data/native.jsonl` contains 37 compact integer arrays with these columns.

```text
[g,m,v,h,w,p,u,d,M,V,H,W,S,tau,clip,stuck]
```

Each row is a coordinate of one batch. The input moments are `m,v`, the
previous running maximum is `h`, and the weight is `w`. The supplied `p` is
the preconditioned gradient. It enters the weight update directly. The
kernel checks one step at a common scale per output.

| Value | Stored integer | Exact interpretation |
|---|---|---|
| M | 3m + g | first moment M/4 for β₁ = 3/4 |
| V | 7v + g² | second moment V/8 for β₂ = 7/8 |
| H | max(8h, V) | running maximum H/8 |
| W | 31w − 4p | weight W/32 for η = 1/8 and λ = 1/4 |
| S | Σ g² | global squared norm over the batch |
| clip | [S > tau²] | one query per threshold against the same S |

The loader enforces |g|, |m|, |w|, |p| ≤ 10⁶, 0 ≤ v ≤ h ≤ 10¹² and
0 ≤ tau ≤ 10⁷. Each signed 32-bit factor in the SIMD widening multiplies
therefore contains the entire operand. All moments, maxima and sums use
64-bit lanes. The maximum possible S over 1,024 coordinates is 1.024 × 10¹⁵.
No signed C shift is used to scale negative values.

## BF16 rounding cell

`u` stores the bits of a finite nonzero BF16 weight θ. Write U for the
spacing in its binade, using 2⁻¹³³ for subnormals. The signed integer
−16 ≤ d ≤ 16 encodes the exact update dU/4. The flag `stuck` tests whether
rounding θ − dU/4 to nearest with ties to even returns the same bits.

The midpoint is two quarter-units away. It drops to one in the direction
of zero at a power of two above the smallest normal. Ties keep θ exactly
when the low bit is even. The oracle decodes both neighbors onto the
same integer grid and compares distances. At the largest finite magnitude
it uses 2¹²⁸ as the virtual next magnitude for the overflow tie.

## Coverage and timing

The verifier checks all batch lengths from 0 to 1,024, an additional
maximum-range batch, and 65,278 BF16 encodings times 33 updates per path.
It checks untouched tails, corrupts each output bit in the fixture once,
and rejects malformed input and seven incorrect formulas. These include
a missing running maximum, a non-strict clipping comparison and a rounding
rule that drops even ties.

`--bench` reports median process CPU time per coordinate for 7 samples of
8,192 repetitions on a fixed 1,024-coordinate batch. Benchmark buffers
start at 64-byte boundaries. The update pass computes
M, V, H and W. Classification computes S, clipping and BF16 flags. Combined
timing includes both passes. Speedups divide scalar time by SIMD time.
The benchmark checks outputs outside each timed sample. Only the timing
report uses floating-point arithmetic.
