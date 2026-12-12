# Bounded integer forward passes

Each kernel computes both projections `g = X Wg` and `u = X Wu`, stores the
gated numerator `z` and returns `y = z Wd`. All entries and accumulators are
signed 64-bit integers. Divide both `z` and `y` by the indicated divisor.

| Gate | Stored numerator | Divisor |
| --- | --- | --- |
| Bilinear | `g u` | 1 |
| ReGLU | `max(g, 0) u` | 1 |
| HardSwish | `g min(6, max(0, g + 3)) u` | 6 |

The input generator limits batch, input, hidden and output dimensions to
32, 32, 1024 and 32. Input magnitudes are at most 8 and original weight
magnitudes at most 128. The engine operates only on these built-in cases.

## Exact diagonal check

Each hidden channel receives two scales in `{1, 2, 3, 4}`. Their products
divide 144. The transformed matrices have columns `lg Wg[:,j]` and
`lu Wu[:,j]` and rows `144 Wd[j,:] / (lg lu)`. HardSwish requires `lg = 1`.
A second forward pass must give `z' = lg lu z` in each channel and
`y' = 144 y` at every output. The factor 144 clears all denominators.

The original projections have magnitude at most 32768. After scaling, each
projection has magnitude at most 131072. Even a factor of six in the gate
fits a signed 32-bit operand. A conservative bound for each stored product
is `6 × 131072²`. Down coefficients have magnitude at most `144 × 128`.
The sum of absolute terms per output is at most
`1024 × 144 × 128 × 6 × 131072² < 2^61`, including partial sums in any order.

## Execution and tests

Runtime CPU checks select the available paths. AVX2 processes four hidden
channels per vector and AVX-512F processes eight. Both use widening signed
32-bit multiplication into 64-bit lanes for the projections and gate.
Down products use the low 64 bits of the full product. For unsigned
32-bit limbs with base `B = 2^32`, these bits are
`a0 b0 + B (a0 b1 + a1 b0) mod B²`. This reproduces the signed result
under the bound above and needs no AVX-512DQ instructions. A transposed
down matrix keeps each dot product contiguous. Scalar tails handle every
remaining channel.

The default invocation compares every available kernel on both matrix
sets against a separate row-wise reference with piecewise polynomial
gates. It checks all bytes of the active hidden and output arrays.
Widths cover every remainder modulo eight. The largest case includes
positive and negative gated products with magnitudes above `2^32`.

Fault injection flips individual hidden and output lanes, truncates a
down result, substitutes a gate, corrupts each projection and drops the
inverse diagonal. Additional tests reject invalid scales and show that
doubling a HardSwish gate at `g = 1` changes the output even after halving
the corresponding down row.

- `--fixture` emits one JSON object per gate from the highest supported
  path, with the down matrix in its mathematical orientation.
- `--bench` measures the complete forward pass on a fixed batch of 32
  with 24 inputs, 504 hidden channels and 24 outputs. Each path runs
  16 passes per sample. Nine samples rotate the order of the paths.
  Output checks run outside the timed interval. Results give median
  microseconds per pass and scalar time divided by each median.
