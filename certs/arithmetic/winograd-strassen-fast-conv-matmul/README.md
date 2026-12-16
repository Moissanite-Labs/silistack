# Exact Winograd filtering and Strassen multiplication

A 3 × 3 filter needs 36 direct products for four neighbouring outputs.
Winograd filtering gives the same four values with 16 products. Moving
to a larger tile saves more products, yet a single binary16 example
takes an exact output of **1** to **−32**. Splitting that same input
into four smaller tiles restores every output.

The [certificates](certificates) contain the rational transforms, rank
witnesses, ordered products and rounded results. The verifier checks
**nine theorems and three counterexamples** using integers and reduced
fractions throughout. [Reproduce the checks and timings](REPRODUCING.md)
or follow the [algebra](MATHEMATICS.md).

## How many products does a tile need?

The filter runs in the usual order for a convolutional layer,
$y_i=\sum_{j=0}^{r-1}d_{i+j}g_j$. Reverse the filter first for the
flipped convention. For a square tile the same transformation acts
along each axis.

| Filter along each axis | 1D direct → minimum | Ratio | 2D direct → minimum | Ratio |
| --- | --- | --- | --- | --- |
| $F(2,3)$ | 6 → 4 | 1.5× | 36 → 16 | 2.25× |
| $F(4,3)$ | 12 → 6 | 2× | 144 → 36 | 4× |
| $F(6,3)$ | 18 → 8 | 2.25× | 324 → 64 | 81/16× |

Each of the six [filtering identities](certificates/winograd.json)
comes with a matching lower bound. The verifier compares all 26,736
coefficients, including the zeros, so the identities hold for every
rational input and filter of those sizes. The ratios count products of
linear forms in the data and the filter. Transform additions, constant
scalings and memory traffic also affect elapsed time.

For the chosen interpolation points, the largest entry in the
Vandermonde matrix grows from 1 to 32 to 2,187 in magnitude. The seventh
theorem bounds that growth. The [binary16 example](certificates/rounding.json)
shows what can happen when large terms cancel in the inverse transform.

## Why does the order of two blocks matter?

[Strassen's seven products](certificates/strassen.json) give a 2 × 2
matrix product over any associative ring. Each surviving word has a
left operand from the first matrix and a right operand from the second.
Reversing just $A_{11}B_{12}$ in the third product passes every scalar
test. With two explicit integer matrix units it changes two output blocks.

The ring identity lets each entry be a matrix in its own right.
Recursing to depth $k$ takes $7^k$ products in place of $8^k$, saving
12.5% at the first level and using 2,401 products in place of 4,096 at
depth four. These are the last two theorems. In the
[binary32 example](certificates/rounding.json), the sums in the first
product swallow both small diagonal blocks. The computed lower-right
block vanishes even though direct multiplication gives its exact value.

## Integer kernels

The [C11 kernels](native/kernels.c) cover $F(2,3)$,
$F(2\times2,3\times3)$ and one level of Strassen on 4 × 4 matrices
with 2 × 2 blocks.
The scalar, AVX2 and AVX-512F implementations process the same 8,192
cases per operation. Every output bit is checked against both a direct
calculation and the integer oracle. The benchmark reports the median
of seven single-threaded CPU-time trials for each implementation.

All test inputs are constructed locally. `WEIGHTS=0`

[Apache-2.0 licence](LICENSE)
