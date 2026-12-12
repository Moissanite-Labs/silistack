# INT4 groupwise matrix multiplication

This repository checks W4A8 and W4A16 matrix products with signed integer
activations and packed four-bit weights. Python certifies the dequantized
product over the rationals. C11 checks the W4A8 group dots and scaled totals
bit for bit on scalar, AVX2 and AVX-512F paths.

## Reproduce

Run `make check` on Linux with Python 3.10+, Make, `sha256sum`, `cmp` and a
C11 compiler supporting the supplied optimization and sanitizer flags.
Python uses only the standard library. The check runs offline.

- Verify `SHA256SUMS` and regenerate both JSONL files byte for byte.
- Run all Python programs with `-I -B`, `-I -O -B` and `-I -B -W error`.
- Check optimized and ASan + UBSan builds with `OMP_NUM_THREADS=1`.
  Runtime CPU detection selects supported engines. Each available engine
  must pass independently.
- Run the benchmark. Use `make bench` to repeat it or `make clean` to remove
  build products.

## Group identity

Fix one output cell and split K into groups of 32, 64 or 128. Let **L** be
the number of actual entries in a group, including a short final group.
Write the activation as `sa (u - za)` and the weight as `sg (q - z)` with
positive rational scales. Each output column has its own group parameters.
Expanding one product and summing gives

```text
D = Σ (u - za)(q - z)
  = Σ u q  -  z Σ u  -  za Σ q  +  L za z
Y = sa Σ_g sg D_g
```

The activation sum is reusable across columns and the weight sum across
rows. For each L from 1 through 128, `verify.py` checks every pair of basis
vectors of `(u, za)` and `(q, z)`. These determine both bilinear forms on the
whole domain. The final term uses L even when the last byte has padding.

A stored code q in 0…15 represents the signed value `q - 8`. Flipping bit 3
and sign-extending yields that value. Shifting z by the same offset preserves
every difference. Symmetric cases use `za = 0` and `z = 8`. Each column starts
on a byte boundary. The byte `(hi << 4) | (lo & 15)` holds the earlier code
in its low nibble. Masking and shifting invert all 256 pairs. Repeating that
inverse and requiring a zero high nibble on an odd tail gives a bijection for
any fixed K. The verifier also checks every K from 1 through 1,024.

## Independent checks

`generate.py` dequantizes operands with `Fraction` before dense multiplication.
It also multiplies directly centered integers. `verify.py` reads the packed
bytes and recomputes dots from raw products and sums. The programs share
no implementation code. Zero residual refers to exact dequantization.
Rounding at intermediate floating-point operations can change the result.

`data/gemm.jsonl` contains 84 synthetic cases, 2,652 group dots and 1,332
outputs. Each record stores activation rows `u`, hex columns `packed`, and
column-by-group arrays `z` and `scales`. With `sg = scales[n][g] / den`,
`outer` stores the integer sum of multiplier times dot and `dense` stores
`sa * outer / den`. Rational pairs are reduced. Group dots use row, column,
group order. Cases include signed endpoints, odd tails and rectangular outputs.

The native verifier reads the 42 W4A8 cases through `verify.py --native build/gemm`.
It compares every int32 partial and int64 total to the Python oracle. A
separate C sweep centers the original integers before packing and multiplies
each term by its scale. It covers every supported K and the maximum shape
for each group size. Fault tests alter coefficients, codes, padding, offsets,
scales, accumulator widths, expected bits, limits and rounding rules. The
input reader must also reject malformed and corrupted streams.

## Sharp accumulator limits

For a single-product range [p, P] with p < 0 < P and a signed b-bit
accumulator starting at zero, the largest universally safe K is

```text
min(floor(2^(b-1) / (-p)), floor((2^(b-1) - 1) / P)).
```

Every prefix of length t lies in [tp, tP]. Repeating the extremizing pair
attains either endpoint. `generate_limits.py` uses box vertices.
`bounds.py` enumerates attainable products, checks both safe inequalities
and verifies a concrete overflow at K + 1 for each of the 18 records in
`data/limits.jsonl`. Wrap is computed from the low b bits in Python.

| Activations | Weight convention | [p, P] | int16 safe K | int32 safe K |
|---|---|---:|---:|---:|
| int8 | signed | [−1016, 1024] | 31 | 2,097,151 |
| int8 | unsigned | [−1920, 1905] | 17 | 1,118,481 |
| int8 | both operands centered | [−3825, 3825] | 8 | 561,433 |
| int16 | signed | [−262136, 262144] | 0 | 8,191 |
| int16 | unsigned | [−491520, 491505] | 0 | 4,369 |
| int16 | both operands centered | [−983025, 983025] | 0 | 2,184 |

At K = 32, `32 × (−8) × (−128) = 32,768` wraps to −32,768 in int16.
At K = 18, `18 × 15 × (−128) = −34,560` wraps to +30,976. The magnitude
1,920 occurs on the negative side. Allowing independent zero points on
both operands raises the product bound to `15 × (2^bits − 1)`.

Even the sum of the four absolute correction-form terms is bounded by
`4 × 128 × 15 × 32,768 < 2^31`. The native engine accepts M and N up to 16,
K up to 1,024 and positive multipliers up to 1,000,000. It widens before
multiplication. The absolute scaled W4A8 sum is at most
`1,024 × 255 × 15 × 1,000,000 < 2^42`.

## Quantization error and lost contributions

Choose the nearest code to `x / sg + z`, breaking ties toward an even code.
When the rounded code is in range, its distance from the unrounded code is
at most 1/2. Multiplying by sg bounds the maximum absolute entry error in
the group by `sg / 2`. Midpoints attain equality. Clipping can exceed this
bound. The same argument applies to a single scale for the entire tensor.

In four identical 32-entry groups, replace one 1 by 100. The symmetric
absolute-maximum step grows from 1/7 to 100/7. The unsigned step anchored at
zero grows from 1/15 to 100/15. In either case a tensor scale sends 127
ordinary entries to zero. Group scales send 31 to zero and preserve the
other 96 exactly.

`binary.py` rounds rational numbers directly to binary16 or binary32. It
checks all finite half encodings, adjacent midpoints and six reductions.
With 32 copies of `u = −1, za = −2, z = 9`, codes 10 and 8 give dots +32
and −32. Omitting the row, column or constant correction introduces biases
of −288, −64q or +576 respectively.

- Scaling the dots to `[1, 2^−12, −1]` gives a left-to-right half sum of
  zero. The tail is smaller than half the upward spacing at 1. Cancelling
  the two unit terms first preserves the tail.
- The smallest positive half subnormal is `2^−24`. A scale of `2^−25`
  rounds to zero at the tie. Multiplication by 32 before rounding gives
  the representable value `2^−20`.

Binary32 preserves the exact sums in these examples. General rational
scales still require exact arithmetic for a zero-residual guarantee.

## Native timing

AVX2 expands bytes to nibble pairs. Its saturating pair multiply-add stays
in [−3840, 3810] before widening. AVX-512F separates pairs with shifts
and multiplies in 32-bit lanes. Both kernels process 32 entries per step
and use the scalar kernel for the remainder.

The benchmark reports median microseconds for a 16 × 1,024 by 1,024 × 16
product and speedup relative to scalar. It rotates engine order over nine
samples of 64 calls after warmup. Each call includes group sums, unpacking,
correction and rescaling. Input packing and parsing are outside the timer.
Automatic vectorization is disabled for the scalar baseline. Timing depends
on the host and carries no pass threshold.

Licensed under [Apache-2.0](LICENSE).
