# Native verifier

The C11 executable generates its own inputs. It always exercises the scalar
implementation. On x86, runtime feature checks enable the four-lane AVX2
and eight-lane AVX-512F functions. Each implementation runs against the
same independent reference, including the scalar cleanup for partial batches.

## Attention

For each device count in 2, 3, 4, 5, 8, 16, 32 and block length in 1, 3, 8,
32, 64, the verifier uses 67 independent query rows. It checks canonical
order against a dense loop over keys, then every descending cyclic shift
against canonical order. This gives 350 shifts and 23,450 row comparisons
per engine. Each comparison requires equal cross-products and identical
64-bit numerators and denominators. A common scale change fails the latter.

An integer weight represents units of 1/128 and a value represents units
of 1/16. The output is `num / (16 den)` where `num = sum(w v)` and
`den = sum(w)` for the stored integers. With at most 2,048 keys, weights
in [1, 1,024], and absolute values at most 32,768, the denominator is
at most 2²¹, the absolute numerator at most 2³⁶, and each absolute
cross-product at most 2⁵⁷. Two rows put the largest weights on opposite
signs to exercise sums beyond 32 bits.

## Work and overlap

Each device count uses every rank, nine block lengths (2, 6, 14, 64, 128,
512, 1024, 65536, 1048576) and five rate pairs, for 3,150 plans. Three
rates straddle equality by one unit. Two fixed pairs test larger
margins. Compute and bandwidth use the same scale of one million units
per second.

The kernels sum the arithmetic progression for a contiguous chunk
and for each half-width mirrored chunk. The verifier subtracts triangular
prefixes for contiguous work and divides global triangular work by the
device count for paired work. It checks the signed overlap margin
`2 B beta - bytes F` and tests the decision separately using the
ceiling of the rational block threshold.

All SIMD products widen signed 32-bit operands to 64 bits. For width
`h` and chunk index `c`, the second factor `(2 c + 1) h + 1` is at
most `2 N + 1`, with `N <= 2^25`. All triangular products fit in 51 bits.
The rates are positive signed 32-bit integers, `2 B <= 2^21`, and element
width is at most four bytes. Both overlap products fit in 52 bits.

## Faults and timing

Each engine must reject twelve mutations. They cover a duplicate visit,
changed key value and weight, changed numerator and tail denominator,
a rescaled pair, each of the four plan output fields, a wrong device rank,
and a rate change at the overlap boundary.

`--bench` runs after verification. It measures process CPU seconds for
1,024 passes at 32 devices, 64 keys per block and 67 query rows, then
8,192 sweeps of the 3,150 plans. Ratios divide the scalar time by each
engine's time. All engines must match the same sampled output checksum.
The timings cover local kernels only.
