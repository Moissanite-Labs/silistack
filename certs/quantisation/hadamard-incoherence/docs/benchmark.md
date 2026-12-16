# Signed transform timings

11th Gen Intel(R) Core(TM) i9-11900H @ 2.50GHz · GCC 16.2.1 `-O3` · CPython 3.14.8

Each backend repeats the seed-42 KERNEL input per size on one thread
with `OMP_NUM_THREADS=1` and `CUDA_VISIBLE_DEVICES=""`. Times include the C input
copy, validation, dispatch and signed transform, or Python list construction,
sign multiplication and reference transform. Input generation, process startup
and checksum comparisons are outside the timed loops. GCC auto-vectorization
is disabled for the scalar kernel.

These measurements describe hot inputs on this host. They exclude quantization,
model inference and certificate verification. Clock frequency and other
workloads can affect the results.

## Median time and logical throughput

Each entry uses the median wall time of five batches after one warmup batch.
C uses `CLOCK_MONOTONIC` and Python uses `perf_counter_ns()`. Derived values
are rounded to hundredths, so a rate below 0.005 can appear as 0.00.

Logical GB/s counts one 32-bit input and output per element for all backends.
It excludes signs and intermediate storage and does not measure memory traffic.
Gop/s counts additions and subtractions, excluding sign flips. A power of two
costs `n log2(n)` operations. At 1536, seven Walsh stages and eleven additions
or subtractions per Paley output cost `1536 × 18` operations.

| n | Backend | ns/transform | GB/s | Gop/s |
|---|---|---|---|---|
| 256 | avx512f | 143.53 | 14.27 | 14.27 |
| 256 | python | 129204.38 | 0.02 | 0.02 |
| 256 | scalar | 1246.15 | 1.64 | 1.64 |
| 1024 | avx512f | 599.05 | 13.67 | 17.09 |
| 1024 | python | 850537.61 | 0.01 | 0.01 |
| 1024 | scalar | 6040.70 | 1.36 | 1.70 |
| 1536 | avx512f | 1053.12 | 11.67 | 26.25 |
| 1536 | python | 5345002.95 | 0.00 | 0.01 |
| 1536 | scalar | 13431.72 | 0.91 | 2.06 |
| 4096 | avx512f | 1981.87 | 16.53 | 24.80 |
| 4096 | python | 5943666.50 | 0.01 | 0.01 |
| 4096 | scalar | 22658.11 | 1.45 | 2.17 |
| 8192 | avx512f | 5082.39 | 12.89 | 20.95 |
| 8192 | python | 11790977.50 | 0.01 | 0.01 |
| 8192 | scalar | 53821.72 | 1.22 | 1.98 |

## AVX-512F speedup

| n | Over scalar C | Over Python |
|---|---|---|
| 256 | 8.68× | 900.22× |
| 1024 | 10.08× | 1419.81× |
| 1536 | 12.75× | 5075.42× |
| 4096 | 11.43× | 2999.01× |
| 8192 | 10.59× | 2319.97× |

## Raw wall times

The five batch totals are integer nanoseconds in measurement order. Each
batch repeats the transform the stated number of times. All backends agreed
on the weighted sum `sum((i+1) * output[i])` after every batch.

| n | Backend | Repetitions | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Weighted sum |
|---|---|---|---|---|---|---|---|---|
| 256 | avx512f | 65536 | 9685624 | 9744182 | 9406065 | 8486442 | 9376919 | -3410304 |
| 256 | python | 256 | 33179833 | 33076321 | 31179314 | 27604373 | 37956083 | -3410304 |
| 256 | scalar | 65536 | 88276832 | 82839035 | 78319662 | 81667517 | 76896502 | -3410304 |
| 1024 | avx512f | 16384 | 10809435 | 11555184 | 9211148 | 9036380 | 9814853 | -8005120 |
| 1024 | python | 64 | 43779193 | 62782440 | 76756415 | 54434407 | 46360877 | -8005120 |
| 1024 | scalar | 16384 | 93840567 | 95141973 | 98970899 | 106441420 | 108095598 | -8005120 |
| 1536 | avx512f | 10922 | 11502127 | 11832064 | 11573803 | 10901437 | 11122823 | -41826560 |
| 1536 | python | 42 | 144110848 | 208296884 | 224490124 | 229299440 | 225874298 | -41826560 |
| 1536 | scalar | 10922 | 164881855 | 157955582 | 146701290 | 134381699 | 136653524 | -41826560 |
| 4096 | avx512f | 4096 | 8117752 | 8934761 | 7799431 | 8430605 | 7742241 | -449353728 |
| 4096 | python | 16 | 97993470 | 92260257 | 95098664 | 95775731 | 94717621 | -449353728 |
| 4096 | scalar | 4096 | 118963912 | 92807622 | 92440657 | 89802214 | 92977593 | -449353728 |
| 8192 | avx512f | 2048 | 10299200 | 10659616 | 9973941 | 10527966 | 10408731 | -4673581056 |
| 8192 | python | 8 | 91002759 | 97068205 | 97924512 | 94327820 | 88209549 | -4673581056 |
| 8192 | scalar | 2048 | 170805076 | 182718111 | 108639600 | 108082407 | 110226892 | -4673581056 |
