# Fixed-point row timings

11th Gen Intel(R) Core(TM) i9-11900H @ 2.50GHz, Linux 7.2.15-1-omarchy, logical CPU 15.
C compiler `16.2.1 20260810`, CPython 3.14.8.
`OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""`.

Each sweep covers six K records and four tile sizes. Each C batch calls the
kernel 256 times on the same data. Each Python batch calls it once.
The table gives the median of five wall-clock batch times after a warmup
sweep. Each batch ends with an exact state check outside the timer.
Each sweep time sums the measured intervals. C alternates backend order.
The scalar path uses portable C with compiler optimizations enabled.

Logical throughput counts N × (d + 1) input bytes per call under the
packed C layout. This excludes output and internal traffic. Python stores
integers as objects. These repeated-input timings include dispatch and
rescaling, excluding data generation, comparisons and certificate parsing.
They measure one fixed-point attention row with supplied logits.

Median per-sweep AVX-512F speedup vs scalar C was **3.49×**.
Median per-sweep AVX-512F speedup vs Python was **1315.68×**.

## Full sweeps in ns before dividing by calls per batch

| Mode | Calls per case | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 |
|---|---:|---:|---:|---:|---:|---:|
| scalar | 256 | 295978235 | 305688757 | 323989502 | 247397157 | 226491634 |
| avx512f | 256 | 84740125 | 91638085 | 89833112 | 68765957 | 67331349 |
| python | 1 | 435511354 | 320453547 | 322027908 | 388324340 | 434728347 |

## Median batch times and logical throughput

| N | d | B | scalar ns | GB/s | avx512f ns | GB/s | python ns | GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 64 | 16 | 1208788 | 3.5241 | 335201 | 12.7083 | 1667396 | 0.0100 |
| 256 | 64 | 32 | 1033232 | 4.1228 | 360069 | 11.8306 | 1530385 | 0.0109 |
| 256 | 64 | 64 | 985291 | 4.3234 | 402585 | 10.5812 | 1383384 | 0.0120 |
| 256 | 64 | 128 | 783458 | 5.4372 | 291770 | 14.6000 | 1422243 | 0.0117 |
| 256 | 128 | 16 | 2344380 | 3.6061 | 643452 | 13.1387 | 2375021 | 0.0139 |
| 256 | 128 | 32 | 1864907 | 4.5333 | 551279 | 15.3355 | 2742350 | 0.0120 |
| 256 | 128 | 64 | 1560582 | 5.4173 | 555770 | 15.2116 | 2809754 | 0.0118 |
| 256 | 128 | 128 | 1809885 | 4.6711 | 566859 | 14.9140 | 2716508 | 0.0122 |
| 1024 | 64 | 16 | 5167372 | 3.2975 | 1691155 | 10.0756 | 5735935 | 0.0116 |
| 1024 | 64 | 32 | 4651345 | 3.6633 | 1283456 | 13.2762 | 5759725 | 0.0116 |
| 1024 | 64 | 64 | 4648974 | 3.6652 | 1370659 | 12.4315 | 4822836 | 0.0138 |
| 1024 | 64 | 128 | 3264363 | 5.2198 | 1274408 | 13.3704 | 4874941 | 0.0137 |
| 1024 | 128 | 16 | 8322247 | 4.0634 | 2941031 | 11.4982 | 11350096 | 0.0116 |
| 1024 | 128 | 32 | 7472705 | 4.5253 | 2050610 | 16.4910 | 11104223 | 0.0119 |
| 1024 | 128 | 64 | 6507160 | 5.1968 | 1910714 | 17.6984 | 11230284 | 0.0118 |
| 1024 | 128 | 128 | 5698683 | 5.9341 | 1892173 | 17.8718 | 11257935 | 0.0117 |
| 4096 | 64 | 16 | 17965653 | 3.7938 | 6037185 | 11.2896 | 22972900 | 0.0116 |
| 4096 | 64 | 32 | 15742679 | 4.3295 | 5023029 | 13.5690 | 22057970 | 0.0121 |
| 4096 | 64 | 64 | 17310355 | 3.9374 | 4703056 | 14.4922 | 21639222 | 0.0123 |
| 4096 | 64 | 128 | 12869810 | 5.2959 | 3907295 | 17.4436 | 29938351 | 0.0089 |
| 4096 | 128 | 16 | 48656404 | 2.7800 | 9830163 | 13.7603 | 51890068 | 0.0102 |
| 4096 | 128 | 32 | 32557312 | 4.1547 | 10503493 | 12.8782 | 42740511 | 0.0124 |
| 4096 | 128 | 64 | 32379224 | 4.1776 | 9413334 | 14.3696 | 46292043 | 0.0114 |
| 4096 | 128 | 128 | 25063967 | 5.3968 | 7512595 | 18.0053 | 49556872 | 0.0107 |
