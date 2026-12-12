# Reproducing the checks

Use a 64-bit x86 Linux machine with AVX2 and AVX-512F available to the
process, a recent GCC with its address and undefined behaviour sanitiser
runtimes, GNU Make, sha256sum and Python 3.10 or later. All Python imports
use the standard library. No data files or packages are downloaded.

```sh
OMP_NUM_THREADS=1 make check
```

The full check fails explicitly if either vector instruction set is
unavailable. The certificate checks and their mutation suite run without
the native build.

| Command | Purpose |
| --- | --- |
| `make proofs` | Verify the committed records, regenerate in memory and check every byte and digest |
| `make mutations` | Inject 41 changes to witnesses and 12 changes to the Python generators |
| `make native-check` | Build, check, sanitise, mutate, benchmark and replay the stored embeddings |
| `make bench` | Repeat the seven-trial native benchmark |
| `make regenerate` | Replace the three certificate files and their manifest after verification |
| `make clean` | Remove the native build products |

## Certificate integrity

[certificates.py](certificates.py) runs the producer and the mathematical
verifier in each of `python3 -I -B`, `python3 -I -O -B` and
`python3 -I -B -W error`. Records use integer fields and reduced rational
strings. The reader requires canonical JSON and checks record names,
coverage and all three files. The three modes must each reproduce the
same bytes in the repository, including [SHA256SUMS](SHA256SUMS).
The default check leaves the committed files untouched.

Every injected certificate or generator change must produce a different
payload. The unchanged mathematical verifier must reject it before the
digest comparison. Some geometric mutations recompute every field after
changing a vertex or the pairing. The C suite compiles six faulty kernels
per instruction path and requires an explicit discrepancy for the
expected path and field. Compilation errors, process crashes and missing
instruction sets fail the tests. The kill rates cover these specified
faults only.

## Checking another batch

Build the native verifier and pass it one batch on standard input.

```sh
make -C native build/verify
printf '%s\n' '4 2 5  3 4  3 4  -3 -4  -3 -4' | native/build/verify --input
```

The first three integers are $K,d,q$. The next $Kd$ integers are the
rows of a matrix $X$ in row-major order. Each row must have squared
length $q^2$, so the unit vectors are $X/q$. White space separates
decimal integers. The input limit is 128 KiB and ten digits per integer
with an optional sign. Valid batches have even $4\le K\le64$,
$1\le d\le256$ and $1\le q\le2048$.

A successful run echoes the integers and appends the following values.
Here $H=XX^\top$ and the positive partner $p(i)$ exchanges rows 0 and 1,
2 and 3, and so on.

| Output in order | Integer quantity | Divisor for the spherical value |
| --- | --- | --- |
| $K^2$ Gram entries | $H_{ij}$ in row-major order | $q^2$ |
| Frame potential | $\sum_{ij}H_{ij}^2$ | $q^4$ |
| Alignment | $\sum_i 2(q^2-H_{i,p(i)})$ | $Kq^2$ for the mean |
| Off-diagonal sum | $\sum_{i\ne j}H_{ij}$ | $q^2$ |
| $K$ margins | $H_{i,p(i)}-\max_{j\ne i,p(i)}H_{ij}$ | $q^2$ |

The example ends in `10000 0 -100 50 50 50 50`. The potential is 16,
the paired loss is zero and all four margins equal two. The native
off-diagonal statistic measures centring. The [Gaussian certificate](PROOFS.md#uniformity-with-a-strictly-convex-energy)
checks the stronger uniformity objective.

## Arithmetic and coverage

The [kernels](native/kernel.c) are compiled as separate C11 objects under
strict diagnostics with `-fno-tree-vectorize`. The vector objects use
explicit [intrinsics](native/lanes.h) with `-mavx2` and `-mavx512f`
respectively. The input checks run before dispatch. Cauchy–Schwarz
bounds the sum of absolute products in any dot product by $q^2\le2^{22}$,
so every partial sum fits a signed 32-bit lane. A row sum is bounded in
magnitude by $Kq^2\le2^{28}$. A margin has magnitude at most $2^{23}$
and the alignment numerator is at most $4Kq^2\le2^{30}$.

Both even and odd lanes are widened for signed squaring. The potential
is at most $K^2q^4\le2^{56}$ and the absolute off-diagonal sum is less
than $2^{34}$. Both use 64-bit accumulators. Vector reductions may therefore
change the grouping of arithmetic without changing a bit of the result.

The [C reference](native/check.c) reconstructs the Gram matrix from squared
distances and the off-diagonal sum from the centroid. It compares every
active output word using exclusive-or. The [integer oracle](native/oracle.py)
recomputes dot products, frame potential, alignment, off-diagonal sum and
margins for all 4,096 deterministic batches and checks the Welch inequality.
The 424 shapes cover every dimension remainder modulo 16 and every
admissible row-count remainder. Cases include total collapse, antipodal
views, repeated scores and the largest supported norm.

The optimised and sanitised builds also check malformed input and
[replay 16 certificate records](tests/replay.py) with zeros inserted to
exercise scalar tails. If an anchor and its candidates give an odd row
count, the replay repeats the final negative. The maximum over negatives
is unchanged. The two population records are checked by exact enumeration.

## Timing

Eight dense batches with $K=64$, $d=256$ and $q=2048$ are checked and
warmed before measurement. Each path evaluates 512 batches per trial.
The order of the paths rotates between the seven trials. The C process
clock measures the complete arithmetic kernels, excluding generation,
validation and output. The last result of each trial is checked outside
the timed region. The fourth ordered time is the median. Each speedup is
the scalar median divided by the corresponding vector median. The build
sets `OMP_NUM_THREADS=1` and all loops are single-threaded. Floating-point
calculations are confined to formatting the timings and ratios.
