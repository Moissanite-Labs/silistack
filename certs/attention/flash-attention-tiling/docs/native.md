# Exact base-two integer engine

## Domain and stream format

`build/attention --stream` reads one or more cases from standard input until EOF.
Use whitespace-separated decimal integers with at most eight digits each.
Each header gives `n d dv br bc causal`, followed by three row-major matrices
`Q[n,d]`, `K[n,d]` and `V[n,dv]`.

| Field | Allowed range |
| --- | --- |
| Sequence length `n`, tile sizes `br`, `bc` | 1 to 512 |
| Score width `d`, value width `dv` | 1 to 256 |
| `causal` | 0 for all keys, 1 for keys through the query position |
| Q, K entries | $[-2^{20}, 2^{20}]$ |
| V entries | $[-2^{16}, 2^{16}]$ |
| Active score span per row | $\max s - \min s \le 32$ |

Every case emits one line per query in input order. Fields are the maximum
$m$, scaled denominator $z$, the $d_v$ entries of $u$, then all active
scores in increasing key order. For $s_j=Q_i K_j^T$,

$$
m=\max_j s_j,\qquad z=\sum_j 2^{32+s_j-m},\qquad
u=\sum_j 2^{32+s_j-m}V_j,\qquad O_i=u/z.
$$

The parser checks dimensions and entries. The dense pass checks the score
span before calling any tiled kernel. Malformed or empty input, a violated
bound or a disagreement between implementations gives a nonzero exit.

## Arithmetic proof

Any partial dot product has magnitude at most $256\,2^{40}=2^{48}$.
The dense oracle materializes the scores, sets $a=\min_j s_j$, accumulates
using $2^{s_j-a}$ and multiplies both sums once by $2^{32-(m-a)}$.
All exponents are integers in $[0,32]$. Denominators are at most
$512\,2^{32}=2^{41}$. The sum of absolute weighted terms per value
coordinate is at most $512\,2^{32}2^{16}=2^{57}$. These bounds include
the dense rescaling and all signed partial sums.

The tiled algorithm stores the displayed state per block. To change a block
maximum from $m_b$ to $M\ge m_b$, divide both sums by $2^{M-m_b}$.
Each contributing power contains this factor because
$32+s_j-m_b=(M-m_b)+(32+s_j-M)$ and $32+s_j-M\ge0$.
The division is exact even after cancellation. Set $M$ to the larger
maximum and add the two rescaled states. This preserves the displayed
formula by induction for every positive tile width, including tails.

A causal query tile ending at exclusive index $e$ skips key tiles starting
at $j\ge e$. In an intersecting tile, row $i$ computes only $j\le i$.
An untouched score slot retains the sentinel `INT64_MIN`, outside the
score domain. Separately, the oracle counts skipped tiles per query tile
as $\lfloor(n-1)/B_c\rfloor-\lfloor(e-1)/B_c\rfloor$.

## Implementations and checks

On x86-64, runtime CPU feature checks select every available implementation.
Per-function targets isolate AVX2 and AVX-512F instructions. Other platforms
use scalar C. The vector kernels widen signed 32-bit factors into four or
eight 64-bit products, sum in 64-bit lanes, and use shifts for weighted
values. Scalar loops cover remaining coordinates. Maxima and denominators
are scalar in all paths. AVX-512F uses arithmetic right shifts on signed
numerators. AVX2 flips the sign bit, shifts logically, then subtracts the
shifted bias. Scalar code adds a bias of $2^{57}$ before shifting and
subtracts the shifted bias afterwards. Its largest intermediate is at
most $2^{59}$.

`--check` covers seven shapes, both masks, three tile heights and every
tile width from 1 through $n+1$. A final case attains both signed numerator
extrema. Pair and skip totals include each case once. Every
backend must match all active and masked score slots, counters, maxima,
denominators and numerator coordinates. Equality of each `int64_t` implies
zero differing bits. The stream check also compares the returned integers
with an independent rational computation in Python.

Ten mutations run per available backend. A translated dot product leaves
the span unchanged and adds at most one to its bound. Lowering a weight
exponent cannot increase the absolute term bound. Swapping the two
numerator shifts can introduce rounding, but a floor division by any
positive integer cannot increase an integer's magnitude. Consequently
even these faulty partial sums stay within $2^{57}$. Seven more tests
corrupt the pair count, skip count, masked slot, active score, maximum,
denominator and final numerator coordinate after computation. Each test
requires rejection for its specific field.

## Timing

`make bench` runs a single thread with $n=256$, $d=d_v=128$, $B_r=16$,
$B_c=32$ and the inclusive causal mask. The fixed inputs combine signed
row offsets, a score span up to 32 and alternating signed values. Automatic
vectorization is disabled for the scalar baseline and explicit intrinsics
remain enabled. A verified warm-up precedes nine rounds per stage. Backend
order rotates each round. A monotonic clock times three calls as a group.
The comparison with the oracle runs outside the timed region after each group.

- **score** computes and writes the active score matrix.
- **state** reads precomputed scores and runs the online reduction.
- **fused** computes both stages using tile scratch space without recording
  the score matrix.

Times are median milliseconds per call. Each speedup divides the scalar
median by the backend median for the same stage. Memory traffic differs
between stages, so separate timings need not add up to the fused timing.
Results depend on the host, compiler and concurrent system load.
