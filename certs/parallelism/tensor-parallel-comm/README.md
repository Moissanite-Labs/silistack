# Tensor-parallel communication certificates

Changing the reduction order can change which token wins. One eight-term
example gives the first token a score of **−2, 2 or 1** under three
different schedules, while the second token stays at **1/2**. Both binary32
and bf16 exhibit the flip. Accumulating the same inputs on an exact integer
grid gives **1** every time.

This repository pairs a rational Python oracle with an independent C11
implementation of sharded matrix multiplication and all-reduce. It simulates
ranks in one process. The inputs are small, deterministic matrices and
vectors. No model files, downloads or numerical packages are needed.

## Reproduce

Use Linux, Python 3.10 or newer, Make, Bash, the standard checksum tools
and a C11 compiler with address and undefined-behavior sanitizers. The
optimized build uses `-std=c11 -O3 -Wall -Wextra -Werror` and disables
automatic loop vectorization to keep the scalar baseline scalar. On x86,
the compiler must support per-function ISA targets and CPU feature checks.

```sh
make verify      # replay all 71 records with the Python standard library
make check       # checksums, native checks, three Python modes, sanitizers
make bench       # per-schedule CPU throughput and speedups
```

`make` sets `OMP_NUM_THREADS=1` and `WEIGHTS=0`. All computation is
single-threaded. `make parity` runs the oracle, native comparison and
unit tests with each of `python3 -I -B`, `python3 -I -O -B` and
`python3 -I -B -W error`. `make clean` removes the build directory.

## Exact results

| Record family | Count | Checked result |
|---|---:|---|
| Column and row projections | 13 | Zero residual on every replica |
| Ring and Rabenseifner all-reduce | 10 | Both match the direct sum and mean traffic bound |
| Sequence-parallel attention | 5 | Zero residual for all 11 queries per layout |
| Floating-point schedules | 24 | 14 strict top-1 flips relative to the exact result |
| Integer reproducibility | 10 | 968,472 scalar reductions, zero differing bits |
| Fixed-point projections | 5 | 44 layouts across five matrix shapes |
| Deliberately faulty computations or claims | 4 | Four distinct obstructions detected |

### Shard the hidden axis

For `X` of shape `m × k`, `W₁` of shape `k × h` and `W₂` of shape
`h × n`, let the ordered index lists `Sᵣ` partition the hidden axis.
Distributivity gives

$$
(XW_1)W_2 = \sum_{r=0}^{P-1} (XW_1[:,S_r])W_2[S_r,:].
$$

Each hidden coordinate contributes once. The order inside a shard can change
if both matrices follow it. The oracle checks both dense associations,
the sum of local products, and the output of both communication protocols.
It accepts arbitrary nonempty partitions, including noncontiguous indices.
The recorded rational problem has dimensions `(3, 4, 17, 5)`. A separate test
enumerates all 1,920 permutations and cuts of a five-coordinate hidden axis.
This identity covers paired linear projections in a feed-forward or
attention layer. It excludes intervening nonlinearities.

### Count transmitted words

The ring runs `P−1` rounds of reduce-scatter followed by `P−1` rounds
of all-gather. Each round reads a snapshot of the outgoing slices.
Rabenseifner's algorithm halves the retained interval at each reduction
step and doubles it on the way back. For a non-power-of-two rank count,
it first folds adjacent pairs down to a power of two and restores the
inactive ranks after the gather.

| Ranks | Mean sent words per rank / vector length | Ring sends per rank for two words per chunk |
|---:|---:|---:|
| 1 | 0 | 0 |
| 2 | 1 | 4 |
| 3 | 4/3 | 8 |
| 4 | 3/2 | 12 |
| 8 | 7/4 | 28 |

The bound assumes independent inputs, point-to-point transfers and one
uncoded partial sum per word. For each coordinate, order simultaneous
deliveries arbitrarily. By the time the first rank knows the sum, a
connected graph must link all contributors, requiring at least `P−1` sends.
Each of the other `P−1` ranks still needs a delivery. For a vector of
length `L`, the total is therefore at least `2(P−1)L` words. Dividing by
`PL` gives `2(P−1)/P`. Both schedules attain this mean in the corpus.
With equal chunks the ring also attains it on every rank. For widths
`[1,1,1,6]` the ring sends `[16,11,11,16]` words. The mean bound says
nothing about latency or physical link utilization.

### Merge attention blocks exactly

Queries stay on their ranks while key and value blocks circulate once.
Integer dot scores `s` use the rational softmax proxy `2ˢ`. A block stores
its maximum `m`, vector numerator `N = Σ 2^(s−m) v` and denominator
`D = Σ 2^(s−m)`. To merge two states, set `M = max(m₁,m₂)` and rescale
each pair `(Nᵢ,Dᵢ)` by `2^(mᵢ−M)` before adding. The quotient of the
merged numerator and denominator is invariant to the partition.

Replay checks the maximum, both rescaled sums and the quotient against
a dense unshifted calculation over the rationals. The proof is for the
stated base-2 weights. General real exponential softmax involves rounding
outside this model.

### Reproduce the token flip

Let `A = 2²⁴` for binary32 or `A = 2⁸` for bf16. Token 0 contributes
`[A,1,1,1,−A,−1,−2,1]`. Token 1 contributes eight copies of `1/16`.
Every rank folds a contiguous block left to right. Flat reduction uses
rank order. The tree pairs adjacent ranks and carries any odd tail.
The ring follows a chunk starting at rank `1 mod P` and ending at rank 0.

| Ranks | Flat score | Tree score | Ring score | Winning tokens in that order |
|---:|---:|---:|---:|---|
| 1 | −2 | −2 | −2 | 1, 1, 1 |
| 2 | 0 | 0 | 0 | 1, 1, 1 |
| 4 | 1 | 2 | 1 | 0, 0, 0 |
| 8 | −2 | 2 | 1 | 1, 0, 0 |

At `A` the next representable number is `A+2`. The midpoint `A+1`
rounds back to `A`. Grouping small terms first can preserve their sum.
The oracle rounds inputs and every addition to nearest with ties to even
using integer quotients and remainders. It preserves subnormals, merges
the two signed zeros and raises on overflow. It models finite inputs only.

The exact scores are `(1, 1/2)`. On a shared grid, integer addition is
associative and commutative whenever every partial sum fits. Bounding
the sum of magnitudes covers every subtree and permutation. The tests
use `1/16` units for signed 64-bit values and unbounded integer
accumulators in units of `2⁻¹⁴⁹` and `2⁻¹³³` for the two formats.
For each format they exhaust `1! + 2! + 3! + 4! + 8! = 40,353` labeled
rank orders. Two tokens, two grids and three schedules give 968,472
comparisons across both formats.

### Four failure witnesses

| Fault | Correct | Faulty |
|---|---|---|
| Add the row bias on both ranks before summing | `[3,4]` | `[5,1]` |
| Swap the two row shards only | `[1,7]` | `[5,2]` |
| Omit the last scatter send from rank 3 | `[1111,2222,3333,4444]` | `[1111,2,3333,4444]` |
| Claim lower mean traffic at four ranks | Minimum `3/2` | Rejected claim `5/4` |

A replicated bias belongs after the reduction. Adding it locally introduces
an extra `(P−1)b`. In the truncated ring, all four ranks agree on the
same wrong vector. Replica agreement alone cannot certify a sum.

## Native contract

[The C header](csrc/kernel.h) specifies buffer lengths, shapes and return
codes. `tp_project` takes signed 32-bit factors, positive contiguous
shard widths and disjoint row-major buffers. It computes both GEMMs with
signed 64-bit accumulators, then applies flat, tree or ring all-reduce.
`tp_verify` independently recomputes dense rows and compares every replica.
`tp_reduce` also accepts standalone signed 64-bit vectors in place.

For input magnitude maxima `A,B,C`, the kernel checks `kAB` and `hkABC`
against `2⁶³−1` before computing. A proven 32-bit hidden bound permits a
lossless narrow fast path. Wider activations use a split-word multiply.
The standalone reduction checks each lane's sum of magnitudes against
the same 64-bit limit. These conservative guards can reject inputs that
would fit after cancellation, including a lone `−2⁶³`. Binary scales add
across multiplications. The fixtures use 7, 9 and 5 fractional bits, so
each final integer represents units of `2⁻²¹`.

The comparison run exercised scalar, AVX2, AVX-512F and automatic dispatch.
All **528** projection calls and **1,936,944** reduction lanes matched
the Python oracle bit for bit at every rank. Lanes count scalar outputs
before replication. The native run uses the 64-bit grid and packs rank
permutations into separate lanes. Unsupported instruction sets are skipped
after runtime detection. Automatic dispatch picks the widest available path.

## Single-thread throughput

One run used four equal shards, `(m,k,h,n) = (32,128,256,128)` and
16,384 elements per rank for the standalone reduction. Numbers are medians
of five calibrated process CPU time samples. Each speedup uses the scalar
row for the same schedule.

| Schedule | ISA | Projection GMAC/s | Speedup | Reduction Gadd/s | Speedup |
|---|---|---:|---:|---:|---:|
| Tree | Scalar | 1.442 | 1.00× | 0.537 | 1.00× |
| Tree | AVX2 | 4.789 | 3.32× | 0.599 | 1.12× |
| Tree | AVX-512F | 8.589 | 5.96× | 0.601 | 1.12× |
| Ring | Scalar | 1.446 | 1.00× | 0.533 | 1.00× |
| Ring | AVX2 | 5.004 | 3.46× | 0.673 | 1.26× |
| Ring | AVX-512F | 8.285 | 5.73× | 0.594 | 1.11× |

Projection rates count `mh(k+n)` multiply-accumulates and include range
checks, workspace allocation and reduction. Standalone rates count
`(P−1)L` additions and include input reset, checks and replication.
Results depend on hardware and compiler. These timings measure local
computation and memory movement. They exclude network communication.

## Inspect or regenerate

[The corpus](data/certificates.jsonl) uses sorted keys and compact ASCII
JSON, one record per line. Exact fractions are reduced strings. Run
`python3 -I -B verify.py --file PATH` to check another copy. The verifier
regenerates all expected records from the defining inputs and compares
bounded lines byte for byte. It rejects even equivalent alternate
encodings. This checks the fixed corpus, without trusting a supplied
result, digest or record count.

The 35 unit tests include 148 live source mutations across projections
(30), communication (46), attention (34) and arithmetic (38). All 148
changed a probe result. The verifier rejected 710 distinct record edits
and eight stream corruptions. The C verifier detected all 1,152 single-bit
changes across the tested output replicas.

`make regenerate` rewrites the corpus. To update the distribution after
reviewing changes, stage the intended files, run `make manifest` and
stage `SHA256SUMS`. The manifest covers every tracked file except itself.
`make hashes` checks the bytes and, in a Git checkout, the file list.

Licensed under [Apache-2.0](LICENSE).
