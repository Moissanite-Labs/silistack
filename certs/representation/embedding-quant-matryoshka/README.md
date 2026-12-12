# Exact certificates for Matryoshka retrieval

How much of an embedding can you skip and still prove who wins? This
repository checks prefix rankings with rational arithmetic, demonstrates
where sign quantization and rounded cosine scores lose information, and
scores packed documents with single-threaded C11 kernels.

All examples are synthetic. `WEIGHTS=0`. Python uses only the standard
library. The native verifiers share no arithmetic, parser or generated code
with the Python implementations.

## Reproduce the checks

Use a Linux environment with Python 3.10+, Make, a C11 compiler with address
and undefined behavior sanitizers, `cmp` and `sha256sum`. No download or
installation step is needed once the source is available.

```sh
make check
make bench
```

`make check` verifies the manifest, regenerates both data files, runs the
native and portable-only tests, and runs all nine Python files under
`-I -B`, `-I -O -B` and `-I -B -W error`. The sanitizer run includes the
corrupt files. The build uses `-std=c11 -O3 -Wall -Wextra -Werror` and
exports `OMP_NUM_THREADS=1`. Run `make test` to repeat the ordinary tests
or `make sanitize` for the instrumented builds alone.

### What passed

| Check | Result per run |
| --- | ---: |
| Independent Python and C record checks | 471/471 |
| Independently reproduced cosine reversals | 2/2 |
| Python unit tests per interpreter mode | 28/28 |
| Targeted source mutations detected | 159/159 |
| Distinct corrupt files rejected by both readers | 742/742 |
| Native test dimensions, including wide sums | 531 |
| Python vs. native scores with all paths available | 46,320/46,320 |

The [record format](data/README.md) describes what each reader verifies.
The mutation suite changes one expression at a time in temporary copies of
[the certificate library](src/certificates.py). It runs the original contract
tests against each copy. Import failures stop the campaign. The corruption
suite requires a clean rejection from each reader, so a crash fails the test.

## Prefix ranking over the rationals

For widths 16, 32, 64, 128 and 256, every energy increment is a sum of
squares. The 32 energy records include zero increments. For example, the
retrieval query has squared prefix norms
`(2304, 2316, 2338, 2380, 2464) / 49`.

Let $z=x-y$ and split the score gap at width $d$. Write
$\Delta=\langle q_{1:d},z_{1:d}\rangle$ and let $a,b$ be the remaining
coordinates of $q,z$. Put $Q=\|a\|^2$ and $R=\|b\|^2$. The identity

$$
QR-\langle a,b\rangle^2 = \sum_{i<j}(a_i b_j-a_j b_i)^2 \ge 0
$$

gives a square-root-free test. If **both** $\Delta>0$ and
$\Delta^2>QR$, then $|\langle a,b\rangle|<\Delta$. The full score gap
$\Delta+\langle a,b\rangle$ is strictly positive.

To certify top-$k$ membership, check each selected document against every
outsider. Set `ordered=True` to check all pairs within the selection too.
Ties across the boundary block certification. An inconclusive result is
`None` and calls for a wider prefix or full scoring.

```python
from src.certificates import prepare_tails, prefix_topk

q = (2, 1)
docs = ((1, 0), (8, 1), (5, -1))
metadata = prepare_tails(q, docs, d=1)
winners = prefix_topk((2,), [(1,), (8,), (5,)], 2, metadata, ordered=True)
print(winners)  # (1, 2)
```

**What must already be known.** The online call takes only prefixes and
trusted squared tail norms. Computing those norms initially reads the tails.
The example builder stores one query energy and one difference energy per
unordered document pair for a given width. This costs quadratic space in
the number of documents. Bind metadata to the original vectors, their order
and the width. Individual document norms alone do not determine $R$.
The offline readers recompute claims from full coordinates. The guarantee
concerns dot products with unchanged coordinates. Renormalizing each prefix
would change the problem.

In the eight-document example the ordered top three are zero-based indices
`(1, 3, 5)`. Each row covers 15 boundary comparisons and three internal
comparisons. The last column gives the smallest $\Delta^2-QR$.

| Width | Certified | Minimum slack |
| ---: | ---: | ---: |
| 16 | 18/18 | 533024/2401 |
| 32 | 18/18 | 536977/2401 |
| 64 | 18/18 | 549441/2401 |
| 128 | 18/18 | 537744/2401 |
| 256 | 18/18 | 558009/2401 |

Across all 135 margin records, 94 pass the strict test. Seven positive
prefix gaps reverse. For an explicit inversion at width 16 take
$q=e_1+e_{17}$, $x=e_1-2e_{17}$ and $y=0$. The prefix gap is 1,
$QR=4$ and the full gap is −1. Claiming $Q=0$ would certify a false
winner and violate the squared bound on the tail contribution. Replacing
−2 by −1 gives a full tie. Replacing it by +2 keeps the winner despite
failing the test. The condition is sufficient only.

## Quantization and its limits

- **Binary.** Coordinate zero occupies the low bit, with a set bit for +1.
  Each mismatch changes a contribution from +1 to −1. Thus
  $u\cdot v=D-2h$ and $h=(D-u\cdot v)/2$. All 96 records have zero residual.
- **Ternary.** Disjoint positive and negative planes leave zeros unset.
  Count intersections with population counts. The score is
  $n_{++}+n_{--}-n_{+-}-n_{-+}$. All 96 records match direct multiplication.
- **Asymmetric.** For signed bytes $q$ and binary signs $v$, the score
  $2\sum_{v_i=1} q_i-\sum_i q_i$ has absolute value at most
  $\sum_i |q_i|\le128D$. Choosing signs to align or oppose $q$ attains
  both extremes. The 96 records include −128.
- **Rotation.** With $\mathrm{sign}(0)=+1$, orthogonal spikes
  $3e_1/7$ and $5e_2/7$ have squared distance $34/49$ and identical
  signatures. After the normalized Walsh–Hadamard transform their Hamming
  distance is $D/2$ because distinct columns are orthogonal. All 16 examples
  at widths 4, 16, 64 and 256 preserve both norms and the inner product.
  These dimensions give rational normalization. Other vectors can still
  collide after rotation.

### Two strict cosine reversals

Each document repeats a pair of positive rationals 128 times. For an all-ones
query, the squared cosine of a repeated pair $(a,b)$ is
$(a+b)^2/[2(a^2+b^2)]$. Comparing these fractions gives a strict win for
$x$ in both examples. Rounding the inputs alone reverses each comparison
even with exact subsequent scoring.

| Precision | Original cosine rounded once, $(x,y)$ | Fully rounded scores, $(x,y)$ |
| --- | --- | --- |
| binary32 | $(1,16777215/16777216)$ | $(16777215/16777216,1)$ |
| bf16 | $(1,255/256)$ | $(255/256,1)$ |

The simulation rounds inputs, products, adjacent pairwise sums in a balanced
tree, the product of squared norms, its square root and the final division.
It uses nearest with ties to even throughout. All operands stay positive
and normal. Other reduction orders and mixed precisions can behave differently.
[Python](src/drift.py) uses integer square roots and rational midpoints.
[C](csrc/check_drift.c) compares ratios by continued fractions and exploits
the repeated pairs. Both emit the same [two records](data/drift.jsonl).

## Packed search

[The C API](csrc/kernels.h) scores a contiguous corpus into signed 64-bit
outputs. Each row uses `ceil(d/8)` bytes and ignores padding. Binary scoring
counts XNOR matches and returns twice the count minus the dimension.
Asymmetric scoring handles the full signed-byte range. The API limits
$d$ to $\lfloor(2^{63}-1)/128\rfloor$ to bound every output.

On supported x86-64 builds, `EQ_AUTO` selects AVX-512F, then AVX2, then
scalar in descending order of availability. Explicit unsupported paths
return an error. AVX2 counts matching bits by nibble lookup. AVX-512F
uses shifts and masks without a vector population count extension.
The other builds use the portable scalar implementation.

The independent Python comparison covered 90 shapes, dimensions from 1 to
16,908,291 and corpora from 1 to 4,097 rows. Scalar, AVX2, AVX-512F and
automatic dispatch each matched all 11,580 integer scores, including
±2,155,807,103. Maximum absolute error was zero.

### Sample throughput

One x86-64 run, in millions of documents per second. Speedups use the
scalar row for the same workload. `make bench` warms each scan, doubles
the batch size until it takes at least 20 ms of process CPU time, and
reports the median of five batches. Each batch checks outputs against scalar.
The timings exclude packing, allocation and top-$k$ selection.

| Dimension | Documents | Score | Scalar | AVX2 | AVX-512F |
| ---: | ---: | --- | ---: | ---: | ---: |
| 256 | 1,024 | Binary | 138.769 | 164.000 (1.18×) | 151.037 (1.09×) |
| 256 | 1,024 | Asymmetric | 4.198 | 100.965 (24.05×) | 74.680 (17.79×) |
| 1,537 | 257 | Binary | 33.952 | 113.191 (3.33×) | 90.975 (2.68×) |
| 1,537 | 257 | Asymmetric | 0.670 | 18.997 (28.37×) | 13.560 (20.25×) |
| 4,096 | 4,096 | Binary | 13.489 | 58.599 (4.34×) | 48.960 (3.63×) |
| 4,096 | 4,096 | Asymmetric | 0.223 | 7.136 (32.01×) | 5.367 (24.07×) |

Dispatch chooses by instruction support. AVX2 was faster in this run.
Compiler, processor, cache residency and vector length affect the result.

## License

[Apache-2.0](LICENSE)
