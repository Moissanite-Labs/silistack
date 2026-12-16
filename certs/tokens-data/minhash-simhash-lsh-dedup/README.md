# Exact certificates for MinHash, SimHash and banded LSH

In a deduplication index based on locality-sensitive hashing (LSH), the
signature determines which documents look alike. The band layout determines
which pairs reach the final comparison. This repository checks both decisions
with exact counts, then tests the scalar, AVX2 and AVX-512F implementations
against those counts.

[Reproduce the checks](BUILD.md) · [Follow the proofs](THEORY.md) · [Kernel interface](native/kernels.h)

## Choosing a band layout

Suppose 1,000 pairs have row match probability at least $9/10$ and up to a
million other pairs have probability at most $1/10$. We want at least 99%
recall for each near pair and at most ten spurious candidates in expectation.
Assume independent rows within each signature comparison.

Of the 280 layouts with at most 64 rows, six meet both targets. The shortest
uses **seven bands of six rows**. It misses fewer than five near pairs and
admits fewer than seven unrelated pairs in expectation. The bounds hold even
when pairs share documents. Each candidate still needs a final comparison.

For $b$ bands of $r$ rows, a pair with row match probability $s$ becomes a
candidate with probability

$$
P_{b,r}(s) = 1 - (1 - s^r)^b.
$$

The choice of width matters. With 32 bands of one row, a similarity of $1/5$
already gives a candidate probability above 99%. With 32 bands of 32 rows,
even a similarity of $4/5$ gives a probability below 10%.

## What the evidence covers

| Certificate | Coverage | Independent check |
| --- | --- | --- |
| [MinHash](certificates/minhash.json) | 21,343 ordered pairs of non-empty subsets across universes of size 1 to 7 | Compare 84,268,873 permutation outcomes with first-token counts and exact Jaccard fractions |
| [SimHash](certificates/geometry.json) | 33,372 ordered pairs across 17 regular polygons and three spatial probe families | Recover signs from symmetry and check 786 mean Hamming distances |
| [Banding](certificates/banding.json) | 1,344 probabilities, 49 inflection points and 315,530 binary match patterns | Count accepted patterns by inclusion and exclusion, then check the derivative signs |

For MinHash, the fraction of equal rows estimates Jaccard similarity $J$
with variance $J(1-J)/k$ for $k$ independent permutations. A small modular
family of bijections already breaks unbiasedness, giving $7/20$ where
$J=1/3$.

For SimHash, the collision probability is one minus the fraction of probes
that separate the inputs. On the regular polygons that fraction equals
the angle divided by $\pi$. In three dimensions the certificate measures
separation under the specified finite distribution of planes.

Two term-frequency examples show why the choice of metric matters. Documents
with identical token sets can have cosine similarity below $1/100$. A
shared frequent token and disjoint tails can give cosine similarity above
$99/100$ with Jaccard similarity only $1/21$.

## When a positive probability vanishes

At $s=1/2$, $r=26$ and $b=64$, binary32 rounds $1-2^{-26}$ to one.
The usual expression then returns zero. The exact probability implies
**between nine and ten expected candidates per ten million such pairs**.
The loss occurs in the subtraction. The small power itself is representable.

The proofs use integers and rational numbers throughout. A separate
hardware test reproduces the rounding failure. The native checks compare
every output bit for 32-bit and 64-bit MinHash rows and for 64-bit and
256-bit SimHash signatures. They cover 16,384 deterministic corpora, plus
the signatures and binary patterns derived from the certificates.

The repository contains all inputs and requires no downloads to run the
checks on a suitably equipped system. `WEIGHTS=0`. [Apache-2.0 licence](LICENSE).
