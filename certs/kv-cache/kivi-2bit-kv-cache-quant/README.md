# Exact two-bit quantisation of the Key and Value cache

A large Key channel can change which token wins attention even when the
query gives that channel and its opposite equal weight. In the example
below the two largest entries cancel in every dot product. Their influence
on the quantisation grid remains.

Take four tokens with Keys $(M,-M,a,b)$, where $M\ge12$, and add the four
coordinates to obtain each logit.

| Token | $(a,b)$ | Exact logit | Per-channel Key grid | Per-token Key grid |
| --- | --- | ---: | ---: | ---: |
| First | $(4,-1)$ | 3 | 3 | 0 |
| Second | $(1,1)$ | 2 | 2 | $2M/3$ |
| Third | $(2,-1)$ | 1 | 1 | 0 |
| Fourth | $(3,-1)$ | 2 | 2 | 0 |

The per-channel grid preserves every entry. The per-token grid moves the
winner from the first token to the second. Its largest error on the two
small channels is $M/3-1$.

Transposing the matrix gives a Value example. Per-token grids now
reconstruct every entry exactly. With attention weights $(1,1,2,1)/5$,
per-channel grids give an output error of $(M-3)/5$ in the largest
coordinate. Each incoming Value row can be quantised on its own.

## What the certificates establish

The [seven proofs](docs/proofs.md) cover the two axis choices, the sharp
pointwise, logit and attention bounds, exact residual rows and the byte
cost of grouped storage. For groups of 32, a fully packed cache uses three
bits per element including metadata. Keeping one token in thirteen at
full precision raises the aligned cost to four bits.

The exact grid preserves both endpoints and limits each error to one
sixth of the group span. [Rounding the minimum and step](docs/metadata.md)
can move an endpoint or collapse all four codes to a single value.
For the interval $[1/3,2]$, binary16 metadata moves the top reconstruction
above 2 by $1/4096$.

## Reproducing the checks

Follow the [build and verification instructions](docs/reproducing.md).
All inputs are synthetic. The checks need no network access or trained
parameters. `WEIGHTS=0`

| Check | Coverage |
| --- | --- |
| [Rational grids and caches](data/cache.json) | 117 grid probes, eight strict reversals, four pairs of sharp bounds, 63 residual windows and 95 storage layouts |
| [Stored metadata](data/metadata.json) | One overshoot and one collapse in each of binary16 and binary32 |
| [Packed kernels](native/kernels.h) | 4,096 blocks and 205,227 signed 32-bit results per implementation |
| [Fault injection](tests/mutations.py) | 27 generator changes, 100 certificate corruptions, 15 packed data faults and [18 native source changes](native/mutate.py) |

The scalar, AVX2 and AVX-512F kernels unpack four codes per byte and
compute Key logits and weighted Value sums. The independent oracle checks
every result bit. The benchmark reports seven-trial median CPU times for
each operation and for both together.

[Apache-2.0 licence](LICENSE)
