# ZeRO and FSDP sharding certificates

Sharding can reduce the optimiser state on each rank yet leave too little
time to fetch weights between microbatches. These certificates put both
constraints on the same step. All calculations use integers and exact
fractions, including the simulation of binary32 rounding.

In the [eight-rank example](data/crossover.json), a rank has 5 MiB for
resident state and saved activations. With deferred gradient reduction at Stage 3,
memory requires at least five microbatches. The communication budget
allows at most three. Checkpointing cuts the saved activations per sample
from 64 KiB to 16 KiB and adds recomputation. **Two, three or four
microbatches then satisfy both bounds.**

## State and traffic

Let $P$ be the parameter count and $N$ the number of ranks. Each FP16
or BF16 weight and gradient occupies two bytes. AdamW stores a master
weight and two moments in FP32, adding twelve bytes. The table gives ideal
resident bytes per rank before padding, temporary buffers and activations.

| Stage | Sharded state | Bytes per rank | Reduction as $N$ grows | Ring legs per step with one microbatch |
| --- | --- | ---: | ---: | ---: |
| 0 | None | $16P$ | 1 | 2 |
| 1 | Optimiser | $4P+12P/N$ | approaches 4 | 2 |
| 2 | Optimiser and gradients | $2P+14P/N$ | approaches 8 | 2 |
| 3 or fully sharded FSDP | All three | $16P/N$ | exactly $N$ | 3 |

One ring leg sends $P(N-1)/N$ elements per rank. At two bytes per
element, that is $U=2P(N-1)/N$ bytes. Full sharding with a second weight
gather costs $3U$ against $2U$ for the other stages. The ratio is exactly
$3/2$ for $N\geq 2$. A single rank sends nothing.

With $K$ microbatches, full sharding uses $3K$ legs if every pass fetches
weights and reduces gradients. Deferring reduction gives $2K+1$. Holding
the full weights as well brings the count down to two. Stage 2 can also
use two legs by synchronising once at the end. Both strategies require
space for the accumulated gradients.

## What the checks establish

| Evidence | Theorems | Counterexamples | Coverage |
| --- | ---: | ---: | --- |
| [Accounting](data/accounting.json) | 6 | 2 | Memory, monotonicity, limits, ring volume, link placement and aligned shards |
| [Crossover](data/crossover.json) | 4 | 2 | Accumulation, bandwidth, activation storage and the minimum batch for overlap |
| [Rounding](data/rounding.json) | 1 | 1 | Four ring orders, a balanced tree and 120 fixed-point reductions |

The [derivations](PROOFS.md) distinguish a fixed batch per step from a
fixed microbatch size. They also explain why two reduction orders can
produce different binary32 words even when all recipients of a reduced
chunk agree.

## Reproduce the results

The [build instructions](RUNNING.md) cover the offline check, regeneration
and timing. The complete **check** target verifies every certificate in
three interpreter modes, reproduces the [digest list](SHA256SUMS), runs
address and undefined behaviour checks, and tests deliberate errors.

The [C11 kernels](native/formula.h) compute 15 words for each of 8,195
rank counts. Each available scalar, AVX2 and AVX-512F path must agree
with the independent oracle on all 7,867,200 bits and with every other
path. The benchmark reports the median of seven single-threaded CPU
times. It measures verification work. Network and accelerator timings
are inputs to the analysis.

WEIGHTS=0

[Apache-2.0 licence](LICENSE)
