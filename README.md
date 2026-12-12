# Chunked prefill and decode latency

This repository checks how a prompt token budget changes time to first token
(TTFT) and the longest gap between successive outputs (TPOT here means P100
inter-token latency). The inputs are synthetic. All latency claims follow from
a two-resource Roofline model. The native benchmark measures the verifier.

## Results

With four active decoders, a 252-token chunk puts 256 tokens in each iteration.
The weight-only compute ridge is 250 tokens. Each row compares this schedule
with a single iteration containing the entire prompt and four decodes.

| Prompt tokens | Chunks | TTFT, seconds | Fractional TTFT increase | Worst gap, seconds | Gap reduction factor |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,260 | 5 | 5/4 | 1/79 | 1/4 | 4.9375× |
| 2,268 | 9 | 9/4 | 1/71 | 1/4 | 8.875× |
| 4,284 | 17 | 17/4 | 1/67 | 1/4 | 16.75× |

Each choice lies on its exact Pareto frontier, with under 1.5% extra TTFT
and zero idle compute time during prefill. The sweep covers all 7,812 integer
budgets and finds 34 nondominated choices. A separate event replay charges
the growing KV histories of the decoders and reproduces the three comparisons.

Three qualifications matter when applying these numbers.

- A prefix read once per chunk costs one transfer per cached token. Multiplying
  by the number of queries counts cross-chunk attention pairs.
- A decoder with an output gap spanning a long, indivisible prefill must wait
  through that iteration. A scheduler can defer prefill until all decoders finish,
  at the cost of a later first token.
- A token budget bounds compute time. The KV and weight transfers must also
  fit the latency limit. For a 32-token example the second chunk takes
  $111/43$ seconds, exceeding a compute budget of $18/7$ seconds.

See [derivations and witnesses](PROOFS.md) for the closed forms, dual-SLO
lower bound, bandwidth crossover and binary32 deadline reversals.

## Run

Use Python 3.10 or later, Make, a C11 compiler with target attributes and
address and undefined-behavior sanitizers, and the standard Unix checksum and
comparison tools. The build was tested on 64-bit Linux. No packages, downloads,
accelerator or model weights are needed.

```sh
make check
make bench
```

`make check` uses one thread. It checks [SHA256SUMS](SHA256SUMS), regenerates
the data under `build/`, compares every byte, runs the Python verifier with
`-I -B`, `-I -O -B` and `-I -B -W error`, then checks optimized and sanitized
native builds. `make regen` replaces the checked-in data. `make clean` removes
build products.

## Verification paths

- [Producer](python/generate.py) writes rational strings and integer tables.
  It uses a closed form for the static sweep and an integer clock for traces.
- [Python verifier](python/verify.py) imports no producer code. It reconstructs
  traffic, schedules and SLO decisions, checks the frontiers by grouping equal
  gaps and reproduces binary32 rounding with integers. It injects 696 corruptions
  after decoding or at the record boundary.
- [Native verifier](native/verify.c) checks 10,180 external and 263,680 internal
  budget cases against an independent arithmetic progression. The [kernels](native/engine.c)
  run scalar and, where supported at runtime, AVX2 and AVX-512F. Each lane
  represents one workload. With all three engines, the suite rejects 56
  corruptions of input rows and kernel outputs.
- `make bench` reports median CPU time per budget and speedup against scalar.
  Seven rounds rotate engine order. Each timed run repeats the same batch of
  eight workloads 2,048 times at all 256 budgets. Comparison and file I/O
  are outside the timer.

[Data formats and replay rules](FORMAT.md) · [Apache-2.0](LICENSE)
