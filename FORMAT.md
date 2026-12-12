# Reading the corpus

All six files use one compact JSON record per line, sorted object keys and a
final LF. Fractions are reduced strings with a positive denominator or an
integer string when the denominator is one. Flags use integers 0 and 1.
Deadlines are inclusive. `hardware` is $[F,W,s,M]$ in tokens per second,
bytes, bytes per cached token and bytes per second, respectively.

| File | Records | Contents |
| --- | ---: | --- |
| [account](data/account.jsonl) | 84 | Prompt and batch budgets, step vectors, prefix and pair counts, FLOPs, weight traffic, intensities and ridge tests |
| [trace](data/trace.jsonl) | 37 | Finite schedules including 25 multi-arrival cases, 503 events and 822 token gaps overall |
| [frontier](data/frontier.jsonl) | 3 | Complete budget sweeps, nondominated labels, blocking and dual-SLO bounds |
| [thrash](data/thrash.jsonl) | 3 | All 50 divisor cases across three fixed workloads |
| [drift](data/drift.jsonl) | 3 | Binary32 encodings stored as unsigned integers, exact and rounded times, SLO decisions |
| [native](data/native.jsonl) | 10,180 | Integer tick oracles for 180 workload and deadline combinations |

## Accounting and timing tables

In `account`, `p`, `b` and `d` denote prompt length, chunk size and active
decoder count. `cap` limits total tokens. `bw` is $W/L$ in bytes per FLOP.
`at_ridge` tests weights alone. `compute_limited` also charges prior KV.
The `times` vector gives each step duration in seconds.

In `frontier`, `points` contains `[budget, TTFT_ticks, worst_gap_ticks]`.
Divide ticks by `hz` to recover seconds. `frontier` lists all nondominated
budgets. `choice` designates the joint schedule compared against `budget=p`.
`speedup` is the ratio of baseline to chosen worst gap. `overhead` is the
fractional TTFT increase. `deadline` and `slo` bound TTFT and gap, respectively.
The [proofs](PROOFS.md) define the static KV charge and blocking statistics.

In `thrash`, `outputs` is the number of decode steps per initial stream.
Each entry in `table` gives budget, transferred prefix tokens, prefix transfer
seconds, TTFT, makespan and processed tokens per second, in that order.

## Trace semantics

`active` lists pairs of initial KV length and remaining outputs. These streams
have just emitted at time zero. `arrivals` lists triples of arrival time,
prompt length and requested outputs, including the first. IDs start at zero,
first for active streams and then for prompts in arrival order. Ties retain
list order. The scheduler observes arrivals at step boundaries and advances
to the next arrival if idle. At most one prompt runs per step.

| Policy | Admission at each step |
| --- | --- |
| `prefill` | Serve the oldest waiting prompt exclusively in full. If none is ready, serve all live decoders. |
| `decode` | Serve every live decoder. Once none remain, serve the oldest waiting prompt in full. |
| `chunk` | Serve every live decoder and give the oldest ready prompt the minimum of its remaining length, `budget` and spare capacity. |

Each event is `[start, end, decoder_ids, prompt_id, size, tokens, kv]`.
Decoder IDs are sorted. A decode-only step has prompt ID −1 and size zero.
`kv` includes the pre-step contexts of served decoders and the prior prefix
of the prompt being advanced. Each emitted decode token adds one to its
stream's context. The last prefill step emits the prompt's first token.
Its next decode begins with context length $P+1$.

`ttft` measures elapsed seconds from each arrival through that first emission.
`itl` stores consecutive emission gaps by stream ID. `worst` is their maximum.
`violations` counts individual gaps strictly exceeding `slo`. Every schedule
runs until all requests finish.

## Native rows

Each row contains 16 integers in this order.

```text
[P,D,a,w,k,TTFT_cap,gap_cap,B,linear,kv,TTFT,worst,TTFT_ok,gap_ok,both_ok,impossible]
```

The tick cost is $\max((D+b_i)a,w+ikB)$ for zero-based chunk $i$.
Each group uses identical first seven fields with $B=1,\ldots,P$.
`impossible` is one throughout a group exactly when no budget meets both limits.

The accepted input range is $1\le P\le256$, $1\le D\le128$,
$1\le a,w,k\le65536$ and caps in $[0,2^{40}]$. All multiplicands fit
in 32 bits, so the vector kernels multiply the low 32-bit halves into
64-bit products. Step times are at most $384\cdot65536$ and sums at most
$256\cdot384\cdot65536$. All accumulators, comparisons and results use
64-bit lanes. Incomplete batches use empty lanes, excluded from comparison.

The separate C grid adds 2,051 profiles. The checker compares 1,691,138
individual step times per engine across both grids as well as token totals,
transfer totals, elapsed times, peaks and flags. Mutations include swapping
steps while preserving the aggregate time and maximum. The benchmark includes
the cost of writing the step times.
