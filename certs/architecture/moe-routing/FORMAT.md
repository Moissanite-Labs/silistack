# Interfaces and evidence

Indices start at zero. Row order determines admission priority. Score
ties prefer the smaller expert ID. Column rankings break ties by token ID.

## Exact Python interface

All rational inputs in `moe_certs.routing` must have type `int` or
`fractions.Fraction`. A score matrix has one nonempty row per token and
a common expert dimension. Capacities are nonnegative integers. A
selection lists distinct expert IDs per token.

| Call | Result |
|---|---|
| `capacity(T, E, k, gamma=1)` | Exact ceiling, including zero capacity |
| `top_k(scores, k, bias=None)` | Ranked selection before clipping |
| `greedy(choices, E, C)` | Accepted rows, requested loads, rejected edge count, IDs of uncovered tokens |
| `hall(candidates, E, k, C)` | Maximum flow, chosen edges, cut subset, degrees on the subset, deficit |
| `frequencies(loads)` | Normalized request counts |
| `auxiliary(f, p)` | Expert count times the dot product of probability vectors |
| `entropy(loads)` | Pair $(M,R)$ representing $\log_2(R)/M$ bits |
| `solve(scores, k, C)` | Full-graph optimal assignment, bias, loads and both objectives |
| `verify(scores, k, C, assignment, bias)` | Recomputed equilibrium or `ValueError` on an invalid plan |
| `expert_choice(scores, C)` | The best $\min(C,T)$ token IDs for each expert |

`moe_certs.equilibrium.coordinate(scores, k, C, bias, expert)` performs
one exact dual coordinate update. `moe_certs.binary32.stability(row, bias, k)`
returns exact and rounded rank lists, the boundary gap, maximum absolute
error and a sufficient set-stability verdict. The gap is absent for $k=E$.

## Commands

`run.py solve` reads one UTF-8 JSON object from standard input. Required keys
are `scores`, `gamma` and `k`. The optional `probabilities` matrix has the
same dimensions as `scores` and nonnegative entries summing to one in
every row. It supplies $P$ directly by column averaging. No relation to
the logits is inferred. The auxiliary result uses pre-capacity choices.
Rationals are JSON integers or strings in reduced form such as `"-2/3"`.
A denominator must exceed one. `k` is a JSON integer. Duplicate keys,
unknown keys, decimals, nonfinite values and malformed inputs are rejected.

The small-instance CLI reads up to 1 MiB, allows up to 128 rows and
128 columns with $1\le k\le\min(8,E)$ and caps numerators and common
denominators at 2,048 bits per matrix. The capacity factor has the same
bit limits. The library accepts other dimensions. Prefer the native path
for large batches. If aggregate capacity is insufficient the CLI returns
the complete-graph deficit and a null equilibrium. For feasible inputs
the `independent_top_k` field exposes any difference between canonical
per-row ranking and a coordinated optimal assignment. Rational output
quantities use strings. Counts, IDs and integer parameters use numbers.

`run.py report` prints the demonstration. `run.py emit` writes its
certificate. `run.py verify` accepts that fixed problem's proof and
allows alternative tight cuts and strictly supporting prices. It prints
`ACCEPT` on success or `REJECT` with status 1 on failure. The only wire
form is 158 canonical signed decimal integers separated by single ASCII
spaces, followed by exactly one LF. Integers have magnitude at most
1,000,000. Leading zeros, explicit plus signs and negative zero are invalid.

## Certificate fields

`moe_verify(fields, n)` checks the same mathematical proof on a decoded
array of `int64_t`. It returns 1 on acceptance and 0 on rejection. It
reconstructs the instance independently. No external score matrix or
reference answer is needed. The example uses $k=1$, so the adjusted
row maximum is a complete token dual variable. The general Python
verifier uses the entire top-k sum and permits coordinated ties.

| Inclusive indices | Meaning |
|---:|---|
| 0–15 | Raw top-1 expert IDs |
| 16–23 | Requested expert loads |
| 24–39 | Hall subset membership bits |
| 40–47 | Expert degrees within that subset |
| 48–63 | Greedy accepted expert or −1 for a drop |
| 64 | Rejected request count |
| 65–72 | Column probability sums in hundredths |
| 73–74 | Reduced auxiliary numerator and denominator |
| 75–82 | Biases in units of 1/200 |
| 83–98 | Assigned expert per token after shifting |
| 99–106 | Balanced loads |
| 107–122 | Adjusted row maxima in units of 1/200 |
| 123–124 | Primal and dual objectives in units of 1/200 |
| 125–140 | Two token IDs per expert, in rank order |
| 141–156 | Expert-choice coverage by token |
| 157 | Number of uncovered tokens under expert choice |

## Native dispatch

Include [moe_routing.h](csrc/moe_routing.h) and link `build/libmoe_routing.a`.
Use the default binary32 environment with nearest-even addition and gradual
underflow. Supply row-major scores, one bias per expert and disjoint
caller-owned output arrays. `moe_route` validates the shape and backend.
A null pointer, invalid shape or unknown backend returns `MOE_INVALID`. A nonfinite
shifted score returns `MOE_NONFINITE`. A forced unsupported vector path
returns `MOE_UNAVAILABLE`. Consume outputs only after `MOE_OK`.

For $N=Tk$ the output arrays have the following interpretation.

| Array | Entries | Meaning |
|---|---:|---|
| `choice` | $N$ | Expert ID at request index $i=tk+r$ |
| `slot` | $N$ | Scatter position or `UINT32_MAX` on overflow |
| `offset` | $E+1$ | Exclusive prefix of admitted counts |
| `scatter` | $N$ | Inverse slot map padded with `UINT32_MAX` |

For expert $e$, traverse `scatter[offset[e]:offset[e+1]]`. Each stored
request index gives its token by integer division by $k$ and rank by
remainder. Counts are clipped before the prefix sum. The fill pass
preserves the original token order. The kernel uses no heap allocation
for routing buffers. The first automatic backend check reads
`/proc/cpuinfo` and checks instruction support, then caches the result.
Compile with `-DMOE_DISABLE_AVX512` to exclude the vector path.
