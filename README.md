# Pipeline-parallel schedule certificates

Four ranks running eight microbatches take 33 time units under GPipe or
1F1B. Splitting the backward pass into the activation gradient B and weight
gradient W cuts that to 27. At the same work per rank, H2 eliminates every
gap between a rank's first and last operations. The last rank still starts
three ticks after the first.

| Schedule | Makespan | Idle fraction | Peak saved activations by rank | P2P messages |
|---|---:|---:|---|---:|
| GPipe | 33 | 3/11 | 8, 8, 8, 8 | 48 |
| 1F1B | 33 | 3/11 | 4, 3, 2, 1 | 48 |
| Interleaved 1F1B, two chunks | 57/2 | 3/19 | 11/2, 9/2, 7/2, 5/2 | 112 |
| ZB-H1 | 27 | 1/9 | 4, 4, 4, 4 | 48 |
| ZB-H2 | 27 | 1/9 | 7, 7, 7, 7 | 48 |

The table uses unit F, B and W costs, equal-sized activations, instantaneous
communication and a single flush. Peaks are in full-stage units. Message
counts include both directions. The [proofs](PROOFS.md) cover positive
integer costs and give explicit clocks and lower bounds.

## Reproduce

Use Python 3.9 or later, Make, sha256sum and a C11 compiler with target
attributes, vector extensions, AddressSanitizer and UndefinedBehaviorSanitizer.
The Python code uses only the standard library.

~~~sh
make check
python3 -I -B verify.py table Interleaved 4 8 --chunks 2
python3 -I -B verify.py table ZB-H2 4 7 --ticks 2 1 2
~~~

`make check` sets `OMP_NUM_THREADS=1`, checks the manifest and replays the
corpus under `-I -B`, `-I -O -B` and `-I -B -W error`. It runs the native
checks in optimised and sanitised builds, then benchmarks the packed kernels.
`make generate` rewrites all three datasets and `SHA256SUMS` deterministically.
`make bench` repeats the optimised benchmark after checking its inputs.

## What the clocks certify

The rows in [schedules.jsonl](data/schedules.jsonl) contain
`[stage, microbatch, op, start, end]` events. Indices start at zero.
Each rank runs at most one operation at a time. Logical stage $s$ belongs
to rank $s\bmod p$. Integer clocks use $v$ ticks per time unit, one chunk
activation costs $1/v$ of a full stage, and an activation lives from F start
to W completion. The verifier checks complete coverage, the dependency edges,
the rank order and the earliest legal start of every event.

* **GPipe and 1F1B.** At $m\ge p\ge2$ both leave $(p-1)(T_F+T_B+T_W)$ idle
  time per rank. Their bubble fraction is $(p-1)/(m+p-1)$. GPipe reaches
  $m$ live inputs. Rank $r$ in 1F1B reaches $p-r$, a peak saving of $m/p$
  on the first rank.
* **Interleaving.** For $p\mid m$, idle time falls by a factor $v$.
  The new idle fraction is $(p-1)/(mv+p-1)$. Peak memory relative to 1F1B
  is $\min(m/p,1+(p-1)/(pv))$. At $m=p$ all available chunks already fit
  in the ordinary ceiling. Each ordinary rank boundary carries $v$ times
  the messages. Including the $v-1$ wraparound boundaries gives total
  amplification $(pv-1)/(p-1)$.
* **Zero-Bubble.** H1 and H2 release B before W. At unit costs the isolated
  makespan is $3m+p-1$, the idle fraction is $(p-1)/(3m+p-1)$, and the
  last rank's startup accounts for the entire excess over $3m$. H2 has
  zero internal idle exactly when $m\ge2p-1$. With unequal costs this also
  requires $T_B\le T_F$ and $T_F+T_B\le2T_W$.

## Gradients and throughput

[Gradient replay](gradients.py) follows the actual F, B and W order of each
schedule through a linear chain with quadratic loss. Every flushed result
agrees exactly with a separately derived batch gradient. The
[obstructions](data/obstructions.jsonl) show what changes when a stage
updates early. At depth $d=p-1-r$, put $z=1-d/(2p)$. A probe reading the
new weight produces squared gradient error $(1-z)^2+(p-1)(1-z^2)^2$.
A probe that saved the original version still gives zero.

For 64 inputs, reverse GPipe accumulation gives binary32 `0x40f80000`
and FIFO 1F1B gives `0x00000000`. Both rational sums equal $31/4$ and both
scaled integer reductions give 62.

The [imbalance cases](data/imbalance.jsonl) put the slow stage at every
rank. Scaling its entire service time by $1+\alpha$ limits the relative
throughput to $1/(1+\alpha)$ even with split backward. Scaling F alone
gives $L/(L+\alpha T_F)$ for $L=T_F+T_B+T_W$.

## Verification scope

[Schedule construction](schedules.py) uses a dependency graph.
[Certificate checking](certificates.py) independently indexes the saved
intervals and sweeps the activation lifetimes. The 383 schedules contain
180,657 events. There are 376 closed-form checks and seven partial-group
interleaving cases checked directly. The grid includes $p=2,\ldots,8$,
$m=p,2p,4p,8p$, two to four chunks, unequal costs and H2 fill boundaries.
There are 420 heterogeneous runs and 35 staleness depths including controls.

The [C11 verifier](native/) reconstructs predecessor times from event IDs.
It packs physical ranks into eight-column tiles, checks durations, edges,
overlaps, live counts, peaks and bubble cross-products, and independently
sums natural and permuted integer gradients. The loader bounds clock and
rational fields by $2^{31}-1$ and absolute gradient sums by $2^{63}-1$.
It accepts up to 4,096 cases, one million events and 128 MiB of input.

Runtime CPU detection selects every available implementation from scalar,
AVX2 and AVX-512F. Reports must match bit for bit. Fault injections cover
both invalid inputs and damaged results. The benchmark reports median
process time across seven measurements per kernel, excluding input,
packing and comparisons. Automatic vectorisation is disabled in the
optimised build to keep the scalar baseline scalar. These timings measure
verification and reduction work only.

## Sources

The schedules draw on [Huang et al.](https://arxiv.org/abs/1811.06965),
[Narayanan et al. on interleaving](https://arxiv.org/pdf/2104.04473#page=4),
[Korthikanti et al. on activation storage](https://arxiv.org/pdf/2205.05198#page=8)
and [Qi et al. on split backward](https://arxiv.org/pdf/2401.10241#page=3).
The versioned control uses the weight-stashing convention in
[PipeDream](https://doi.org/10.1145/3341301.3359646).

[Apache License 2.0](LICENSE)
