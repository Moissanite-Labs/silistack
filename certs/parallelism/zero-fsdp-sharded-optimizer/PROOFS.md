# Derivations and scope

These calculations use the partitioning stages and collective schedules
in [ZeRO, sections 4 and 7](https://arxiv.org/pdf/1910.02054) and the
sharding and replication groups in [FSDP, section 3.2](https://arxiv.org/pdf/2304.11277).
The equations below specify the complete model used by the certificates.
Every quantity is an integer or a rational number.

## Resident state

Let $P=\Psi>0$ count parameters and $N=N_d\geq1$ count ranks.
The [state ledger](proofs/accounting_generate.py) records byte widths
and the first stage at which each component is partitioned. FP16 or BF16
weights and gradients take two bytes each. With mixed-precision AdamW,
the FP32 master copy and two FP32 moments take four bytes each. Step
counters, temporary workspaces and activations fall outside this ledger.

For stage $s$, let $a_s$ be the replicated bytes per parameter and $b_s$
the sharded bytes per parameter. The pairs in order are $(16,0)$,
$(4,12)$, $(2,14)$ and $(0,16)$. With perfectly divisible shards,

$$
M_s(N)=P(a_s N+b_s)/N,\qquad R_s(N)=M_0/M_s=16N/(a_sN+b_s).
$$

The [accounting verifier](proofs/accounting_verify.py) checks the
coefficients after clearing the positive denominators. At fixed $N$,
moving from one stage to the next saves $cP(N-1)/N$ bytes, with
$c=12,2,2$ respectively. At fixed stage, adding one rank saves
$b_sP/[N(N+1)]$. These signs establish monotonicity, including equality
at a single rank across stages and constant storage at Stage 0.

For $a_s>0$, the gap below the limiting reduction is

$$
\frac{16}{a_s}-R_s(N)=\frac{16b_s/a_s}{a_sN+b_s}.
$$

Stages 1 and 2 have positive gaps $48/(4N+12)$ and $112/(2N+14)$.
They approach factors of four and eight from below. At Stage 3 the
replicated coefficient vanishes, so $R_3(N)=N$ exactly.

## Ring traffic and locality

We count **bytes sent per rank**, once per directed transfer. Counting
received bytes as well would double both sides. Let $Q=2P$ bytes be one
weight or gradient tensor. A ring AllGather or ReduceScatter consists of
$N-1$ rounds, each sending $Q/N$ bytes. Write $U=Q(N-1)/N$ for one
leg. Ideal fractional volumes are averages. Physical equal shards use
the padded size below.

| Schedule | Ordered legs | Sent bytes |
| --- | --- | ---: |
| Stage 0 | ReduceScatter and AllGather of gradients, together an AllReduce | $2U$ |
| Stages 1 and 2 | ReduceScatter of gradients, update on owners, AllGather of updated weights | $2U$ |
| Stage 3 with resharding | Forward and backward AllGather of weights, then ReduceScatter of gradients | $3U$ |

Stage 1 can hold the full gradients locally before the scatter. The
two-leg schedule assumes each owner updates just its own slice. Stage 3
releases the gathered weights after the forward pass. Bucketing may
split a leg into many calls. The count measures full-tensor equivalents.

In **elements**, the two volumes are $2\Psi(N-1)/N$ and
$3\Psi(N-1)/N$. In bytes replace $\Psi$ by the payload size $Q$.
For $N>1$ their ratio is $3/2$. At $N=1$ both are zero and the ratio is
undefined. The shorthand $2\Psi$ elements for one synchronisation omits
the finite-ring factor. It is exact as a count of logical tensor passes
or as the large-ring limit.

### Replication and hybrid sharding

Take $H$ hosts with $S$ ranks each, so $N=HS$. The bytes below are
per-rank means. A flat ring may load individual links very unevenly.

| Placement | Within hosts | Between hosts | Resident bytes |
| --- | ---: | ---: | ---: |
| Flat `no_shard` ring with $e$ external edges | $2U(N-e)/N$ | $2Ue/N$ | $16P$ |
| Hierarchical `no_shard` | $2Q(S-1)/S$ | $2Q(H-1)/(SH)$ | $16P$ |
| Hybrid sharding (HSDP) | $3Q(S-1)/S$ | $2Q(H-1)/(SH)$ | $16P/S$ |

In a flat ring every directed edge carries $2U$. Grouping ranks by
host gives $e=H$ if $H>1$, and zero otherwise. With two hosts, two
ranks each and a 64-byte tensor, each rank sends an average of
48 bytes locally and 48 between hosts in the grouped ring. Alternating
the hosts puts all 96 bytes on external links. A rank count alone cannot determine this
split.

Both hierarchical schedules reduce a shard within each host and perform
an AllReduce of $Q/S$ bytes across corresponding ranks on the $H$ hosts.
The replicated schedule gathers the reduced shards locally. The hybrid
schedule instead gathers weights locally twice and scatters gradients
once. The hierarchical replicated volumes sum to $2U$. Hybrid sharding
adds exactly $Q(S-1)/S$ local bytes. The verifier traces each directed
edge on seven meshes with both aligned and unaligned payloads.

## Padding

Require a shard length divisible by $A\geq1$ elements. The allocation
grain across ranks is $g=NA$. The least admissible length above or
equal to $P$ is $g\lceil P/g\rceil$. Euclidean division gives

$$
d=(-P)\bmod g,\qquad 0\le d\le g-1.
$$

For $t$ tensors, separately padded lengths waste at most $t(g-1)$
elements. Flattening first needs at most $g-1$. The difference between
the two allocations is a non-negative multiple of $g$, strictly less
than $tg$. Packing therefore saves at most $t-1$ whole blocks.
Lengths congruent to one attain the individual padding bound. For
$t\le g$, packing $t$ unit tensors saves $t-1$ blocks.

With the same padded layout for all five state arrays, full sharding
adds $16d/N$ resident bytes per rank. The three sends together cost
$6(P+d)(N-1)/N$ bytes. One parameter on eight ranks with unit alignment
needs seven padding elements, so every rank still reserves 16 bytes.
The ideal eightfold saving disappears.

## Accumulation and bandwidth

Suppose one step processes $T$ local samples in $1\le K\le T$
non-empty microbatches. A deferred reduction, often called
`no_sync`, keeps full gradients until the last microbatch. Pinning
keeps gathered weights through every forward and backward pass.
A retained tensor replaces its shard and adds $Q-Q/N=U$ bytes.
These are static reservations even when $K=1$.

| Policy | Weight gathers | Gradient scatters | Total legs | State reservation |
| --- | ---: | ---: | ---: | ---: |
| Stage 2, deferred | 1 after update | 1 | 2 | $M_2+U$ |
| Stage 3, release after each pass | $2K$ | $K$ | $3K$ | $M_3$ |
| Stage 3, deferred | $2K$ | 1 | $2K+1$ | $M_3+U$ |
| Stage 3, pinned | 1 | $K$ | $K+1$ | $M_3+U$ |
| Stage 3, pinned and deferred | 1 | 1 | 2 | $M_3+2U$ |

The [schedule checks](proofs/crossover_verify.py) verify the base case
and number of extra legs per added microbatch. All volumes are the leg
count times $U$. The deferred Stage 2 schedule presumes that the
implementation can buffer the full gradient and synchronise once.

Fix $N>1$, bandwidth $W>0$ in bytes per second and a whole-step compute
budget $C>0$ in seconds. In the ideal bandwidth model the excess time
of naive Stage 3 over deferred Stage 2 is $(3K-2)U/W$. Equality with
the compute budget occurs at

$$
K^*_{\mathrm{excess}}=\frac{CW/U+2}{3},\qquad
K^*_{\mathrm{total}}=\frac{CW}{3U}.
$$

The second value compares the entire naive traffic time with compute.
For either comparison the first strict violation is
$\lfloor K^*\rfloor+1$, if that integer is at most $T$. The slope
$3U/W$ is positive. Equality just meets the budget. Satisfying this
lower bound on time does not guarantee a feasible overlap schedule.

A fixed **microbatch** can give a different result. At $U/W=1/4096$
second per leg and $1/1024$ second of compute per microbatch,
the total naive communication-to-compute ratio is $3/4$ for every $K$.
There is no forced crossing when both times scale together.

## Saved activations

Let $R$ be the reservation in the table, $A_s$ the saved bytes per
sample and $J$ the available bytes after setting aside working buffers.
The largest of $K$ balanced microbatches has $\lceil T/K\rceil$ samples.
Sequential forward and backward passes release those activations before
the next microbatch. Define

$$
m=\max(0,\lfloor(J-R)/A_s\rfloor).
$$

The peak fits exactly when $Km\ge T$. If $m=0$, no partition fits.
Otherwise the minimum count is $\lceil T/m\rceil$. For an affine leg
count $aK+b$, requiring $(aK+b)U\le CW$ gives an upper bound as well.
The verifier checks every count from 1 through 96 for each policy.

The [worked case](data/crossover.json) uses $P=2^{20}$, eight ranks,
96 samples per rank, 5 MiB available and 7 GiB/s. One leg costs
$7/4$ MiB or $1/4096$ second. The ordinary step has $C=7/4096$ second,
so its naive total and excess boundaries are $7/3$ and $3$.

| Deferred Stage 3 | Saved bytes per sample | Step time | Memory condition | Traffic condition | Joint range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 64 KiB | $7/4096$ s | $K\ge5$ | $K\le3$ | empty |
| Checkpointed | 16 KiB | $9/4096$ s | $K\ge2$ | $K\le4$ | 2 through 4 |

The checkpointed profile trades recomputation for fewer saved bytes
and assumes the recomputation can reuse gathered weights. Both profiles
are explicit inputs. Retaining both tensors costs $11/2$ MiB before
activations, already exceeding the budget. The unpinned, synchronised
Stage 3 policy fits at $K=2$ in the ordinary profile.

## Arithmetic intensity

For length $L$, width $D$, local batch $B$ and sustained rate $F$
operations per second, budget $6BLD^2/F$ seconds for computation.
The roofline example charges the entire $2D^2$-byte matrix to a gather
at bandwidth $W$, with optional startup time $\tau$. For positive
dimensions and rates,

$$
\frac{6BLD^2}{F}\geq\tau+\frac{2D^2}{W}
\quad\Longleftrightarrow\quad
B\geq\left\lceil\frac{F(\tau W+2D^2)}{6LD^2W}\right\rceil.
$$

With zero startup this reduces to $B_{\min}=\lceil F/(3LW)\rceil$.
Using only the remote fraction of a ring would multiply the transfer
term by $(N-1)/N$. The verifier checks equality at the rational boundary
and the inequalities at the proposed integer minimum and its predecessor.

## Reduction order

Set $u=2^{-25}$. Four ranks contribute $(1,u,-1,u)$ to each of four
chunks. Round every binary32 addition to nearest, breaking ties towards
an even significand. A balanced tree combines the first pair and the
second pair, giving $1$ and $-1$. The root is zero. A left fold starting
at rank zero gives $1$, then zero, then $u$. Rotating the starting
rank gives final results $(u,0,u,0)$ across chunks. The differing word
is **33000000** in hexadecimal.

The [generator](proofs/rounding_generate.py) works in integer multiples
of $2^{-149}$. The [verifier](proofs/rounding_verify.py) checks exact
distances to neighbouring representable values and the parity of the
winning significand. Nine additional tests exercise ties, carry,
cancellation and the subnormal boundary. Each AllGather copies the
already reduced chunk to every rank. The witness distinguishes schedules
while preserving agreement among recipients of a given chunk.

Scaling by $2^{25}$ makes every input integral. Every internal sum is
bounded in magnitude by the sum of absolute inputs, $2^{26}+2$, which
fits in a signed 32-bit word. Integer addition is exact throughout.
Splitting every labelled subset into two ordered non-empty parts covers
all $4!\cdot5=120$ reduction orders. Each has scaled sum two, giving
the exact result $2^{-24}$ after rescaling.
