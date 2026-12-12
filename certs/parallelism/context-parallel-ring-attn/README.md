# Context-parallel ring attention certificates

A causal attention row gives the same rational output in every KV shard order.
Its cost depends on where the query tokens live. This repository proves both
claims and checks finite instances of [Ring Attention](https://arxiv.org/abs/2310.01889)
and [Striped Attention](https://arxiv.org/abs/2311.09431), including a symmetric
two-chunk placement.

## Run

```sh
make check
```

Use Linux, GNU Make, `sha256sum`, Python 3.10+ with the standard library and a
C11 compiler with address and undefined-behavior sanitizers. The native build
uses per-function targets on x86 and selects supported paths at runtime.
No network access or external data is needed.

`make check` sets `OMP_NUM_THREADS=1`, checks `SHA256SUMS`, regenerates all
fixtures in memory and runs every Python script under `-I -B`, `-I -O -B` and
`-I -B -W error`. It runs strict C11 release and sanitizer builds, fault tests
and a benchmark. `make regenerate` rewrites the JSONL files and manifest.
`make clean` removes the local build.

## Exact reduction

Fix a query $i$. For $j\le i$ let $w_{ij}=a_{ij}2^{e_{ij}}$ with $a_{ij}>0$
rational and $e_{ij}$ integral. Set future weights to zero. This represents
arbitrary positive rational masses by taking $e=0$. The certificates take
masses as input and make no exactness claim about evaluating transcendental
exponentials. Values $v_j$ are rational vectors.

For any block $A$, form $S_A=\sum_{j\in A}w_{ij}v_j$ and
$Z_A=\sum_{j\in A}w_{ij}$. Merge by componentwise addition. Rational addition
gives a commutative monoid with identity $(0,0)$. The block output is
$O_A=S_A/Z_A$ when $Z_A>0$. Keep the numerator until normalization so empty
blocks require no division.

For the shifted form take $m_A$ to be the largest **visible** exponent and
$(\ell_A,N_A)=2^{-m_A}(Z_A,S_A)$. The empty state has a separate identity
tag. For two nonempty states take $m=\max(m_A,m_B)$ and compute

$$
(\ell,N)=2^{m_A-m}(\ell_A,N_A)+2^{m_B-m}(\ell_B,N_B).
$$

Multiplication by $2^m$ recovers the additive state. In any merge tree with
final maximum $M$, the powers along each leaf's path telescope to $2^{m_A-M}$.
Both $M$ and the rescaled sum are independent of grouping and order. Thus the
shifted merge is also associative and commutative, and $N/\ell=S/Z$.

At hop $h=0,\ldots,P-1$, rank $r$ visits $(r\pm h)\bmod P$. Each direction
starts locally and visits every shard once. Induction on prefixes gives the
state of the disjoint union of the visited shards for *any* permutation.
The final union contains every key, and the diagonal ensures $Z>0$.
The residual against a dense causal sum is exactly zero.

If $\min K>\max Q$ then every $j\in K$ exceeds every $i\in Q$. The tile
contributes the identity to every query. Mixed tiles retain the element mask
$j\le i$, including equality. Global token indices define the mask in every layout.

## Causal work and stalls

Let $N=PB$ and $0\le r<P$. An inclusive causal row has $i+1$ allowed pairs.
The triangular work convention charges the diagonal at half cost, giving
$i+1/2$ pair-equivalents. Every rank owns $B$ queries, so **add $B/2$ to
triangular work** to recover exact inclusive counts. Multiplication by $4d$
gives the corresponding score and value product FLOP estimate.

**Contiguous.** Rank $r$ owns $[rB,(r+1)B)$. Each of its $r$ earlier shards
costs $B^2$ and its own triangle costs $B^2/2$. Hence

$$
W_r=(r+1/2)B^2,\qquad \bar W=PB^2/2,\qquad
\frac{W_{P-1}}{\bar W}=2-1/P,\qquad \frac{W_0}{W_{P-1}}=\frac1{2P-1}.
$$

At equal compute rates with a completion barrier, the makespan overhead
approaches two. Idle capacity is $1-\bar W/W_{P-1}=(P-1)/(2P-1)$.
At eight ranks, the first rank does $1/15$ (6.67%) of the last rank's work.
**Barrier idle capacity is $7/15$ (46.67%).** The gap normalized by a full
dense budget is $(W_{P-1}-\bar W)/(PB^2)=7/16$ (43.75%). These fractions
have different denominators.

**Zig-zag.** Let $B=2H$. Assign chunks $r$ and $2P-1-r$ of width $H$ to rank
$r$. A chunk $c$ costs $(c+1/2)H^2$. The pair costs
$(r+1/2+2P-1-r+1/2)H^2=2PH^2=N^2/(2P)$. The max/min ratio is one for
every $P\ge1$. Even each remote hop has exactly two full and two empty
chunk tiles. The local hop has one full tile and two triangles. In inclusive
units the local hop gains $B/2$ on every rank.

**Striped.** Query $r+uP$ sees key $s+vP$ exactly when $v<u$ or when
$v=u$ and $s\le r$. Each shard $s$ therefore contributes $B(B-1)/2$
inclusive pairs plus $B$ if $s\le r$. Summing over all hops gives

$$
W_r^{\rm incl}=PB(B-1)/2+B(r+1),\qquad
\max W-\min W=B(P-1)=N(P-1)/P.
$$

Dividing the range by the inclusive mean $B(N+1)/2$ gives $2(P-1)/(N+1)$.
This is $O(1/N)$ for fixed $P$. Growing $P$ with $N$ can keep the skew finite.

## Transfer window and KV storage

Use positive bandwidth $D$ in bytes/s, compute rate $F$ in FLOP/s and $b$
bytes per element. A dense hop transfers one key and one value block and
performs two matrix products. For concurrent transfer and compute,

$$
T_{\rm comm}=\frac{2Bd_{\rm kv}b}{D},\qquad
T_{\rm comp}=\frac{4B^2d}{F},\qquad
T_{\rm comm}\le T_{\rm comp}\iff B\ge B^*=\frac{d_{\rm kv}bF}{2dD}.
$$

The signed margin $(T_{\rm comp}-T_{\rm comm})DF/(2B)=2BdD-d_{\rm kv}bF$
vanishes at equality. A negative margin exposes transfer time. The first
integer length that hides transfer is $\lceil B^*\rceil$. This steady-state
bound assumes independent resources and zero startup latency. Pruning or
partial tiles reduce actual compute time, so apply the time inequality again
with the work of the specific hop.

A full KV copy takes $2Nd_{\rm kv}b$ bytes per rank. Current and incoming KV
slots peak at $4Bd_{\rm kv}b$ bytes, a fraction $2/P$ of a full copy.
This counts KV buffers alone and assumes no extra retained shard.

| Ranks | 2 | 4 | 8 | 16 | 64 |
|---|---:|---:|---:|---:|---:|
| Full copy / two slots | 1 | 2 | 4 | 8 | 32 |

## Binary32 counterexamples

Take three one-token shards and query 2. The clockwise order is $(2,0,1)$
and the reverse is $(2,1,0)$. Round each product, sum and final quotient to
nearest with ties to even. Hex words below encode the normalized outputs.

| Weights in token order | Values | Exact output | Clockwise | Reverse |
|---|---|---:|---|---|
| $(2^{24},1,1)$ | $(1,0,0)$ | $8388608/8388609$ | `3f800000` | `3f7ffffe` |
| $(2^{24},2^{24},1)$ | $(1,-1,1)$ | $1/33554433$ | `00000000` | `33000000` |

In the first row, two isolated unit additions round away at $2^{24}$.
Grouping the units first retains both. In the second row the numerator
cancels to zero in one order and retains one in the other. The fixtures
include 170 drifting rows and 20 controls. Scaling the masses by 256 makes
every input integral and restores zero discrepancy in the integer reduction.

## Verification scope

The [generator](scripts/generate.py) and verifiers share no implementation
code. The generator uses dense sums, closed forms and binary32 packing.
The standalone verifiers consume the following records.

| Fixture | Rows | Independent checks |
|---|---:|---|
| [attention](data/attention.jsonl) | 21 | [Two reductions](scripts/verify_attention.py), 372 queries, 2,898 query orders, 20,623 prefixes, 879 pruned tiles |
| [work](data/work.jsonl) | 40 | [Enumeration](scripts/verify_systems.py) of 1,301,982 allowed pairs over 66,528 rank/shard visits |
| [overlap](data/overlap.jsonl) | 40 | [Exact times and storage](scripts/verify_systems.py) at both sides of integer and fractional thresholds |
| [drift](data/drift.jsonl) | 190 | [Integer rounding](scripts/verify_drift.py) of every operation, plus exact integer and rational oracles |

The attention checks exhaust all permutations through four ranks and sample
both directions, interleaved and exponent-sorted orders on larger rings.
The algebra above covers arbitrary sizes and permutations. Fault tests
perturb each reported attention component, each rank load and each overlap
field, as well as shard coverage, mask behavior, scales and binary32 words.

The [C11 verifier](native/verify.c) builds its own cases. It compares all
available [kernels](native/kernels.c) byte for byte with independent oracles.
It checks signed scaled sums, rectangular causal masks, doubled rank work
and signed overlap margins. For $T(x)=\max(x,0)(\max(x,0)+1)/2$, the
inclusive count on $[a,b)\times[c,d)$ is
$T(b-c)-T(a-c)-T(b-d)+T(a-d)$ by inclusion-exclusion. The oracle counts
small rectangles one pair at a time.

The [header](native/kernels.h) states input bounds. The vector paths multiply
32-bit factors into 64-bit lanes and split wide rates into two words. They
require AVX2 or AVX-512F. Runtime dispatch falls back to scalar. Tests include
misaligned vector starts, all tail lengths, signed limits and single-bit
corruption at every position of all seven outputs.

`make bench` reports [median kernel time](native/bench.c) per lane over nine
samples of 12,288 batches of 512 lanes. Warmup, clearing and verification
are outside each timed interval. Every sample must match the scalar result.
The release build disables automatic vectorization. These are single-thread
kernel measurements with hot buffers. They exclude network and collective costs.

Licensed under [Apache-2.0](LICENSE).
