# Proofs and scope

The identities below hold for the indicated domains. The finite records exercise the constructions and boundary cases. All ranks are numbered from zero. Write $N=N_d\ge 1$.

## 1. Ownership and bytes

For a positive tensor length $L$, put $q=\lceil L/N\rceil$. Then $N(q-1)<L\le Nq$, so $p=Nq-L$ is an integer in $[0,N-1]$. Length one attains the upper bound. Index $i<L$ maps to the unique pair $(r,j)=\operatorname{divmod}(i,q)$ with $0\le r<N$ and $0\le j<q$. Its inverse is $rq+j$. Restrict the inverse to pairs satisfying $rq+j<L$ to exclude padding.

Rank $r$ owns the half-open interval from $\min(rq,L)$ to $\min((r+1)q,L)$. Its length can be zero. Adjacent endpoints coincide, so the lengths telescope to $L$. Apply this map independently to each tensor, keeping its tensor index. The [checker](certs/memory.py) verifies both endpoints and the inverse, enumerating all live slots for small tensors.

Let $k_r$ be the sum of rank $r$'s live counts, $Q=\sum q$ the allocated slots per rank and $\Psi=\sum L$. For $a$ replicated and $b$ sharded bytes per parameter,

$$
\sum_r (a\Psi + b k_r) = (Na+b)\Psi,\qquad
N(a\Psi + b Q) - (Na+b)\Psi = b\sum p.
$$

The first equation counts useful copies. The second isolates padding. Sharding three four-byte arrays, then a two-byte gradient, then a two-byte parameter moves $(a,b)$ through $(16,0),(4,12),(2,14),(0,16)$. Dividing the useful total by $N$ gives the four rational means.

The full-sharding schedule retains the local shard and uses one separate buffer with padding stripped. Each tensor is one layer here. The largest buffer has exactly $2\max L$ bytes since every layer is materialized and no two buffers coexist. The peak including padded persistent state is $16Q+2\max L$. Keeping padding in the transient buffer would instead require $2N\max q$ transient bytes. See the [ZeRO analysis](https://arxiv.org/abs/1910.02054) and [FSDP sharding schedule](https://arxiv.org/abs/2304.11277).

## 2. Bandwidth lower bound

Consider independent, uncompressed items of $b$ bytes, communicated by point-to-point sends of items or same-size partial reductions. Count each transmission once at the sender. Messages may bundle items. Inputs can vary independently, so the result for each coordinate must depend on every source. This is the setting of the [Patarasuk–Yuan bandwidth bound](https://gwern.net/doc/ai/scaling/hardware/2009-patarasuk.pdf#page=4).

* **ReduceScatter.** For any coordinate, the dependency graph of the owner's result connects all $N$ sources. It needs at least $N-1$ transmitted items.
* **AllGather.** Each coordinate initially has one owner. Each of $N-1$ other ranks must receive it at least once.
* **Arbitrary AllReduce.** Order deliveries for one coordinate consistently with causality. The first rank able to compute the result already needs a connected dependency graph, hence at least $N-1$ deliveries. Each delivery changes only one receiver's available information. Each of the other $N-1$ ranks therefore needs at least one later delivery. This proves the $2(N-1)$ bound even without a phase boundary.

For $X$ items, the busiest sender must send at least $b\lceil 2(N-1)X/N\rceil$ bytes for AllReduce, by summing and averaging. The single-phase bound uses $N-1$ in place of $2(N-1)$. Equality for every rank follows from the balanced constructions below when $N$ divides $X$. For uneven vectors, the verifier compares the logical lower bound with the actual traffic on $N\lceil X/N\rceil$ slots. Padding can increase that traffic. The bound says nothing about contention or elapsed time.

As an independent small-case check, [the verifier](certs/collectives.py) performs breadth-first search for $N=1,2,3,4$. A state lists the source sets each rank can depend on. One delivery can union a sender's entire set into the receiver's set. This relaxation allows at least as much information as a real partial reduction. The first all-full state has distance $2(N-1)$.

## 3. Constructive schedules

A record gives each round as packets of the form $[s,d,l,h]$, sending shards $l$ through $h-1$ from $s$ to $d$. The verifier snapshots all sends, checks the route and payload sizes, and requires disjoint contributor sets before every addition. Every owned shard must have full support and equal the direct sum, including zero padding. AllGather must leave every rank with exactly that vector.

**Ring.** Work modulo $N$. In round $t=0,\ldots,N-2$, rank $r$ sends shard $r-1-t$ to $r+1$. Shard $j$ starts at $j+1$. After $k$ hops the partial at $j+1+k$ contains exactly the contributions from $j+1$ through $j+1+k$ in cyclic order. Each hop adds the next unseen source. At $k=N-1$ the result is at $j$. In AllGather, rank $r$ sends shard $r-t$ to $r+1$, so every shard reaches one new rank per hop. Both phases send $(N-1)M/N$ bytes per rank for a balanced payload of $M$ bytes.

**Recursive halving and doubling.** For $N=2^d$, [Rabenseifner's construction](https://fs.hlrs.de/projects/rabenseifner/publ/myreduce_iccs2004_2.pdf#page=4) pairs ranks by XOR. Process masks $N/2,N/4,\ldots,1$. Each rank keeps the shard half matching its current bit and sends the other half. After $k$ rounds it holds the shards matching its first $k$ high bits, with contributions from the $2^k$ sources matching its remaining low bits. The next exchange combines disjoint halves of that source set. After $d$ rounds only the correct owner remains for each sum. Reversing the masks doubles the visible shard count each round. The per-rank volumes are the same geometric sum in opposite orders,

$$
\sum_{k=1}^d M/2^k = M(1-1/N).
$$

**Step accounting.** With $M=\Psi_{\mathrm{comm}}$ bytes in each full payload, define $B=(N-1)M/N$. Stage 0 reduces and gathers gradients. Stages 1 and 2 reduce gradients to owners and gather updated parameters. Stage 3 gathers parameters for forward, releases them, gathers them for backward and reduces gradients. Summing over layers preserves these linear costs. For $N\ge2$ and $M>0$, $B>0$ and $(3B)/(2B)=3/2$. At $N=1$ both costs vanish and the ratio is undefined.

## 4. Exact optimizer parity

Assume identical starting parameters and optimizer state, identical local targets between schedules, and a deterministic coordinate update. If the parameters agree at the beginning of a step, each rank computes the same local gradient across stages. The reduction invariant gives every owner the same exact mean as dense AllReduce. Each owner therefore applies the dense update to the same prior state. The ownership bijection reconstructs precisely the dense parameters and moments. This proves parity by induction as long as the update is defined in the chosen arithmetic.

The [producer](generate_optimizer.py) uses weighted histories and cumulative displacements. The [verifier](certs/optimizer.py) replays ring traffic and incremental updates for local losses $(w-y_r)^2/2$, learning rate $1/7$ and zero initial moments. It compares canonical ASCII JSON arrays of reduced rational strings byte for byte after each step. Stage 3 discards the forward view, gathers again for backward, and keeps only owner shards after updating. Post-update reconstruction for comparison is outside the training schedule.

* Momentum uses $u_t=2u_{t-1}/3+g_t$ and direction $u_t$, where $g_t$ is the mean gradient.
* Adam uses $\beta_1=2/3$, $\beta_2=1/2$, bias correction for both moments and denominator $\sqrt{\hat v_t}+1/19$. General Adam can leave $\mathbb Q$. The verifier takes integer square roots of the reduced numerator and denominator and checks the squared result exactly.

To construct rational Adam cases let $h_1=|g_1|$. For $t\ge2$ set $S=2-2^{1-t}$, the sum of $t$ geometric weights. Choose

$$
|g_t|=\frac{3S-4}{4-S}h_{t-1},\qquad
h_t=\frac{S}{4-S}h_{t-1}.
$$

Expanding gives $(S-1)h_{t-1}^2+g_t^2=S h_t^2$. Thus $h_t^2=\hat v_t$. Signs vary and local gradient offsets sum to zero. This keeps the trajectories exact without rounding a square root.

## 5. Obstructions

**Rounding.** For four ranks the integer ticks are $[2,2^{24},1,-2^{24}]$. For eight, append $[1,1,-1,-1]$. Each rank repeats its tick divided by eight across all coordinates. The exact sum is $3/8$. For coordinate zero the ring starts at rank one, recursive halving starts with high-bit pairs, and the naive root accumulates in rank order. Round each addition to nearest, ties to even, with 24 or 8 significant bits respectively. In tick units the three sums are $(2,3,4)$ for binary32 and $(2,3,0)$ for bfloat16 at both rank counts.

[Replay](certs/obstructions.py) rounds exact fractions and encodes the sign, exponent and fraction fields. Only normal values and positive zero are needed. The producer independently rounds integer ticks by quotient and remainder. For a tick sum $T$ the updated weight is $1-T/(16N)$. The mixed case assigns ranks cyclically to the three results. A single synchronized AllGather always agrees. In the fixed-point control, $\sum_i |T_i|<2^{63}$ bounds every partial sum. Integer addition is associative on this domain and all ranks obtain the same bits.

**Synchronization.** Let $g_r=(r+1)/2$, $\bar g=(N+1)/4$, $w=1$ and $\eta=1/8$. Omitting division by $N$ multiplies the SGD displacement by $N$, with signed parameter error $-(N-1)\eta\bar g$. If owner zero sends before committing, peers keep the old value and the owner keeps the update. Their difference is $\eta\bar g$.

For Adam, first consume $-3/4$ from zero state. Before the last recursive exchange the rank-zero buffer contains only even ranks, giving $x=N/8$ after division by $N$. A stale read instead consumes $x=-3/4$. With $\beta_1=9/10$ and $\beta_2=999/1000$, the two moment errors are $(x-\bar g)/10$ and $(x^2-\bar g^2)/1000$. At four ranks the premature read gives $-3/40$ and $-21/16000$. Completing the reduction later cannot repair moments that already consumed the wrong buffer.
