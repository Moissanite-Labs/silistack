# Proofs and counterexamples

## Suffix independence

Fix the embeddings, projections, layer parameters, mask rule and position origin. Write $x=p\Vert s_1$ and $y=p\Vert s_2$ with $|p|=L$. At layer zero the same tokens at the same positions have identical hidden vectors. Suppose all hidden vectors through position $L-1$ agree at layer $\ell$. Their pointwise queries, keys and values then agree. For $i<L$, the visible indices and every weight in row $i$ are functions of positions $0,\ldots,i$ only. Each summand, the normalisation and the pointwise residual update therefore agree. This proves the induction step simultaneously for all prefix positions. The argument includes empty suffixes and holds for any number of layers.

In particular, for every layer where the projections are defined,

$$
\sum_{i<L}\left(\|H^\ell_{x,i}-H^\ell_{y,i}\|^2+
\|K^\ell_{x,i}-K^\ell_{y,i}\|^2+\|V^\ell_{x,i}-V^\ell_{y,i}\|^2\right)=0.
$$

The hypothesis on nonzero weights matters. A triangular row at $i=1$ with weights $(1/n,1-1/n)$ on two different values depends on total sequence length $n$. Appending a token can change that row.

[The rational witness](attention.py) takes nonnegative integer tokens $t$ with embedding $((t+1)/2,(1+(t^2\bmod 13))/3)$. For a row $H=(a,b)$ it uses

$$
Q=((2a+b)/3,(a+2b)/3),\qquad
K=((a+b)/2,(a+3b)/4),\qquad
V=((3a+b)/4,(a+2b)/3).
$$

For a visible set $J_i$, define $w_{ij}=1+Q_i\cdot K_j$ and $A_{ij}=w_{ij}/\sum_{u\in J_i}w_{iu}$ on $J_i$, zero elsewhere. Three layers apply $H'_i=H_i+\sum_j A_{ij}V_j$. Positivity persists through each layer, so every denominator is positive. This is rational normalisation. No approximation to an exponential is needed.

The generator materialises the weights and compares both extended sequences against the prefix alone. The verifier forms the matrix $\sum_{j\in J_i}(1,K_j)^\top(1,V_j)$ and left-multiplies by $(1,Q_i)$. Dividing the two value components by the mass yields the attention output. It checks both sequences against every stored coordinate of $H^0,K^0,V^0,\ldots,K^2,V^2,H^3$. Reduced fraction strings have a unique byte encoding. The induction concerns exact arithmetic.

## Counting prefill work

Start with an empty, unbounded tree. Let $L_r$ be the maximum common-prefix length of request $r$ with any earlier request, zero for the first. Every previously seen nonempty prefix corresponds to a single token edge. The first unseen edge implies that every subsequent edge of that request is new. For $N=\sum_r|x_r|$,

$$
|E(T)|=\sum_r(|x_r|-L_r),\qquad N=|E(T)|+\sum_r L_r.
$$

Each edge represents one token's KV slot across the layers. For a compressed radix tree, count the token lengths of the edge labels. Sorting the paths gives an independent count because every set of paths sharing a prefix is contiguous. A sorted path's longest earlier match is always attained by its immediate predecessor.

For block width $B$, [the index](sharing.py) hashes the parent digest followed by one complete block of fixed-width big-endian token IDs. The initial digest is 32 zero bytes. Buckets resolve equality by exact parent identity and the entire block. Induction on depth makes equal identities equivalent to equal token prefixes at block boundaries, even with a constant digest. A hash alone would require a collision assumption.

The last complete matching boundary is $h_r=B\lfloor L_r/B\rfloor$. Its shortfall is $w_r=L_r\bmod B$. Let $D_B$ count distinct complete block prefixes. Unfinished tails are computed privately. Total prefill work satisfies

$$
N-\sum_r h_r=B D_B+\sum_r(|x_r|\bmod B)=|E(T)|+\sum_r w_r.
$$

When $N>0$ the token hit rate is $\sum_r h_r/N$. A zero denominator gives an undefined rate. With $R$ requests sharing exactly a stem of length $L$ and diverging immediately afterwards, the first miss leaves $(R-1)B\lfloor L/B\rfloor$ saved tokens.

* At turn $i$, a transcript has $i\Delta$ tokens. Summation gives $K(K+1)\Delta/2$ unshared, while the union of prefixes is just the final path of length $K\Delta$.
* Give each turn a private branch of length $\Delta$ off the growing trunk. The branch and next trunk segment diverge on their first token. Each total increases by $K\Delta$, giving $K(K+3)\Delta/2$ and $2K\Delta$ respectively. Both linear costs assume token granularity or aligned turns and no eviction.
* For a common prompt $p$ and pairwise distinct single tokens $u_r$, paths $p\Vert u_r$ have $L_r=|p|$ after the cold start. Paths $u_r\Vert p$ disagree at the root. The prompt alone now costs $R|p|$, an increase of $(R-1)|p|$ at token granularity. The full cost includes $R$ header tokens. Permuting the text need not preserve its meaning.

## Pinned prefixes and eviction

[The cache](cache.py) counts each resident complete block once, including any shared by multiple active requests. The root and private tail workspace are outside capacity $C$. Starts and finishes are atomic. A successful start timestamps its path, a finish releases references, and a rejected start leaves the state unchanged. Eviction chooses the least recently touched unreferenced leaf with lexical path order breaking ties.

Let $P$ be the union of all active paths and the proposed path. Admission requires $|P|\le C$. This is sufficient because $P$ is prefix-closed. Any resident outside $P$ has a descendant leaf outside $P$, possibly itself. That leaf has zero references. Pin the matched part before inserting missing blocks, then reclaim one eligible leaf before each insertion into a full cache. No retained block loses its parent, and every new child has a resident parent. A finish removes no blocks. Induction over events gives zero dangling parents, retention of every active ancestor and capacity compliance even during insertion.

The independent replay adds all incoming prefixes to a flat dictionary and removes excess leaves. A new path descends only from protected prefixes, so it cannot change the order of removals outside $P$. The replay counts misses as newly resident prefixes. It checks the status, victims, full resident set, reference counts, timestamps, cached sums and outputs at each event. Hits plus misses equal the number of admitted complete blocks.

In a **serial** trace where every request fits, the cache holds the first $C$ distinct prefixes ordered by decreasing last access, with shorter prefixes first on ties. A descendant cannot be more recent than its ancestor because each access touches the entire path. The last entry is therefore a leaf. Moving the incoming chain to the front and truncating to $C$ gives the same replacement rule. The resident sets are nested as capacity grows, so a larger cache cannot have fewer hits on that trace. Different admission decisions under concurrency can change the trace.

The concurrent check explores two labelled clients and all binary words of length one or two at capacities 1 through 3. Timestamps affect future choices only through their weak order, so states that differ by an increasing relabelling are equivalent. The search visits 2,916 transitions. The serial inclusion test runs all 216 triples of those words at capacities 2 through 6, totalling 3,240 request steps.

### FIFO and longest-prefix match

Set $B=C=4$ in their respective units of tokens per block and resident blocks. Use disjoint 16-token stems $(1,\ldots,16)$ and $(17,\ldots,32)$. Submit $A_1,B_1,\ldots,A_K,B_K$ as one batch. In one experiment the stems are entire requests. In the other, append one distinct token to each request. These tails cannot form a complete block.

FIFO switches groups every time. Each incoming stem occupies all four blocks, so every request misses. LPM chooses the earliest request on a tie. After the first $A$, all remaining $A$ requests match four blocks and every $B$ matches zero. The same argument then applies to $B$. Exactly two requests are cold. The complete-block rate is $2(K-1)C/(2KC)=(K-1)/K$. With private tails, LPM computes $32+2K$ tokens out of $34K$. With two disjoint **three**-block stems and $C=4$, FIFO instead yields hit counts $(0,0,1,1,1,1)$ over six requests.

The cached state for the scheduling witness is $M_i=\sum_{j=1}^i j t_j$. Resume at the last matched block, accumulate the missing terms, and return $2M_n/(n(n+1))$. This is causal attention with weights proportional to position. Direct evaluation and the closed forms $\sum_{j=1}^{16} j=136$ and $\sum_{j=1}^{16}j^2=1496$ verify every result in original request order. The construction establishes an ordering advantage for this batch. It makes no general scheduling optimality claim.

## When reuse changes the result

**Cross-suffix visibility.** Give all rows access to the whole sequence. Compare $(0,0,0,0)$ with $(0,0,0,1)$. The first three $K^0,V^0$ rows agree because they precede attention. The changed suffix has positive weight and changes each of the first three hidden rows. The next projections give

$$
\|\Delta K^1_{0:3}\|_F^2=\frac{3682516813}{41252537088},\qquad
\|\Delta V^1_{0:3}\|_F^2=\frac{35042357257}{371272833792}.
$$

This example also applies to a prefix mask if the editable token lies inside the segment visible to earlier rows. A suffix excluded from those rows has no such effect.

**Window boundary.** A causal window of width $W$ including the current token reaches at most $\ell(W-1)$ positions back in $H^\ell,K^\ell,V^\ell$. One more attention application adds at most $W-1$ to the radius. For $W=3$, change a token from 0 to 1 at distance $d$ before the block $(1,2,3,4,5)$ and fill the gap with twos. For $d=1,\ldots,5$, the measured distortion at block offset $i$ is positive exactly when $d+i\le2\ell$ for both projections. A matching block alone can lack its required left context.

**Rotary position.** Use the rational orthogonal rotation

$$
R=\frac15\begin{pmatrix}3&-4\\4&3\end{pmatrix}.
$$

Take raw key $e=(1,0)^\top$ at position 8 and raw query $R^{-1}e$ at 9. A shift $d$ makes the query $R^{8+d}e$. The corrected key is identical and scores 1. The stale key $R^8e$ scores $\cos(d\theta)$, where $\cos\theta=3/5$. Squared key error is $2-2\cos(d\theta)$. Multiplying the stale key by $R^d$ restores the phase.

For $P_0=2$, $P_1=X$, $P_{n+1}=XP_n-P_{n-1}$, induction gives $P_n(2\cos\theta)=2\cos(n\theta)$. If any nonzero integer shift had zero error, $6/5$ would be a root of the monic integer polynomial $P_{|d|}(X)-2$. Every rational root of a monic integer polynomial is an integer, a contradiction. This argument fixes the rotation and nonzero vectors. Phase correction alone cannot fix altered hidden states.

**Binary32 reductions.** Project the row $(1,2^{-24},c,2^{-24})$ onto $(1,1,-1,1)$ for the key and twice that vector for the value. At position zero the attention output equals the value. A two-row prefill sums even and odd products separately before adding them. A single-row recomputation sums left to right. Each operation rounds to nearest with ties to even. The first left-to-right addition loses $2^{-24}$. Without cancellation the last addition ties again.

| $c$ | Exact key in both orders | Cached key bits | Recomputed key bits | Cached value bits | Recomputed value bits |
| ---: | ---: | --- | --- | --- | --- |
| 0 | $1+2^{-23}$ | 3f800001 | 3f800000 | 40000001 | 40000000 |
| 1 | $2^{-23}$ | 34000000 | 33800000 | 34800000 | 34000000 |

All intermediate sums in these examples fit exactly in binary64 before conversion to binary32. An independent integer calculation checks the sign, exponent and significand encoding in units of $2^{-24}$. These are explicit reduction orders that matrix kernels can use. A particular deployment may choose different orders.

## Native integer checks

[The native engine](native/kernels.c) compares packed IDs in vector chunks. The first differing lane ends a match, and scalar comparisons handle the tail. Causal sums and cache transitions instead vectorise over independent streams. The scalar and vector paths instantiate the same bounded kernels. [Separate reference code](native/verify.c) constructs mismatch positions, directly sums the causal triangle and replays complete prefix paths.

For positions $0\le i<n\le32$ set $h_i^0=x_i$, $|x_i|\le64$, then for three layers use

$$
k_i=2h_i+i,\qquad v_i=3h_i-1,\qquad h'_i=h_i+\sum_{j\le i}v_j.
$$

This integer specialization uses unnormalised unit causal weights. Its maximum absolute hidden value obeys $M'\le97M+32$, hence $M_3\le58{,}715{,}296$. All partial sums and projections fit in signed 64 bits. With $U_{ij}=[j\le i]$, the change of variables $v=3h-1$ gives $v'=(I+3U)v$. For $p\ge1$ and $i\ge j$, $(U^p)_{ij}=\binom{i-j+p-1}{p-1}$ by counting weakly ordered intermediate positions. [The Python cross-check](cross.py) uses the binomial expansion of the matrix power to recover every key, value and next hidden state.

Each cache lane handles up to 64 serial requests of at most 32 blocks with capacity at most 32. Only the current insertion cursor can be a pinned leaf because all its strict ancestors have children. Parent links, child counts, ages, hits and occupancy use signed 64-bit lanes. Timestamps never exceed 2,048. The reference checks ancestor closure directly. Every engine must reproduce its hit and occupancy arrays bit for bit, which also fixes the rate because the denominator is common. A second check uses the recency ordering proved above.
