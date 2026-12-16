# FlashDecoding Split-K merge certificates

A split can contain one token and still carry almost all the attention mass.
FlashDecoding can divide the KV cache across workers because each worker can
return its local output and the two scalars needed to recover its share of
the global mass. The merge then gives exactly the same vector as a single
pass over the cache in rational arithmetic.

## Run the checks

~~~sh
make check
~~~

Use Python 3.10+ with the standard library, `make`, `sha256sum`, `cmp` and a
C11 compiler with target attributes, address and undefined behaviour
sanitizers, a POSIX monotonic clock and binary32 arithmetic with gradual
underflow. The build uses `-std=c11 -Wall -Wextra -Werror -Wpedantic`.
The scalar path always runs. Runtime CPU feature checks enable AVX2 and
AVX-512F independently and report skipped paths.

`make check` sets `OMP_NUM_THREADS=1`, checks [SHA256SUMS](SHA256SUMS),
regenerates the three JSONL files in a temporary directory and compares
every byte. It runs each Python verifier with `-I -B`, `-I -O -B` and
`-I -B -W error`, then runs both sanitized and optimised native checks.
`make bench` repeats the optimised checks and timings. `make regenerate`
rewrites the data and manifest. `make clean` removes the native builds.

## Exact merge

Write $w_j=2^{e_j}a_j$ with $e_j$ integral, $a_j$ a positive rational and
$v_j$ a rational vector. Taking every $e_j=0$ covers any positive rational
weights. This represents exponential weights directly. For real scores
$s_j=\ln w_j$, the log-sum-exp is represented symbolically as
$M\ln 2+\ln L$. No rounding of a logarithm or exponential enters the proof.

For each nonempty block $B_p$ let $m_p=\max_{j\in B_p}e_j$ and define

$$
(\ell_p,t_p)=\sum_{j\in B_p}2^{e_j-m_p}a_j(1,v_j),
\qquad o_p=t_p/\ell_p.
$$

For states $A=(a,\ell_A,t_A)$ and $B=(b,\ell_B,t_B)$ put $h=\max(a,b)$.
Their merge has peak $h$ and payload

$$
2^{a-h}(\ell_A,t_A)+2^{b-h}(\ell_B,t_B).
$$

Map a state to $(a,2^a\ell_A,2^at_A)$. This map is injective and carries
the merge to componentwise maximum on the first field and addition on the
last two. Both operations are associative and commutative. The empty state
maps to $(-\infty,0,0)$ and acts as the identity. An all-masked query stays
empty and has no normalised output.

For any disjoint cover of the live indices, take $M=\max_p m_p$,
$\alpha_p=2^{m_p-M}\ell_p$ and $L=\sum_p\alpha_p$. Expanding the sums gives

$$
(L,\sum_p\alpha_p o_p)=2^{-M}\sum_j w_j(1,v_j),\qquad
O_{\rm merge}=\frac{\sum_p\alpha_p o_p}{L}
=\frac{\sum_j w_jv_j}{\sum_j w_j}=O_{\rm full}.
$$

This proves equality coordinate by coordinate for every partition, split
order and binary tree. Adding any integer $c$ to all $e_j$ adds $c$ to
every local peak and to $M$. All exponent differences, $\alpha_p/L$ and
the output stay fixed.

[The merge verifier](certs/merge.py) constructs fixtures by clearing
denominators on a common integer lattice. A separate reference forms the
unshifted rational sums directly. It checks each local numerator and mass,
the normalised flat merge, the online tree and three shifts per record.

| Coverage | Exact checks |
| --- | --- |
| 299 records | All 278 set partitions for $1\le N\le6$ and 21 larger or structured cases |
| 5,316 labelled small partitions | Every block order for every small partition |
| 6,357 flat orders in total | Uniform, short tail, singleton outlier, strided and irregular layouts through $P=16$ |
| 39,370 ordered cuts | Subset induction certifies 86,554,835 ordered trees across records with $P\le8$ |
| 15,066 path probes | Both orientations of each leaf contribution through every possible pair of child peaks |

The subset check combines every ordered pair of nonempty complementary
subsets. It requires one state per subset and counts trees by multiplying
child counts, checking the root count against $P!$ times Catalan number
$C_{P-1}$. For $P=16$, each layout runs 128 permutations from all odd
strides and offsets plus 15 adjacent exchanges with left, right and
balanced folds. Every record tests commutativity on all distinct pairs
and associativity on all ordered triples of distinct blocks. The general
argument also covers the remaining orders. For fixed peaks, each merge is
linear in its payloads, so the probes isolate the rescaling of one leaf.

## Decode work and traffic

Let $Q=BH_q$ and let $G$ query heads share each KV head. The grid uses
$S\in\{80,108,132,144\}$ SMs, $B,G\in\{1,2,4,8\}$,
$H_q\in\{8,16,32,64\}$, $d\in\{64,128,256\}$, powers of two $P$ from 1
through 64 and $N\in\{1024,4096,16384,65536,131072\}$.

With one work unit per query head and split, the fraction of SMs that can
receive work is $U_P=\min(QP,S)/S$. The first saturating integer is
$P^*=\lceil S/Q\rceil$ because $Q(P^*-1)<S\le QP^*$. For one sequence
and 16 heads on 132 SMs, coverage rises from $4/33$ to 1 at nine splits.
The first saturating grid choice is 16. This counts available parallelism.
Hardware warp residency, scheduling and achieved bandwidth require separate
measurements.

| Quantity | Accounting assumption | Bytes |
| --- | --- | --- |
| Stage 1 KV reads $K=kN$ | Read each shared key and value once at two bytes per element | $4B(H_q/G)Nd$ |
| Split buffer $R$ | Four bytes per output coordinate, peak and mass | $4QP(d+2)$ |
| Additional traffic $\Delta$ | Write the buffer once and read it once | $2R$ |
| Materialised scores | One four-byte score per query and token | $4QN$ |

The two-stage path always pays for the buffer, even at $P=1$. The unsplit
baseline has no buffer. Common input and final output costs are omitted.
The scratch ratio is $P(d+2)/N$. A balanced reduction uses $P-1$ merges
in $\lceil\log_2 P\rceil$ levels. For a target overhead fraction
$\varepsilon>0$, the strict traffic test is

$$
\Delta/K<\varepsilon \iff N>N_{\rm crit}
=\frac{\Delta}{\varepsilon k}
=\frac{2GP(d+2)}{\varepsilon d}.
$$

Assume throughput proportional to active SMs, sequential stages and one
reduction work unit per query head. In units of time to transfer one byte
at full throughput, the unsplit and split costs are $K/U_1$ and
$K/U_P+\Delta/U_1$. Their ratio gives the modelled speedup

$$
\frac{K U_P}{K U_1+\Delta U_P}.
$$

If $U_P=U_1$ the extra traffic always costs time. Otherwise the split wins
for $N>\Delta U_P/[k(U_P-U_1)]$. Both strict thresholds use the floor of
the rational boundary plus one. [The systems verifier](certs/systems.py)
checks equality and both adjacent integer decisions. Its 5,376 shape
records use `[S,B,H_q,G,P,d]` and store speedups in increasing $N$ order.

For the 132-SM example with $P=16$, $G=4$ and $d=128$, the buffer occupies
133,120 bytes. The speedup reaches 1 at $N=4290/29$ and the traffic overhead
falls strictly below 5% at 2,601 tokens. At 16,384 tokens the model gives
$270336/34913$ times the unsplit throughput. These estimates exclude launch
latency, cache misses beyond the assumed reads and arithmetic costs.

## Obstructions

**Unweighted and token-count averages.** Give a singleton sink weight
$2^\delta$ and each of the other $P-1$ splits $r$ unit-weight background
tokens. Set $N=1+r(P-1)$, $q=2^\delta/(2^\delta+N-1)$ and
$D=\lVert v_{\rm sink}-v_{\rm bg}\rVert_\infty$. The exact errors are
$D|q-1/P|$ and $D|q-1/N|$. For fixed $P$, the uniform error approaches
$(1-1/P)D$ as the sink dominates. This is also a universal bound for
diameter $D$, since each partial output is within $(1-1/P)D$ of their
mean and the true output is a convex combination of those partials.

With $P=2^k$, $\delta=2k$ and fixed $r$, both errors tend to $D$ as $k$
grows. Scaling the values makes absolute error unbounded. The 144 sink
records reach 4,096 splits and include both unit and trillion-unit
diameters. Every mass-weighted residual is zero.

**Padding.** A live token of weight $2^e$ and value 3 should return 3.
Inserting $z$ empty states initialised as $(0,1,0)$ gives phantom mass $z$
and output $3\cdot2^e/(2^e+z)$. A finite zero peak alone with zero mass
cannot inject that unit, though it can move the peak and cause underflow.
The sentinel preserves the entire state. The verifier checks both controls.

**Binary32.** [Exact rounding checks](certs/obstructions.py) use integer
division with ties to even. [Native operations](native/main.c) replay the
witnesses with explicit rounding points and compare subnormal bit patterns.

| Witness | Result |
| --- | --- |
| Natural exponential at 89 | The first 129 Taylor terms already exceed $2^{128}$. `expf(89)` overflows and infinity divided by itself yields NaN. |
| Base-two gap 151 | The secondary mass rounds to zero. Its exact output for values 0 and 1 is $1/(2^{151}+1)$. Gap 150 is the halfway tie and gap 149 retains one subnormal unit. |
| Signed numerator $1+2^{-148}-1$ | Adding the small term first loses it. Cancelling the unit terms first gives a normalised binary32 result of $2^{-149}$ with exact denominator $2+2^{-148}$. |
| Eight unit masses added to 100,000,000 | Sequential addition loses all eight. Grouping the units first gives 100,000,008. |

## Native verification and timing

The C engine generates its own inputs and references without reading the
Python fixtures. Each [merge](native/merge.c) lane uses at most 96 tokens,
integer factors 1 through 4, three signed values per token in $[-127,127]$
and exponents in $[-20,20]$. A peak of $-21$ denotes empty. With 40
fractional bits each token retains an integral contribution even at the
largest peak. The absolute sum is bounded by
$96\cdot4\cdot127\cdot2^{40}<2^{56}$. A separate reference accumulates in units of $2^{-20}$.

For each available path the verifier checks all five 64-bit fields over
14,336 queries in forward, reverse and balanced folds. The
[geometry kernels](native/geometry.c) check six 64-bit results over 26,880
grid rows and 10,752 crossover neighbours against integer division.
Any differing bit fails the run. The tests inject 45 Python faults and
1,219 native faults per path, including wrong mass, skipped rescaling,
altered splits, dropped sinks and output bit flips.

Timing reports the median of seven trials relative to scalar with automatic
vectorisation disabled. Merge timing uses repeated 16-way folds of 256
queries and divides by the number of binary joins. Geometry timing reuses
each 128-row tile 256 times before advancing. Both measure CPU kernels on
resident data and exclude fixture construction and verification.

[Apache-2.0](LICENSE)
