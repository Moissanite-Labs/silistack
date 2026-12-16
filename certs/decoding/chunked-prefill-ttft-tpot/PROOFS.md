# Certificates and assumptions

Let $P$ be the number of prompt tokens, $B$ the prompt budget, $D$ the
number of persistent decoders and $B_{\max}$ the batch cap. A joint step
includes one token per decoder. Choose $1\le B\le P$ and $B+D\le B_{\max}$.
Set $C=\lceil P/B\rceil$, $m=C-1$ and $r=P-mB$. Chunks have sizes
$B,\ldots,B,r$ with $1\le r\le B$. Their starting offsets are $iB$ for
$0\le i\le m$.

## Linear work and memory

One token costs $L$ projection FLOPs. One nonempty iteration reads $W$ bytes
of weights. Prompt FLOPs are $L(mB+r)=LP$. Joint work is $L(P+CD)$ since
decoders produce $CD$ tokens. Running the same two batches separately at
each step would read $2CW$ bytes. Joint steps read $CW$, saving $CW$.
Relative to one unchunked joint step, chunking adds $(C-1)W$ weight bytes.

With $b_w=W/L$, weight-only intensity increases from $D/b_w$ to
$(D+b_i)/b_w$ FLOPs per byte. At a rate of $F$ tokens per second and
bandwidth $M$ bytes per second, the weight-only ridge is
$\lceil FW/M\rceil$ tokens. Below the ridge weights take longer than compute.
At or above it the weight transfer fits inside compute time.

Let $s$ be the bytes per cached KV token and $K$ the number of tokens read.
The actual step time is

$$
t(T,K)=\max\left(\frac{T}{F},\frac{W+sK}{M}\right).
$$

This model assumes overlap between compute and transfer, a single pass over
each cached prefix per chunk and no other costs. In the static sweep $K=iB$.
Event replay also counts the contexts of the decoders served in that step.
Within-chunk attention, KV writes, cache retention, and communication costs
are outside this model.

The number of cached tokens transferred over the prompt is

$$
R=\sum_i\sum_{j<i} b_j=\sum_{i=0}^m iB
 =\frac{BC(C-1)}{2}.
$$

This holds with a short last chunk because that chunk never becomes a prefix.
For $P=CB$ it is $P(C-1)/2$. At $B=P$ it is zero, and at $B=1$ it is
$P(P-1)/2$. For $B\le P/2$, $P/B\le C<P/B+1$ gives
$P^2/(4B)\le R\le 3P^2/(4B)$. This proves the $\Theta(P^2/B)$ growth in
the small-chunk regime.

The cross-chunk query-key pair count has different units. Expanding the square
of $\sum_i b_i$ gives

$$
A=\sum_i b_i\sum_{j<i} b_j
 =\frac{P^2-\sum_i b_i^2}{2}.
$$

For equal chunks $A=BR$. For sizes $3,3,1$, the prefix lengths are $0,3,6$,
so $R=9$ and $A=15$. Both quantities vanish without chunking.

## Closed forms and Pareto order

Time starts with a prompt arrival and the previous outputs of all decoders.
Each step emits a decode token for every stream at its end. The prompt's first
output arrives at the end of its final chunk. For the static sweep set

$$
u=(B+D)/F,\quad w=W/M,\quad k=Bs/M,\quad
v=\max((r+D)/F,w+mk).
$$

The first $m$ steps cost $\max(u,w+ik)$. The first
$h=\min(m,\max(0,1+\lfloor(u-w)/k\rfloor))$ of them are compute limited,
including ties. Summing the remaining arithmetic progression gives

$$
\mathrm{TTFT}=hu+(m-h)w+\frac{(m-h)(m+h-1)}{2}k+v,\qquad
\mathrm{TPOT}=\max(u,v).
$$

The last transfer is the largest. When $m=0$, $r=B=P$ and $v\ge u$.
Compute idle time is $\mathrm{TTFT}-(P+CD)/F$, a sum of nonnegative
per-step residuals. Zero residual means every step uses its full compute rate.

A budget dominates another if both latencies are no greater and at least one
is strictly smaller. Tied optima retain all their labels. The producer scans
in TTFT order. The checker replays each step and scans in TPOT order.

For the three [frontiers](data/frontier.jsonl), $(F,W,s,M)=(1024,256000,1,1048576)$,
$D=4$, $B=252$ and $P=252n$ with $n=5,9,17$. Even the last transfer fits
within $256/1024$ seconds. Thus TTFT is $n/4$ and the longest gap is $1/4$.
A joint unchunked step takes $(P+4)/1024$ seconds. The table in the README
divides that gap by $1/4$ and reports the fractional increase in TTFT.

## Blocking and feasibility

Assume one serial, nonpreemptive engine with outputs at step boundaries. Any
decoder whose consecutive emissions span a monolithic prefill has a gap of
at least $P/F$. If $P/F>\tau$, every such stream violates its limit $\tau$.
In these witnesses the incoming prompt needs only one output, so the next
decode batch contains just the original $D$ streams. In an exclusive prefill
the blocked interval is exactly
$S=\max(P/F,W/M)$. If the preceding emission is at its start and the decoder
runs immediately afterward, the observed gap is $S+t(D,K_0)$, with $K_0$
the initial decode context sum. A joint monolithic step instead gives
$t(P+D,K_0)$. The static exclusive-gap field sets $K_0=0$.

The overlap premise matters. The finite decode-priority examples finish
$n$ steps of bandwidth-limited decode first. With contexts growing by $D$
per step, TTFT is $S+n(W+sK_0)/M+sDn(n-1)/(2M)$. Those decoders meet the
limit, and the prompt waits longer. All four policies or budget choices in
each comparison use identical initial contexts and output counts.

For joint static steps the exact gap test is the conjunction

$$
B\le q=\min(B_{\max}-D,\lfloor F\tau\rfloor-D),\qquad
W+s(C-1)B\le M\tau.
$$

The largest compute and transfer terms yield necessity and sufficiency.
With $P=32,B=16,D=2,(F,W,s,M)=(7,31,5,43)$ and $\tau=18/7$, the
token bound is tight. Both steps exceed the weight-only ridge of six tokens.
The last transfer takes $111/43>\tau$. In a trace the test must charge the
actual contexts at each step and include any skipped steps in an output gap.

For $q<1$ no positive joint prompt step fits. Otherwise any partition
serving all $D$ streams each step needs at least $N=\lceil P/q\rceil$ steps.
Conservation of tokens gives $\mathrm{TTFT}\ge(P+DN)/F$, regardless of how
memory and compute overlap. For $P=4284$ and $\tau=1/4$ the bound is $17/4$.
A TTFT deadline of $1087/256$ excludes all such schedules. The unchunked
step meets that deadline alone, and $B=252$ meets the gap limit alone.
The verifier checks this separation at all three lengths and counts zero
feasible budgets in each sweep.

## Bandwidth crossover at fixed work

For dividing budgets the time spent transferring previous prefixes exceeds
prompt compute time exactly when

$$
\frac{P(P/B-1)}{2}\frac{s}{M}>\frac{P}{F}
\quad\Longleftrightarrow\quad
B<B_{\min}=\frac{P}{1+2M/(Fs)}.
$$

For nondividing budgets use $R$ directly. The transfer time is a lower bound
on step time in aggregate. Adding it to compute time would double count overlap.

In the [bandwidth sweeps](data/thrash.jsonl) each of $D$ decoders owes
$N\ge P$ outputs and $w=W/M\ge D/F$. Decoders finish any remaining outputs
after prefill at cost $w$ per batch. All budgets process exactly $P+DN$ tokens.
Below the crossover, TTFT is at least $Cw+Rs/M>Cw+P/F$. This exceeds
unchunked TTFT, which is at most $w+P/F$. Adding $(N-C)w$ for the drain gives
a makespan greater than $Nw+P/F$, an upper bound for the unchunked makespan.
Throughput in tokens per second therefore strictly decreases relative to the
unchunked run. This comparison fixes the workload and assumes the static KV
charge. The sweep at $P=36$ tests equality at $B=4$.

## Binary32 boundaries

The [drift records](data/drift.jsonl) have $P=n$, $B=D=1$ and equal step
times. Ten additions of $1/10$ produce $8388609/8388608$ in binary32,
missing the inclusive deadline of one second. A hundred additions of $1/100$
produce $16777205/16777216$, which meets the deadline $16777215/16777216$
even though the exact sum is one. Both deadlines are representable.
The producer packs the rounded step and each sum as binary32. The verifier
uses integer multiples of $2^{-149}$ and rounds ties to even, checking the
step bits, final bits and both decisions independently.
