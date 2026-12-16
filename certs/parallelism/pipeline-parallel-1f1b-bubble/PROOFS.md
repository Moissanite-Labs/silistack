# Exact clocks and obstructions

## Conventions

There are $p\ge 2$ physical ranks and $m\ge p$ microbatches. Logical stage $s$
runs on rank $r=s\bmod p$. There are $v$ equal chunks per rank. A tick lasts
$1/v$ time units. The three positive integer costs in ticks are $a=T_F$,
$b=T_B$, $w=T_W$. Write $c=b+w$, $L=a+c$, $N=mv$ and $D=pv$.
Thus every rank has $NL$ ticks of work, or $mL$ time units, even when $v$ changes.

An event occupies $[t,u)$. Each input passes forward through all $D$ stages,
then backward in reverse. Each B consumes the local F and the downstream
activation gradient. Each W consumes the local B. Attached schedules keep B,W
adjacent and release the signal after W. The split schedules release it after B.
Communication has zero latency. All other dependencies are the serial order on
each physical rank.

For a fixed local order, any feasible clock proves acyclicity since durations
are positive. Topological induction shows that starting each event at the
maximum of its predecessors' completion times gives the pointwise earliest
clock. Consequently a feasible upper bound and a matching lower bound
determine its makespan $C$. The idle time **per rank**, measured from global
start to global finish, is $(C-NL)/v$. The fraction of idle capacity is
$(C-NL)/C$. Internal idle counts only gaps between a rank's own operations.

A saved activation lives from F start through W completion, with the right
endpoint excluded. Its size is $1/v$ of a full stage. The live count is
constant between endpoints, so summing all changes at each distinct tick
covers every integer clock. Releasing and allocating at the same tick costs
one slot. This assumes no recomputation or partial release after B.

## Attached schedules

The last rank starts no earlier than $(p-1)a$, has $NL$ work and ends with
the backward pair for a first-chunk input. Its result has to traverse the
remaining $p-1$ upstream ranks. This gives $C\ge(N+p-1)L$.

For GPipe, $v=1$. Rank $r$ starts forward $j$ at $(r+j)a$ and backward pair
$m-1-j$ at $(m+p-1)a+(p-1-r+j)c$, for $0\le j<m$. This attains the lower
bound with exactly $m$ live activations just before the first backward.

For 1F1B, $v=1$. Put $d=p-1-r$, $h=d+1$. The first $h$ forwards again start
at $(r+j)a$. Backward pair $j$ starts at $pa+dc+jL$, followed immediately by
forward $j+h$ when present. Backward neighbours are separated by $c$.
Once both neighbours are out of warmup, the same forward on successive
ranks is separated by $L-c=a$. At the transition the upstream forward is
already finished. The final pair on rank zero ends at $(m+p-1)L$. The warmup
reaches $p-r$ live inputs. Each subsequent F follows a release, so this
ceiling is attained for every $m\ge p$. The maximum over ranks saves a
factor $m/p$ relative to GPipe.

Both schedules therefore have idle time $(p-1)L$ and fraction
$(p-1)/(m+p-1)$.

## Interleaved 1F1B

Take $v\ge2$ and $p\mid m$. Index both streams by $i=gD+hp+j$, with
$0\le j<p$, $0\le h<v$ and $0\le i<N$. On rank $r$ the forward is for
input $gp+j$ at stage $hp+r$. The backward pair is for the same input at
stage $(v-1-h)p+r$. Write $d=p-1-r$, $H=D+d-r$ and $x_+=\max(x,0)$.

Issue $\min(N,H)$ forwards, then alternate backward pair $i$ and forward
$i+H$ while the latter exists. Drain the remaining pairs. A feasible choice
of start times for the two streams is

$$
\begin{aligned}
F_r(i)&=a(i+r)+c(i+r+1-D)_+,\\
X_r(i)&=a\min(D+d+i,N+p-1)+c(d+i).
\end{aligned}
$$

Each forward dependency increments $i+r$ by one, including the wrap
$i\mapsto i+p$ from the last rank to the first. Each backward dependency
increments $i+d$ by one. The increments in time are at least $a$ and $c$
respectively. When backward begins at the final logical stage,
$F_{p-1}(i+D-p)+a=X_{p-1}(i)$. The rest of the local F-to-B dependencies
follow by transitivity.

When $i+H<N$, substitution gives
$F_r(i+H-1)+a=X_r(i)$ and $X_r(i)+c=F_r(i+H)$.
During drain, $i+H\ge N$ implies $N+r\le D+d+i$ and
$N+r-D\le d+i$, so even the last F has finished. The clock is feasible and
$X_0(N-1)+c=(N+p-1)L$, attaining the lower bound.

* Idle time falls by exactly $1/v$. The idle **fraction** is
  $(p-1)/(mv+p-1)$, whose ratio to ordinary 1F1B is
  $(m+p-1)/(mv+p-1)$. The two denominators differ.
* The peak on rank $r$ is the initial $\min(mv,pv+p-1-2r)$ chunks.
  All further allocations follow releases. In full-stage units the maximum
  relative to 1F1B is $\min(m/p,1+(p-1)/(pv))$. This equals one at $m=p$
  and the second argument for all divisible $m\ge2p$.
* Each boundary carries one activation and one return signal per input.
  Each ordinary boundary $r\to r+1$ occurs $v$ times. Another $v-1$
  cross from the last rank back to zero. With equal payloads the total
  amplification is $(pv-1)/(p-1)$. For $p=v=2$ this is three, even though
  the ordinary boundary sees twice its original traffic. Links here are
  tagged by forward orientation, even when both endpoints coincide in reverse.

For a partial final group, pad the input count to the next multiple of $p$,
remove the unused inputs from every rank order and recompute earliest times.
The surviving restrictions of the padded clock establish feasibility.
The divisible-group formula is only checked on complete groups.

## Split backward

The two local orders implement the warmup and deferred W pattern of
[Qi et al., Figure 3](https://arxiv.org/pdf/2401.10241#page=3). Here every
batch is flushed. The following bounds include the staggered start and end
of an isolated batch. H2 with fewer than $2p-1$ inputs uses a clipped warmup.

Let $K=p$ for H1 and $K=\min(m,2p-1)$ for H2. Define

$$
q_r=r+\min(r,K-p),\quad h_r=K-q_r,\quad l_r=m-h_r.
$$

Rank $r$ issues $h_r$ forwards. For each $j=0,\ldots,m-1$ it issues B for
$j$, W for $j-q_r$ if $j\ge q_r$, then F for $j+h_r$ if $j<l_r$. It ends
with the last $q_r$ weights. Since $q_r\le l_r$, the first $q_r$ rounds
bring the live count to $h_r+q_r=K$, then each further F follows a W.

Set $k_i=q_{i+1}-q_i$ on each rank boundary $0\le i<p-1$. The first
$K-p$ values are two and the rest are one. Define

$$
E_k=\max(a,b-(k-1)a,b+a-kw).
$$

The exact makespan is

$$
C=mL+(K-p)E_2+(2p-1-K)E_1.
$$

Each $E_k<L$, so the split schedules strictly reduce the global idle fraction
for every positive integer cost triple in this model.

### Lower bound

The first B on rank $r$ must wait at least $pa+(p-1-r)b$ ticks. Only
$h_ra$ ticks of that rank's work precede it. Conversely the final B on
the last rank cannot finish before $(p-1)a+mL-(q_{p-1}+1)w$, since
only $q_{p-1}+1$ weight passes follow it. The signal must then traverse
$p-1-r$ backward operations and the last $q_r+1$ weights on rank $r$.
Subtracting $mL$ gives two lower bounds on the excess for every $r$,

$$
ra+\sum_{i=r}^{p-2}(b-(k_i-1)a),\qquad
ra+\sum_{i=r}^{p-2}(b+a-k_iw).
$$

The second summand exceeds the first by $k_i(a-w)$, of the same sign on
every boundary. Their pointwise maximum is nondecreasing in $i$ as $k_i$
decreases. Maximising over $r$ therefore takes $a$ on a prefix and that
maximum on the suffix, giving $\sum_i E_{k_i}$.

### Constructive upper bound

Put $\beta_i=\max((k_i-1)a,b)$, $u_i=(k_i(a-w)-\beta_i+b)_+$ and
$D_i(j)=\min(k_i,(j-l_i)_+)$. Start the warmup at $ra$ with no gaps.
Start B for input $j$ on rank $r$ at

$$
Y_r(j)=pa+jb+a\min(j,l_r)+w(j-q_r)_+
+\sum_{i=r}^{p-2}\left(\beta_i+
\left\lceil\frac{u_iD_i(j)}{k_i}\right\rceil\right).
$$

Issue the specified W and F immediately after that B, and the trailing
weights consecutively. The initial B starts after warmup since
$\beta_i\ge(k_i-1)a$. Each next B leaves room for the specified local work,
as every rounding term is nondecreasing.

For adjacent ranks, write $k=k_r$ and $A=\min(k,(j-q_r)_+)$.
Then $A\ge D_r(j)$ because $q_r\le l_r$. The backward separation is

$$
Y_r(j)-Y_{r+1}(j)
=\beta_r+wA-aD_r(j)+\left\lceil u_r D_r(j)/k\right\rceil\ge b.
$$

Indeed the lower bound replacing $A$ by $D_r(j)$ and dropping the ceiling
is linear on $[0,k]$ and at least $b$ at both ends.

After warmup, F for $j\ge h_r$ starts at

$$
pa+\sum_{i=r}^{p-2}\beta_i+
(j-h_r+1)b+(j-h_r)a+w(j-K+1)_+.
$$

All rounding terms vanish at the preceding B. If both ranks have left
warmup, the separation from the same upstream F is
$k_{r-1}(a+b)-\beta_{r-1}\ge a$. If the upstream F is still in warmup,
the separation is at least $a+b$. During common warmup it is $a$.
The local F for every B has already issued in an earlier round or warmup.

Rank $r$ now ends at

$$
mL+ra+\sum_{i=r}^{p-2}(\beta_i+u_i-(k_i-1)a)
\le mL+\sum_i E_{k_i}.
$$

This matches the lower bound on the maximum over ranks.

### When internal idle vanishes

With $a=b=w=1$, $C=3m+p-1$. The first B starts at $2p-1-r$,
attaining its earliest possible time. All further work is contiguous.
Rank $r$ waits $p-1-\max(r,K-p)$ ticks inside its local interval.
H2 therefore reaches zero internal idle exactly at $m\ge2p-1$.
Rank zero must fill $2p-1$ ticks before the earliest possible B, which
also proves necessity. The last rank needs $p-1$ startup ticks, so global
idle cannot vanish for an isolated batch. Removing this startup leaves
exactly $3m$ ticks.

For general costs, any single-width boundary forces an initial wait of at
least $b$ if all ranks are to issue contiguously from $ra$. With every
$k_i=2$, gap-free execution requires $b\le a$ by the first-B bound and
$a+b\le 2w$ by the final-B bound at rank zero. These conditions give
$\beta_i=a$ and $u_i=0$ in the construction, proving sufficiency. The
earliest clock cannot introduce a gap when a contiguous clock starts
each rank at its first possible tick and already completes every local
instruction as early as that rank permits.

## Flushing and versioned gradients

For a deterministic, separable batch loss and fixed parameters, induction on
the forward edges gives the same primal values for each input in every valid
schedule. Reverse induction gives the same incoming adjoints. Each weight
contribution consequently agrees with its monolithic counterpart. Finite sums
in $\mathbb Q$ commute, including sums over repeated uses of one parameter.
A single update after the flush therefore agrees with a monolithic update.
Cross-input state or an update during the replay would change these premises.

The executable chain starts at $(z,x)=(0,(j+1)/m)$. Each of $v$ rounds visits
all physical ranks. Rank $r$ maps $(z,x)$ to $(a_rz+w_rx/v,x)$ with
$a_0=1/p$, $a_r=(r+1)/r$ for $r>0$ and $w_r=((r+1)/p)^2$. Here $w_r$
is a parameter, distinct from the duration $w$. The slope product of one
round is one. The slope after rank $r$ within that round is $p/(r+1)$,
so $z_{\rm out}=x\sum_r p w_r/(r+1)=x(p+1)/2$, independently of $v$.

For summed loss $(z_{\rm out}-1)^2/2$ over inputs, summing $x$ and $x^2$
gives the independent batch reference

$$
G_r=\frac{p}{r+1}
\left(\frac{(p+1)(m+1)(2m+1)}{12m}-\frac{m+1}{2}\right).
$$

The replay computes local pullbacks and contributions directly from F, B and
W, and checks the input adjoint and the squared distance to this vector.

### Early updates

Use a separate scalar chain $y=\prod_{i=0}^{p-1}w_i$ at unit input with
loss $y^2/2$ and initial weights one. There are $p$ inputs. The first $p-1$
pass forward at the initial weights. Only stage $r$ applies their updates
before the final input finishes, with $\eta=1/(2p)$. Each backward pass
reads the weight saved at its own forward.

Let $d=p-1-r$ and $T=2p-1$. In the unit clock, earlier input $k$ starts
F on stage $s$ at $k+s$, B at $T+2(k+p-1-s)$, then W immediately.
Delay those backward pairs by one tick for $k\ge d$ and $s\le r$.
This opens a slot at $T+4d$ for the last input's F on stage $r$, after
exactly $d$ updates. The last input finishes its downstream forwards and
backwards after the earlier jobs drain. The replay checks every interval.

Write $z=1-d\eta$. All earlier gradients are one per component. The probe
contributes $z$ at $r$ and $z^2$ elsewhere. Relative to the frozen sum
$(p,\ldots,p)$, the squared error is

$$
(d\eta)^2+(p-1)(1-z^2)^2.
$$

It vanishes at $d=0$ and increases strictly with $d$ since $z$ stays positive.
In the control trace the probe goes forward before the first update. All
earlier updates still precede its backward, but it uses saved unit weights,
so the discrepancy vanishes. The obstruction depends on the version read.

### Binary32 order

The 64 numerators are $2^{24}$, sixty-two ones and $-2^{24}$, all scaled
by $1/8$. FIFO repeatedly adds half an ulp at $2^{21}$, rounding to the
even endpoint, then cancels to zero. In reverse order the intermediate
values advance from $-2^{21}$ towards zero in exact steps of $1/8$.
The final cancellation yields $31/4$. Each pre-round sum fits exactly
in binary64, so packing after each addition gives a single binary32
rounding. Both integer reductions return 62 and both rational sums $31/4$.

## One heavy rank

Let its per-input service time be $L'$ in the same units as $L$.
For each fixed rank order, exclusivity implies $C/v\ge mL'$.
Increasing the other ranks' costs to the heavy triple cannot shorten any
path. The corresponding uniform construction bounds $C/v$ above by
$mL'+O(p)$, with the explicit excess above. For interleaving take complete
groups. Hence the limiting throughput relative to balanced work is exactly
$L/L'$ wherever the slow rank sits. Deferred W cannot recover this loss.

Scaling the **whole** rank by $1+\alpha$ gives $1/(1+\alpha)$.
Scaling only F gives $L/(L+\alpha a)$ for the pipeline, even though the
forward service rate drops by $1/(1+\alpha)$. For unit costs and
$\alpha=1/2$, these pipeline ratios are $2/3$ and $6/7$ respectively.
The heterogeneous fixtures clear all denominators and verify the finite
lower and upper bounds on the actual issue times.
