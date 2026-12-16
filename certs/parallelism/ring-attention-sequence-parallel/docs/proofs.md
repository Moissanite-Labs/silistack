# Exact identities and limits

Let $P\ge2$, $B\ge1$ and $d\ge1$ be integers, and let $N=PB$.
A device holds $B$ queries. Each KV block contains $B$ keys and $B$ values
of dimension $d$. Token indices start at zero.

## Directed ring and storage

At round zero, device $p$ holds block $p$. A forward send moves each block
from its current device $q$ to $(q+1)\bmod P$. Induction gives the block
at device $p$ in round $t$ as $r=(p-t)\bmod P$. The inverse for a requested
pair $(p,r)$ is $t=(p-r)\bmod P$. There is exactly one such round in
$0,\ldots,P-1$. For fixed $t$ the map from $p$ to $r$ is also a permutation.

Compute on the current buffer while the next block arrives in the other.
After compute and communication finish, swap roles. The last visit needs
no incoming block. With $b_e$ bytes per element, a block occupies $2Bdb_e$
bytes. Peak KV storage is $4Bdb_e$ bytes, or $O((N/P)d)$ elements.
Replicating all KV requires $2PBdb_e$ bytes per device, a ratio of $P/2$.
This counts the two KV payload buffers only. It excludes queries, outputs,
temporary score storage and any extra staging by the transport.

## Online normalization

Fix a query row and suppress its index. For a nonempty set of keys $S$ define

$$
L_S=\sum_{j\in S}w_j,\qquad
U_S=\sum_{j\in S} w_j V_j,\qquad
O_S=U_S/L_S.
$$

Weights are positive rationals and values are rational vectors. For disjoint
blocks $A,C$, combining their states gives

$$
L=L_A+L_C,\qquad O=\frac{L_A}{L}O_A+\frac{L_C}{L}O_C.
$$

The map $(L,O)\mapsto(L,LO)$ takes this merge to componentwise addition.
It has an inverse since $L>0$. Commutativity and associativity follow,
and every permutation gives the dense result. Initialize from the first
nonempty block. A fully masked block contributes nothing and can be skipped.

For the shifted representation write $w_j=a_j2^{e_j}$ with $1\le a_j<2$
and integer $e_j$. Define $M_S=\max_{j\in S}e_j$ and $\ell_S=2^{-M_S}L_S$.
For two states choose

$$
M=\max(M_A,M_C),\qquad x=2^{M_A-M}\ell_A,\qquad y=2^{M_C-M}\ell_C.
$$

The new state is $(M,x+y,(xO_A+yO_C)/(x+y))$. Multiplying its mass by
$2^M$ recovers $L_A+L_C$ and multiplying its output by that mass in
original units recovers $U_A+U_C$. Thus combining states amounts to a
maximum and two sums. All three operations commute and associate. The
log-normalizer would be $M\log 2+\log\ell$ in natural units. Keeping
$(M,\ell)$ avoids evaluating a transcendental function.

The [ring verifier](../python/check_ring.py) simulates forwarding at
$P\in\{2,3,4,5,8,16\}$ with $B=d=3$. Each dense row is checked against
canonical order and all descending cycles, including the cycle of its
owner. Both state representations undergo 1,122 commutativity and 1,122
associativity checks each. A [binary32 counterexample](binary32.md)
shows why exact arithmetic matters.

## Causal work

Token $i$ admits $i+1$ keys. A contiguous chunk $c$ of width $h$ therefore
contributes the arithmetic series

$$
C(c,h)=\sum_{u=1}^{h}(ch+u)=ch^2+\frac{h(h+1)}{2}.
$$

For a contiguous device, $W_p=C(p,B)$. The minimum is $B(B+1)/2$,
the maximum is $(P-1)B^2+B(B+1)/2$, and the mean over all devices is
$\bar W=N(N+1)/(2P)=B(PB+1)/2$. The exact bottleneck ratio is

$$
R=\frac{W_{P-1}}{\bar W}
 =\frac{(2P-1)B+1}{PB+1}
 =2-\frac{1}{P}-\frac{P-1}{P(PB+1)}.
$$

The last term gives the finite-size gap to $2-1/P$. Taking $B$ to infinity
and then $P$ to infinity yields 2.

### Mirrored halves

Let $B=2h$. Device $p$ owns chunks $p$ and $2P-1-p$ of width $h$.
These pairs partition the $2P$ chunks. Adding their contributions gives

$$
C(p,h)+C(2P-1-p,h)=(2P-1)h^2+h(h+1)
=2Ph^2+h=\bar W.
$$

Thus the variance is zero and the peak divided by the mean is exactly one.
With the same layout for KV, the local visit contributes two triangular
pieces and one full square, or $h(h+1)+h^2=B(B+1)/2$ entries. For a remote
visit, the two chunk pairs are nested in sequence order. If $p<r$, the later
query chunk sees both key chunks and the earlier query chunk sees neither.
If $p>r$, both query chunks see only the earlier key chunk. Either case
costs $2h^2=B^2/2$.

Under a synchronous schedule that charges one unit per valid score and
zero overhead, sum the maximum work in each round. Contiguous sharding
has the local triangle followed by $P-1$ rounds with a live full square
in each. Mirrored sharding has the same local triangle followed by $P-1$
half squares. The ratio is exactly $R$. If all masked scores cost as much
as valid ones, both dense schedules can instead cost $PB^2$ per device.
Work counts alone cannot determine elapsed time.

### Cyclic stripes

Assign the stripe containing token $i$ to $\lfloor i/k\rfloor\bmod P$
for width $k$ dividing $B$. Each device gets $q=B/k$ stripes. Its load is

$$
S_p=\sum_{u=0}^{q-1} C(p+uP,k).
$$

Successive loads differ by $qk^2=Bk$, so the range is $Bk(P-1)$.
Relative to the mean the range is $2k(P-1)/(N+1)$, which is $O(1/N)$
at fixed $P,k$. In particular $k=1$ gives the token-cyclic schedule.
The claim that the absolute range is at most $B$ fails already at
$P=3,B=2$. The device sums are $1+4$, $2+5$ and $3+6$, a range of 4.

### Fully masked visits

For contiguous blocks, $r>p$ makes every key later than every query.
In round $t$, exactly the $t$ devices with $p<t$ wrap to such a block.
The masked count is $\sum_{t=0}^{P-1}t=P(P-1)/2$. Dividing by $P(P-1)$
remote visits gives $1/2$. Dividing by $P^2$ total visits gives
$(P-1)/(2P)$. There are $P-t>0$ live devices in every round.
Skipping masked arithmetic saves local work. A block may still have to
travel through that device to reach a later consumer.

## Overlap threshold

Use positive compute rate $F$ in FLOP/s and effective link rate $\beta$
in bytes/s for a one-hop payload with concurrent send and receive. Count a
multiply-add as two FLOPs. A full tile has $B^2$ scores, each charged $2d$
FLOPs for the dot product and $2d$ for the weighted value update.
The link transports $2Bdb_e$ bytes. Ignore latency, contention, startup,
drain, normalization and memory stalls. With independent compute and
transfer, the concurrent step takes $\max(T_{\rm comp},T_{\rm comm})$.

$$
T_{\rm comp}-T_{\rm comm}
=\frac{4B^2d}{F}-\frac{2Bdb_e}{\beta}
=\frac{2Bd}{F\beta}(2B\beta-b_e F).
$$

The prefactor is positive. Compute covers transfer exactly when
$B\ge B^*=b_eF/(2\beta)$, with minimum integral size $\lceil B^*\rceil$.
For any smaller positive block the exposed communication time is
$2Bd(b_eF-2B\beta)/(F\beta)>0$. Adding devices at fixed $B,F,\beta,b_e$
cannot remove this time. At fixed $N$, increasing $P$ reduces $B=N/P$.
A masked kernel doing fewer FLOPs can have a different threshold.
