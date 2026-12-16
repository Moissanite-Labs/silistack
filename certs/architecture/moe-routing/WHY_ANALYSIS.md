# Why routing objectives come apart

A batch can have ample total capacity and still lose half its tokens.
The reason is visible in one 16 by 8 matrix. We use zero-based indices,
$k=1$, $\gamma=1$ and $C=2$. All results in the first three sections use
the same matrix unless an alternative is explicitly specified.

## 1. Why does an expert overflow?

Each row chooses its largest $k$ scores. A row has no information about
the choices of the other rows. A repeated small advantage can therefore
concentrate the whole batch. In a learning system, a frequently selected
expert can get more updates, improve on the inputs it already wins and
attract more of them. This feedback requires particular learning dynamics.
The static example proves concentration without assuming any training
trajectory. Capacity truncation can also limit the feedback.

### A common instance

Write $p_{te}=a_{te}/100$ and $S_{te}=16-t+p_{te}$. Each row of $p$
is a positive probability vector. We use it as the gate distribution
and $S$ for ranking. The offset cancels in every within-row comparison.

| Tokens | Integer row $a_t$ |
|---|---|
| 0, 1 | $(21,1,1,1,19,19,19,19)$ |
| $2+2j,3+2j$ for $0\le j<4$ | Start with row 0. Move one unit from column $4+((j+1)\bmod 4)$ to column $4+j$. |
| $10+2j,11+2j$ for $0\le j<3$ | Start with $(1,1,1,1,18,18,18,18)$. Replace entry $1+j$ with 25. |

Loads before admission are $(10,2,2,2,0,0,0,0)$. The first ten tokens
can reach only expert zero under fixed top-1 choices. At most two of
them fit. Greedy admission in token order loses tokens 2 through 9.
The complete eligibility graph can accommodate all sixteen.

### Why does a cut settle this exactly?

For general $T,E,k$, use $C=\lceil\gamma kT/E\rceil$. Give each
source-to-token arc capacity $k$, each eligible token-to-expert arc
capacity one, and each expert-to-sink arc capacity $C$. A unit arc
prevents one token from using an expert twice. Fix the tokens $U$ on
the source side of a cut. Putting expert $e$ on that side costs $C$.
Putting it on the other side costs $d_U(e)$, the number of incident
edges from $U$. Each expert can be placed independently. Minimizing
over cuts and using integral max-flow gives the precise missing demand

$$
D=kT-F_{\max}
=\max_{U\subseteq [T]}\left(k|U|-\sum_e\min(C,d_U(e))\right).
$$

Zero missing demand is equivalent to all these inequalities holding
with nonpositive right-hand expressions. A feasible flow and a matching
cut prove optimality. Residual reachability after the last augmentation
supplies $U$. The simpler test $k|U|\le C|N(U)|$ can miss a unit-edge
bottleneck. With rows $(012),(012),(012),(03)$ denoting sets of IDs
and $k=C=2$, every neighborhood passes that test. Degrees $(4,3,3,1)$
can carry only seven of eight units.

With exactly $k$ edges in every row, requests do not compete for a
choice of substitutes. Greedy fills $\min(C,L_e)$ at each expert. The
all-token cut proves that its rejected **assignment** count is exactly
$\sum_e(L_e-C)_+$. The same number need not bound fully uncovered tokens
from below. For rows $(0,1),(0,2)$ at $C=1$, one edge drops and both
tokens retain service. Allowing substitutes also changes the graph,
so a cut for fixed choices need not obstruct reassignment.

### What does load entropy preserve?

For $M=\sum_e L_e>0$, set $f_e=L_e/M$. The exact encoding is

$$
R=\frac{M^M}{\prod_{L_e>0} L_e^{L_e}},\qquad
H_2(f)=\frac{\log_2 R}{M},\qquad
\log_2 E-H_2(f)=\frac{\log_2(E^M/R)}{M}.
$$

The program retains the rational argument of the logarithm. In the
example $E^M/R=5^{10}$, hence the deficit is $(5/8)\log_2 5$ bits.
Entropy summarizes loads and discards the identity of the tokens that
lost their assignments.

## 2. Why can a smaller auxiliary loss accompany more drops?

Let $P_e=T^{-1}\sum_t p_{te}$, $u_e=1/E$ and $A=E f^\top P$.
Normalize $f$ over all $kT$ requests before clipping. Then

$$
A=1+E(f-u)^\top(P-u).
$$

When $f=P$, Cauchy–Schwarz gives $E\sum f_e^2\ge(\sum f_e)^2=1$.
Equivalently, the excess is $E\|f-u\|_2^2$. Equality in this restricted
case holds exactly at uniformity. For unequal vectors even $A=1$ is
ambiguous, since one uniform vector suffices.

The common instance gives

$$
f=(10,2,2,2,0,0,0,0)/16,\quad
P=(216,64,64,64,298,298,298,298)/1600.
$$

The four unused experts each receive more mean probability than the
most requested expert. The centered inner product is $-41/1600$.
Consequently $A=159/200$, while replacing $P$ with $f$ gives $7/2$.
This is a Goodhart counterexample to using the cross term alone as a
certificate of balance.

### Does literal softmax change the conclusion?

The first gate is rational by construction. A separate example uses
rational **logits** and the actual exponential normalization. Keep the
same winners. For each row give its winner score zero, the other three
experts among IDs 0 through 3 score $-5$, and the last four score
$-1/10$. Put $x=\exp(-5)$ and $y=\exp(-1/10)$. Every denominator is
$1+3x+4y$. Thus

$$
A=\frac{112+144x}{32(1+3x+4y)}
< \frac{112+144/100}{32(1+4\cdot9/10)}
=\frac{709}{920}<1.
$$

Indeed $\sum_{j=0}^{6}5^j/j!>100$ and $\exp(-1/10)>1-1/10$.
The implementation checks the rational bound without claiming a
rational value for either exponential. All eight drops remain.

### Why can gradients interfere?

On a region of constant hard choices, or when those choices are
detached, the softmax derivative with respect to a logit $z_{tj}$ is

$$
\frac{\partial A}{\partial z_{tj}}
=\frac{E}{T}p_{tj}\left(f_j-\sum_i f_i p_{ti}\right).
$$

This term pushes down the score of a busy expert even on an input
where the task gradient favors that expert. If the two gradients have
negative inner product, adding the auxiliary term reduces the task's
first-order descent for a fixed learning rate. They need not oppose
each other on every batch. Separate routing prices remove this direct
gradient contribution. They still change the experts trained on each
input.

## 3. Why does a bias have an optimization meaning?

Maximize $\sum_{te} S_{te}x_{te}$ over $0\le x_{te}\le1$, row sums
$k$ and column sums at most $C$. This is the previous integral network
with full row demand and costs $-S$. Its feasible vertices are integral
by network flow integrality. Rational scores can be scaled to integers
without changing the maximizers.

Use nonnegative prices $\lambda_e$ for the upper bounds and let
$b_e=-\lambda_e\le0$. Relax the column constraints. Maximizing each
remaining row independently gives the convex dual upper bound

$$
D(b)=\sum_t \operatorname{TopSum}_k(S_t+b)-C\sum_e b_e.
$$

For a feasible assignment $X$ with loads $L$, the gap decomposes into

$$
D(b)-\langle S,X\rangle =
\sum_t\left[\operatorname{TopSum}_k(S_t+b)-
\langle S_t+b,X_t\rangle\right] + \sum_e(-b_e)(C-L_e).
$$

Every term is nonnegative. Zero gap requires optimal adjusted row
choices and zero price on every slack column. These are discrete
transport potentials. For $k=1$ the maximizer cells are the regions
where one shifted score dominates all competitors. A geometric
Laguerre diagram additionally requires the corresponding distance
structure. For $k>1$ it is essential to keep the distinct-edge bounds.

### What exactly does a dynamic update optimize?

Holding other biases fixed, let $h_t$ be the kth largest adjusted
score among the other experts minus $S_{te}$. For $k<E$, the part of
the dual depending on the new bias $z$ is

$$
\sum_t(z-h_t)_+-Cz,\qquad z\le0.
$$

For $0<C<T$ the interval between the Cth and (C+1)th ordered
thresholds minimizes the unconstrained function. Clip a point in
that interval to the nonpositive half-line. This is coordinate descent
on $D$ or coordinate ascent on $-D$. Away from ties, the slope of
$D$ is $L_e-C$. A projected step proportional to $C-L_e$ follows the
negative subgradient. A fixed sign-only update has no general guarantee
of solving the coordinate problem or reaching equilibrium.

For expert 0 the first two thresholds are $-2/100$ and the next eight
are $-1/100$. Their boundary midpoint $-3/200$ gives strict winners.
The other biases remain zero. Each expert gets exactly two tokens.
The primal score is $136+(2\cdot21+8\cdot20+6\cdot25)/100=3488/25$.
The adjusted maxima lose $6/200$ in total and the price term adds
it back. No gap or drops remain.

The cyclic family in the report sets $T=E$, $C=k$ and
$S_{te}=((t+e)\bmod E)+2E\,\mathbf{1}_{e=0}$. Every feasible
assignment must collect the bonus exactly $k$ times. Cancel it with
$b_0=-2E$. The remaining top sets rotate through all experts and
simultaneously achieve every row maximum. Across all sixteen shapes,
the initial $E-k$ missing assignments become zero.

### Where can the update fail?

With three identical rows $(1,1,0)$ and $k=C=1$, the midpoint rule
leaves $b=0$ unchanged in every coordinate. The dual is 3. A joint
move to $(-1,-1,0)$ reduces it to 2, attained by a bijection. Even
at that optimum independent lowest-ID tie-breaking selects expert 0
three times. Prices alone do not specify a feasible resolution of ties.
The solver therefore builds a primal flow by shortest augmenting paths
and returns both the chosen edges and residual potentials. The checker
evaluates the gap separately.

### Why does expert choice starve tokens?

Fixing exactly $C$ choices per expert and removing the row constraints
separates the optimization by column for $C\le T$. Exchanging any
selected score for a larger unselected score improves that column.
Taking each column's top $C$ is therefore optimal for this different
problem. In the common instance the row offsets dominate the probability
differences. Every column selects tokens 0 and 1. The objective is 250,
each column has load two, and fourteen rows are empty. The two hubs
receive eight experts each. The higher score is attainable because
the row obligations were removed.

Adding a row constant changes every feasible fixed-row objective by
the same amount. It can change column rankings arbitrarily. This is
the precise obstruction to transferring a token-coverage guarantee
from independent column optimization.

## 4. Why do exact and machine rankings disagree?

The native path ranks $\mathrm{RN}(\mathrm{RN}(S)+\mathrm{RN}(b))$
using finite binary32 round-to-nearest-even. Exact conversion can
already change a score. Addition can create another tie. For the two
scores $(1,1)$ and biases $(0,2^{-24})$ the exact winner is 1. The
second adjusted score rounds to 1, so the lower ID wins. If every
adjusted score changes by at most $\epsilon$ and the exact kth gap
exceeds $2\epsilon$, every selected score remains above every excluded
one. This protects the set. Its internal order can still change.
The oracle computes the actual row error by rational arithmetic,
including subnormal rounding and carries between binades.

## Scope and novelty

**N0** covers matching, LP duality, the entropy identity, the loss
decomposition, floating-point rounding and the routing algorithms.
**N1 candidate** describes the combined worked counterexample and its
reproducible implementation checks. This is a local engineering and
counterexample label only. Priority is unassessed. The finite results
give no estimate of routing behavior on trained networks, no convergence
theorem for online updates and no end-to-end inference speedup.
