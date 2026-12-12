# Proofs and constructions

## Exact output error

Fix a probability row $p$ and rational vectors $V_j$. For a subset $S$ put
$\alpha=\sum_{i\in S}p_i>0$, $\delta=1-\alpha$ and
$O_S=\sum_{i\in S}p_i V_i/\alpha$. The full output is $O=\sum_i p_i V_i$.
For $\delta>0$, define $O_{\bar S}$ by the same rule on the complement.
Splitting the sum gives

$$
O=\alpha O_S+\delta O_{\bar S},\qquad
O_S-O=\delta(O_S-O_{\bar S}).
$$

The difference of the centroids is a convex combination of pairwise differences,

$$
O_S-O_{\bar S}=
\sum_{i\in S,\,j\notin S}
\frac{p_i p_j}{\alpha\delta}(V_i-V_j).
$$

The coefficients are nonnegative and sum to one. For any norm the triangle
inequality bounds this combination by the maximum pairwise distance. A second
application bounds each distance by twice the maximum norm. Thus for
$r\in\{2,\infty\}$,

$$
\lVert O_S-O\rVert_r
\le \delta\max_{i,j}\lVert V_i-V_j\rVert_r
\le 2\delta\max_i\lVert V_i\rVert_r.
$$

If $\delta=0$, the omitted weighted sum vanishes and $O_S=O$. The record
uses `null` for the undefined evicted centroid. Zero retained mass is excluded.
Euclidean quantities are compared after squaring, which preserves the order
of nonnegative quantities and keeps the calculation rational.

Set $V_i=u$ on $S$ and $V_j=-u$ elsewhere. The gap in each inequality is
zero for either norm. For example, retaining indices 0 and 2 of
`antipodal` gives $\alpha=3/13$, $\delta=10/13$, $u=5/2$ and error
$50/13$. The vector case uses $u=(3,-3,3)$. The records also include the
reverse partitions, constant values, zero probabilities and a singleton.

## A necessary sink on four trajectories

At each query $t=16W,\ldots,16W+7$ for $W\in\{2,4,8,16\}$ the available
indices are $0,\ldots,t$. Set $p_0=3/4$, $\varepsilon=1/1024$ and divide
$\varepsilon$ equally over positions $1,\ldots,t-W+1$. The final $W-1$
positions share $1/4-\varepsilon$ equally. Values are $+1$ at 0 and $-1$
elsewhere, giving $O=1/2$.

Every positive-mass subset missing 0 retains at most $1/4$ and outputs
$-1$. Its error is exactly $3/2$. In particular, the latest $W$ positions
retain $1/4-\varepsilon+\varepsilon/(t-W+1)$. StreamingLLM's sink plus
the latest $W-1$ positions retains $1-\varepsilon$ at the same budget.
The omitted centroid is $-1$, so the error is

$$
\frac{(3/2)\varepsilon}{1-\varepsilon}=\frac1{682}.
$$

The error ratio is 1,023. Sink retention is necessary for error below $3/2$
on this family. Mass loss alone cannot force output error for arbitrary
values, as the constant-vector instance shows.

## Fixed subsets and online decisions

For an exogenous sequence on a fixed support let $c_i=\sum_t p_{ti}$.
The total mass retained by a single size-$B$ subset is

$$
\sum_t\sum_{i\in S}p_{ti}=\sum_{i\in S}c_i.
$$

Swapping a selected index for an excluded one of higher score increases
the objective. Repeating yields a top-$B$ set, hence an optimum. The
argument also applies to changing rows when the subset must remain fixed.
For the stationary records, the same normalized row is repeated $n+1$
times. The latest $B$ indices form a fixed suffix. The records give its
total shortfall, the maximum and the number of maximizing subsets.
Tied eviction removes the smallest index first.

The online H2O rule used here starts empty. At step $t$ it adds token $t$
with score zero and normalizes the current weights over residents plus that
arrival. It adds each live probability to the corresponding score. On
overflow it deletes the unpinned minimum (score, index), possibly the new
arrival. Deleted tokens cannot reenter. The stored budget is $B$ after the
update. We evaluate post-eviction mass using the original full distribution.
This is a cumulative-score policy without a reserved recent region.

For the moving examples, the first $B$ rows are uniform over the available
prefix. At each of the next $2B$ steps the first $B$ tokens have weight 32
each, the arriving token has weight 1, and all other weights vanish. Each
early token outranks the arrival even from its current increment alone.
By induction the same $B$ tokens survive and attain the per-row optimum
$32B/(32B+1)$. On overflow number $k$ starting at 1 the sliding window
retains $(32\max(B-k,0)+1)/(32B+1)$.

| Budget | Steps after filling | Subsets enumerated | Sum of H2O mass minus window mass |
| ---: | ---: | ---: | ---: |
| 2 | 4 | 34 | 44/13 |
| 3 | 6 | 209 | 474/97 |
| 4 | 8 | 1,286 | 824/129 |

## An irreversible retrieval loss

Take $B\in\{2,4,8\}$. Token 1 has value $M>0$ and all others have value
$-M$. The records use $M=1$. Start with weights $[1]$ and $[4095,1]$.
For $2\le t\le 2B$ assign $2049-t$ to token 0, one to each position
$1,\ldots,t-1$ and 2048 to token $t$. The full denominator is 4096.

At the first overflow $t_1=B$, token 1 has score $B/4096$. Token 0 has
at least one and every other rival at least $1/2$. The unique victim is 1.
Token 0 survives subsequent steps because it starts ahead and gains at least
as much as any other old token, while each newcomer starts below one.

At $t_2=2B+1$ set weights $[1,q-1,0,\ldots,0]$ for an integer $q>10$.
The full needle mass is $1-1/q>9/10$. Without the needle the output is
$-M$ before and after the last eviction. Pinning token 1 preserves both
nonzero weights and restores the full output. Thus

$$
O=(1-2/q)M,\qquad
\lvert O_{\rm greedy}-O\rvert=2M(1-1/q).
$$

The examples use $q=16,256,65536$. The early sequence is independent of
$q$, so any proposed uniform bound below $2M$ fails for sufficiently large
$q$. The envelope gives strict error below $2M$ whenever retained mass is
positive. Consequently **$2M$ is the supremum**. At zero retained mass the
renormalized output is undefined.

The construction extends to any $B\ge2$ by replacing 4096 with
$D=4(B+1)$, using weights $[D-1,1]$ at step 1 and $D/2$ for the new
arrival thereafter. Token 0 gets the remainder after assigning one to
each old nonzero index. Its weight stays positive through $2B$ and the
first victim has score $B/D<1/2$. More generally, once an index has been
discarded, an adversary can put nearly all future mass there. With no
reload and unrestricted targets, protecting every possible target
requires keeping all of them.

## Rounded scores

Use round-to-nearest with ties to even after every addition. The
significand widths including the leading bit are 11 for binary16 and 8
for bfloat16. All nonzero operands and results in these examples are
normal and finite. Each run contains a count and a four-token probability row.

* **Tail loss.** Apply each coordinate unit vector once, then add
  $(1,0,15,4080)/4096$. The first score rounds back to one since
  $2^{-12}$ is below half a unit in the last place there. The second
  score stays at one. Exact scores select token 1. Rounded ties select 0.
* **Saturation.** For width $h$, apply each unit vector $2^h$ times.
  All four scores reach $2^h$ exactly. Add the first unit vector once
  more. The next representable number is $2^h+2$, so the midpoint rounds
  down to $2^h$. The victim again changes from 1 to 0.

The producer rounds rational multiples of the local spacing. The checker
uses integer ticks of $2^{-12}$ and tests the discarded remainder and
low significand bit at each addition.

## Integer kernels

`build/verifier --verify FILE` reads whitespace-separated decimal integers.
Begin with a record count from 1 to 512. Each record contains, in order,

1. Token count $n$, step count $s$ and dimension $d$, respectively bounded
   by 257, 64 and 8, each positive.
2. $n$ binary pin flags followed by $n$ binary keep flags. At least one
   token must be eligible for eviction.
3. $s$ rows of $n$ nonnegative integer weights. Every row must sum to the
   same $D$ with $1\le D\le10^6$.
4. $d$ rows of $n$ signed value coordinates in $[-4096,4096]$.
5. $n$ claimed column sums, the claimed victim index, the last row's kept
   mass $A>0$ and evicted mass $D-A$, then $d$ signed residuals.

For last-row weights $w_i$ and a coordinate $v_i$ the kernel computes

$$
R= D\sum_{i\in S}w_i v_i-A\sum_i w_i v_i
  = \sum_{i\in S,\,j\notin S}w_i w_j(v_i-v_j).
$$

Expanding the right side proves equality. The oracle uses the pairwise
form. Dividing by $AD$ recovers the signed output error in the stored
value units. Each moment is bounded by $4096D$ in absolute value and
$8192D^2$ bounds the subtraction, within signed 64-bit range. Both input
factors for lane multiplication fit in signed 32 bits. Widening products
and all reductions use 64-bit lanes.

The score bound $64D<2^{26}$ leaves room for a nine-bit index below the
score and a pin bit above it. The minimum packed key therefore implements
the same eligibility and tie rule as scalar comparison.
