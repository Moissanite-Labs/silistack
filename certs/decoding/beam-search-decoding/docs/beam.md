# Beam search on finite probability trees

A digit denotes one token. Leaves terminate the sequence, including at different
depths. Children carry positive conditional probabilities summing to one.
Omitted edges have probability zero. Ties favour the lexicographically smaller
path. Each entry in `nodes` gives the edge probability and the product $P$
from the root. The verifier multiplies the edges and checks every sibling sum.
The `dyadic` tree additionally records the integer $\log_2 P$ at each node
and checks each additive step.

For $D(n)=((5+n)/6)^\alpha$, the final score is
$S(x)=\log P(x)/D(|x|)$. For nonnegative integer $\alpha$,

$$
S(x) \ge S(y) \iff
P(x)^{(5+|y|)^\alpha} \ge P(y)^{(5+|x|)^\alpha}.
$$

This follows by multiplying by positive denominators and exponentiating.
The verifier reduces the exponent ratio and compares integer cross products.
General rational probabilities can have irrational logs.

## Beam semantics

Each round expands all live paths once. Completed paths carry over unchanged.
All policies rank the final survivors by $S$.

| Policy | Paths kept after expansion |
| --- | --- |
| `joint` | Best $B$ by $S$, counting completed paths against capacity |
| `raw` | Best $B$ by $P$, also counting completed paths |
| `separate` | Best $B$ live paths by $P$ and every completion seen so far |

A trace lists each retained set in lexical order. For every round the verifier
checks feasibility, capacity and every survivor against every excluded rival
for the same slots. It checks the reported MAP and optimal normalised leaf
against the entire tree.

## Minimal MAP failures

The first three trees have fixed depth and $\alpha=0$. All policies return
the same results. Entries give a path and its probability in hundredths.

| Tree | Vocabulary | Depth | Width 1 | Width 2 | Width 3 | Unique MAP |
| --- | ---: | ---: | --- | --- | --- | --- |
| `greedy` | 2 | 2 | 00, 31 | 10, 39 | 10, 39 | 10, 39 |
| `binary` | 2 | 3 | 000, 16 | 000, 16 | 100, 27 | 100, 27 |
| `ternary` | 3 | 2 | 00, 15 | 00, 15 | 20, 20 | 20, 20 |

In `greedy`, the first choice has mass $3/5$ but splits into $31/100$
and $29/100$. Its rival leads to $39/100$. In `binary`, prefix 10 ranks
third with $28/100$, behind $31/100$ and $29/100$. In `ternary`, the
first token of the optimum already ranks third.

A unary tree has one leaf. At depth one the best leaf always survives.
A binary depth-two tree has at most two first tokens, so width two considers
every leaf. The last two rows attain the minimum depth for a binary alphabet
and the minimum alphabet for depth two, respectively.

## Why a prefix score can reverse

For $0<P<1$ and any $\alpha>0$, a probability-one extension increases
$S$ strictly because the numerator stays negative while the denominator grows.
A sufficiently improbable extension decreases $S$. At equal depth, normalising
cannot change the order of live prefixes.

In `reversal`, paths 0 and 10 have identical futures, one compulsory token 0.
Write $p=21/40$ and $q=19/40$ for their masses. With $\alpha=1$,

$$
p^7 < q^6 \implies S(0)<S(10), \qquad
p^8 > q^7 \implies S(00)>S(100).
$$

Such a rational pair exists for *every* $\alpha>0$. Choose $p$ in $(1/2,1)$
and $q=1-p$ so that

$$
(8/7)^\alpha < \frac{\log q}{\log p} < (7/6)^\alpha .
$$

The ratio varies continuously from 1 to infinity, so the preimage contains
an open interval and hence a rational $p$. These inequalities give the same
reversal. A Bellman rule that merges histories with identical futures and keeps
only the higher current score can discard the optimum. Exact dynamic programming
can retain length and accumulated log probability along with the future state.

## Increasing width can lower the final score

In `mixed_drop` with $\alpha=3$, width one finishes at 0 with $7/25$.
Width two also takes prefix 1. Its two children 10 and 11 have masses
$17/125$ and $67/500$. Both displace 0 under `joint`. Even the strongest
resulting leaf, 100, has lower final score than 0. The two strict checks are

$$
(67/500)^{216} > (7/25)^{343}, \qquad
(47/1000)^{216} < (7/25)^{512}.
$$

Width three keeps 0. Both control policies retain 0 at all three widths.

For any $\alpha>0$, set $a=D(2)>1$ and $b=D(3)$. Choose a rational
$0<p<1/2$ small enough that $p^a<p/4$. Give one finished child mass $p$
and one live child $p/2$. Split the remaining mass among finitely many
finished children each below $p/2$. Width one finishes at $p$. At width
two, split the live child evenly into two live paths of mass $p/4$.
Each outranks the finished path. Split each again into $N$ equal leaves
with $p/(4N)<p^b$. All these leaves lose to the discarded path. This
construction uses rational probabilities and allows the alphabet to grow.

Separation prevents this particular eviction. It cannot guarantee monotonicity
in width. In `fixed_drop` all leaves have length four. Width one follows
000 to 0000 with mass $139/1000$. Width two brings in 10, whose children
100 and 101 have masses $250/1000$ and $230/1000$. They exclude 000 at
$140/1000$, then split. The best remaining leaf is 1000 at $130/1000$.
All three policies suffer the same strict loss.

## When stopping is safe

Let $F$ be the best finished score and $U$ the live frontier. Under raw log
scoring it suffices that $F\ge\max_{u\in U}\log P(u)$, since every later
step adds a nonpositive term. For normalised scoring, let $L$ bound final
length. Every completion $y$ of $u$ obeys

$$
S(y) \le \frac{\log P(u)}{D(|y|)}
     \le \frac{\log P(u)}{D(L)}.
$$

The second inequality uses the nonpositive sign of the numerator. Stop if
$F$ reaches the largest such upper bound. Equality excludes a strict gain.
To certify the exact tie winner, require strict separation or also rule out
an earlier tied path. A bound over the surviving frontier says nothing about
already pruned subtrees.

The `stopping` field covers every full-tree depth with both live and finished
paths. It records the raw test, the naive current-score test, the length-bound
test, and the result of exhausting all leaves for the normalised objective.
In `unsafe`, the finished $51/100$ beats the open $49/100$ at depth one.
The latter extends with certainty and wins because
$(49/100)^6>(51/100)^7$. In `dyadic` at depth three, the live mass is
$1/4$ and $L=4$. Its upper bound in bits is $-4/3$, strictly below the
finished score $-1$.
