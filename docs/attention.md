# Exact online attention and split-KV reduction

## Domain

Fix a query $i$ and a nonempty visible key set $J$. Write $s_j=s_{ij}$
and let $s_j\in\mathbb Z$, $b\in\mathbb Q_{>0}$ and $V_j\in\mathbb Q^{d_v}$.
The scores in the tests are integer dot products plus row offsets. Any square
integer score matrix $S$ can also be realized by $Q=I$ and $K=S^\top$.
Negative exponents are rational reciprocals. For $b>1$ the maximum gives
the largest weight and all rescaled weights are at most one.

The dense row has mass $Z=\sum_{j\in J}b^{s_j}$, moment vector
$U=\sum_{j\in J}b^{s_j}V_j$ and output $O_i=U/Z$. The certificates
use these powers in place of a natural exponential. They do not assume
that a rounded implementation of the exponential respects exact identities.

## Invariant for any tile partition

For a nonempty subset $A$ of visible keys define the state

$$
m_A=\max_{j\in A}s_j,\qquad
\ell_A=\sum_{j\in A}b^{s_j-m_A},\qquad
u_A=\sum_{j\in A}b^{s_j-m_A}V_j.
$$

Thus $b^{m_A}(\ell_A,u_A)$ is exactly the unscaled pair of sums for $A$.
Represent the empty set by a separate identity with no finite maximum.

Suppose a streamed prefix has state $(m,\ell,u)$ and the next tile
contributes the nonempty set $B$. Use $M=\max(m,\max_{j\in B}s_j)$ and update

$$
(\ell',u')=b^{m-M}(\ell,u)+
\sum_{j\in B} b^{s_j-M}(1,V_j).
$$

The first term equals the old prefix sum expressed at $M$ because
$b^{m-M}b^{s_j-m}=b^{s_j-M}$. For the first nonempty tile take just the
second term. An empty tile leaves the state unchanged. Induction proves
the invariant for every row irrespective of the query tile boundaries,
the key tile lengths or the last partial tile. At completion $\ell>0$
and $u/\ell=U/Z$. A wholly masked row has no such quotient.

## FlashDecoding trees

Each split computes its own state. For any node with nonempty children
indexed by $t$, merge them by

$$
M=\max_t m_t,\qquad
\ell=\sum_t b^{m_t-M}\ell_t,\qquad
u=\sum_t b^{m_t-M}u_t .
$$

Discard empty children and return the identity if none remain.
Multiplying the last two expressions by $b^M$ recovers the sums of
the children's unscaled masses and moments. For disjoint key sets this
is exactly the state of their union. Union is associative and commutative,
so induction over the tree proves the result for every fan-in and order.
The verifier checks the **state** as well as the quotient. Multiplying
both sums by an incorrect common factor could preserve the quotient.
Every split, including a masked split, must occur exactly once.

## Invariances and bounds

Adding an integer $c_i$ to every score in a row multiplies $Z$ and $U$
by $b^{c_i}$ and adds $c_i$ to the maximum. Neither the rescaled sums
nor the quotient change. The coefficients $p_j=b^{s_j}/Z$ on visible
keys are positive and sum to one. The output is therefore in the convex
hull of the visible value vectors. In particular, for each coordinate $k$,

$$
\min_{j\in J}V_{jk}\le O_{ik}\le\max_{j\in J}V_{jk}.
$$

For any rational affine map $x\mapsto Ax+a$, the combination of transformed
values equals $AO_i+a$ by linearity and $\sum_j p_j=1$. The tests mix
coordinates, translate them and check a constant column as well.

## What the verifier enumerates

- `dense.py` stores two square tables, normalizes the probability vector
  and computes raw moments separately. `online.py` holds a score tile
  and the current query tile's states. `decode.py` computes split summaries
  and divides by positive powers when merging. None imports another or
  shares a score, reduction or normalization routine.
- The fixtures use lengths 1, 4, 5, 9, 11 and 13, full and causal masks,
  and both zero and signed row shifts. The grid sweep crosses all query
  and key sizes in $\{1,2,3,4,8\}$ and adds uneven boundaries. At length
  five it covers all $16^2$ pairs of interval partitions. Equal endpoint
  lists within a case and shift are counted once.
- Trees include left and right folds, balanced binary and ternary
  reductions, a reordered reduction and a single multiway node. At length
  five the verifier tries every interval partition and every ordered
  tree without unary nodes for that partition. There are 1, 1, 3, 11
  and 45 such shapes on one through five leaves. For four splits it also
  tries every permutation of the leaves.
- `mutations.py` substitutes 17 arithmetic, indexing or masking errors
  in temporary copies of the three implementations. An edit passes the
  mutation test only when the verifier detects a numerical mismatch.
  Further tests reject missing or repeated splits and invalid partitions.
