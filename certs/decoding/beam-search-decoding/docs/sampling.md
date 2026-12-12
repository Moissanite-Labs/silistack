# Sampling certificates

[The data](../data/sampling.jsonl) contains 450 selections, two tie cases,
two compositions, three repetition cases and four rounded scans. Integer
weights $w_i$ encode $p_i=w_i/\sum_j w_j$. Fractions appear as reduced
strings. Indices start at zero.

## Selection and error

Rank tokens by descending mass, then by increasing token ID. Write $A_i$
for the set of tokens ahead of $i$. The generator sorts. The verifier checks
each membership directly.

| Rule | Retain $i$ exactly when |
| --- | --- |
| Top-$k$, $1\le k\le V$ | The number of tokens in $A_i$ is less than $k$. |
| Nucleus, $0<r\le 1$ | $\sum_{j\in A_i}p_j < r$ |
| Min-$p$, $0\le t\le 1$ | $p_i\ge t\max_j p_j$ |

The nucleus condition includes the first token reaching the cutoff and
excludes every subsequent token. The field **keep** lists selected IDs
in ascending order. The positive support excludes any selected zeroes,
which can occur for large $k$ or $t=0$.

Each rule retains a maximiser. For retained set $S$ the mass
$M=\sum_{i\in S}p_i$ is positive, so $q_i=p_i\mathbf{1}_{i\in S}/M$
sums to one. The increase on $S$ totals $1-M$. The decrease on the
complement also totals $1-M$. Consequently

$$
\mathrm{TV}(p,q)=\frac{1}{2}\sum_i|p_i-q_i|=1-M.
$$

For any real $c>0$, $cp_i\ge t\max_j(cp_j)$ is equivalent to
$p_i\ge t\max_j p_j$. Adding a common offset $b$ to the logits multiplies
all exponential weights by $e^b$. Normalisation supplies another positive
factor. This proves min-$p$ invariance in exact arithmetic, including
equality at the boundary. Rounding and underflow fall outside this argument.

The grid exhausts the 45 ordered nonnegative triples summing to eight.
Each triple is tested at $k=1,2,3$, $r=1/4,1/2,3/4,1$ and
$t=0,1/2,1$. The verifier also compares the min-$p$ decisions under
two positive rescalings.

## Equal scores and tie policies

For $p=(1/4,1/2,1/4)$, both $k=2$ and $r=3/4$ cut a tie in half.
A stable sort of the reverse traversal puts token 2 before token 0,
as could a sort with unspecified tie order.

| Policy | IDs | $M$ | $q$ |
| --- | --- | --- | --- |
| Increasing ID | 0, 1 | $3/4$ | $(1/3,2/3,0)$ |
| Reverse traversal, stable | 1, 2 | $3/4$ | $(0,2/3,1/3)$ |
| Include the entire tie | 0, 1, 2 | $1$ | $(1/4,1/2,1/4)$ |

The first two outputs have mutual TV $1/3$ and each is at TV $1/4$
from the input. **Permuting exact ties cannot change the retained mass.**
Every sorted list has the same sequence of numerical scores. Top-$k$
takes a fixed number of terms and nucleus reaches its cutoff at the same
rank. Including the entire tie changes the rule and can increase mass.
A fixed secondary key gives reproducible token identities given identical
scores. Increasing ID is one such choice.

## Order of operations

Let $P$ denote nucleus at $r=7/12$ and let $p=(1/2,1/3,1/6)$.
Renormalise after every operation. Temperature $T$ maps each probability
to a weight $p_i^{1/T}$. Choosing $T=1/2$ makes all weights rational.
Here $P(p)=(3/5,2/5,0)$.

| Operation $A$ | $A(p)$ | $P(A(p))$ | $A(P(p))$ | TV between final outputs |
| --- | --- | --- | --- | --- |
| Top-2 | $(3/5,2/5,0)$ | $(1,0,0)$ | $(3/5,2/5,0)$ | $2/5$ |
| Temperature $1/2$ | $(9/14,2/7,1/14)$ | $(1,0,0)$ | $(9/13,4/13,0)$ | $4/13$ |

Both operations lift the largest probability strictly above $7/12$.
Applying nucleus first retains two tokens. The verifier compares integer
weights before division and checks each intermediate distribution.

## Repetition penalty

Use logits in base-two units and hold the competing logit at zero. The
repeated token has probability $2^z/(1+2^z)$, strictly increasing in $z$.
For $\theta>1$ and $z<0$, $\theta z<z<z/\theta$. Dividing increases the
repeated token's probability. The sign-aware rule uses
$\min(\theta z,z/\theta)$. With $\theta=2$ the exact probabilities are

| $z$ | Original | Always divide | Sign-aware |
| --- | --- | --- | --- |
| $-2$ | $1/5$ | $1/3$ | $1/17$ |
| $0$ | $1/2$ | $1/2$ | $1/2$ |
| $2$ | $4/5$ | $2/3$ | $2/3$ |

The same monotonicity holds with any fixed positive sum of competing
weights. Simultaneous changes to several logits require a separate comparison.

## Strict cumulative rounding flips

Use sequential addition with round-to-nearest, ties-to-even after each
step. Let $s$ be the significand precision including the leading bit,
$D=2^{s+2}$ and $\epsilon\in\{-1,1\}$. Start at $1/2$ and add
$1/8+2\epsilon/D$ three times. For $\epsilon=1$ append $1/8-6/D$.
For $\epsilon=-1$ append two copies of $1/16+3/D$. These sorted inputs
sum to one and every term is exactly representable.

The spacing on $[1/2,1)$ is $4/D$. Each of the first three additions lands
halfway between neighbours. The even neighbour gives successively $5/8$,
$3/4$, $7/8$. At rank four

$$
C_4=7/8+6\epsilon/D,\qquad
r=7/8+4\epsilon/D,\qquad
\widehat C_4=7/8.
$$

The representable cutoff lies strictly between the exact and rounded
prefixes. Both scans stay below $r$ through rank three.

| Format | $s$ | $r$ | Exact count | Rounded count |
| --- | --- | --- | --- | --- |
| binary32 | 24 | $14680065/16777216$ | 4 | 5 |
| binary32 | 24 | $14680063/16777216$ | 5 | 4 |
| bfloat16 | 8 | $225/256$ | 4 | 5 |
| bfloat16 | 8 | $223/256$ | 5 | 4 |

The generator rounds rational sums to the nearest multiple of the local
spacing. The verifier checks exact representability before converting each
sum to binary32. For bfloat16 it checks the intermediate binary32 value is
exact, then rounds the low 16 bits away using the retained parity bit.
These examples isolate the accumulator. A wider accumulator or a different
reduction order can yield different boundaries.

## Corruption checks

The verifier perturbs every scalar field in every record. It also tests
alternative tie policies, strict versus inclusive thresholds, swapped
operator order, wrong-sign penalties and omitted rounding. Four further
checks cover duplicate keys, boolean substitution for integer zero, a
missing newline and a misplaced row. These tests run on the mathematical
checker independently of file digests.
