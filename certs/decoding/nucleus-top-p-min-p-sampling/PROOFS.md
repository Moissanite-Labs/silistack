# Exact decoding laws and boundary examples

Write $x_1\ge\cdots\ge x_V\ge0$ for the token probabilities, with $\sum_i x_i=1$, and put $F_j=\sum_{i=1}^j x_i$, $F_0=0$. The cumulative threshold is $p$ and the relative threshold is $\tau$, both in $(0,1]$. Top-k takes $1\le k\le V$. A filter conditions on the tokens it keeps. Until the section on ties, equal masses retain their input order.

A prefix length counts positions. A position of zero mass never belongs to the positive support of a probability law. Proofs below use one-based ranks. Stored token labels and sample indices start at zero.

## Eleven results

### 1. Top-k and the first nucleus crossing

We have $x_1\ge 1/V>0$, so every Top-k prefix has positive mass. Its conditional probabilities are $x_i/F_k$ for $i\le k$. Since $F_0<p\le F_V$, the set of indices with $F_j\ge p$ has a least member $m$. It is the unique index satisfying

$$
F_{m-1}<p\le F_m .
$$

Indeed, a smaller index fails the right inequality and a larger one fails the strict left inequality. In particular $m\ge1$ and $x_m>0$. At $p=1$ the crossing is the last positive token, even if zeros follow. The first crossing is unique for a fixed order. Equal probabilities can make the identity of the token depend on that order.

### 2. Min-p always keeps a maximum

The test $x_i\ge\tau x_1$ holds at $i=1$ since $\tau\le1$. Monotonicity of the sorted probabilities makes the retained set a prefix. Its last rank $h$ satisfies $x_h/x_1\ge\tau$ and either $h=V$ or $x_{h+1}/x_1<\tau$. Equality is included, so $\tau=1$ keeps every maximiser. Zeros never qualify.

### 3. Conditioning orders the two compositions

Write $M(t)$ for the first crossing of $t$ in the original law. After Top-k, the first $j\le k$ entries have cumulative mass $F_j/F_k$. The two final lengths are therefore

$$
a=M(pF_k),\qquad b=\min(k,M(p)).
$$

Since $pF_k\le p$ and $pF_k\le F_k$, monotonicity gives $a\le b$. Equality is possible. Each output law is the original law conditioned on the corresponding final prefix because the intermediate normalising factor cancels.

**Counterexample to commutation.** Take masses $(5,3,2)$, $k=2$ and $p=3/5$. Then $pF_k=12/25<1/2<p$. Top-k followed by Top-p returns $(1,0,0)$. The reverse order returns $(5/8,3/8,0)$.

### 4. Renormalisation and total variation

For any non-empty prefix of mass $Z>0$, define $y_i=x_i/Z$ on it and $y_i=0$ outside. If the removed mass is positive, sortedness makes every retained probability positive and $Z<1$, so $y_i>x_i$ throughout the prefix. The gain inside is $Z(1/Z-1)=1-Z$, exactly the loss outside. Thus

$$
d_{\rm TV}(x,y)=\tfrac12\sum_i |y_i-x_i|=1-Z.
$$

For a nucleus, or any prefix meeting the target, $Z\ge p$ gives $d_{\rm TV}\le 1-p$. Equality holds at an exact crossing. An arbitrary Top-k prefix need not meet that target.

### 5. Entropy contracts, with a sharp greedy limit

Let $H(x)=-\sum_{x_i>0}x_i\log x_i$. Under the original law, take the mean of $-\log x_i$ separately inside and outside a prefix of mass $0<Z<1$. Call the two means $A$ and $B$. Sortedness gives $A\le B$. Conditioning gives

$$
H(y)=A+\log Z < A\le ZA+(1-Z)B=H(x).
$$

A zero-mass tail changes nothing. With a fixed tie order, $k=1$ or $0<p\le x_1$ returns a point mass, hence entropy zero. This describes the whole interval near zero. Closing a boundary tie can retain several modes.

The certificates never evaluate a logarithm. For integer masses $w_i$ with sum $D$, store the rational

$$
E(w)=\exp(DH(x))=\frac{D^D}{\prod_{w_i>0} w_i^{w_i}},\qquad x_i=w_i/D .
$$

If the retained masses $v$ sum to $R$, compare $E(w)^R$ with $E(v)^D$. Both use the same positive exponent multiplier $DR$. A point mass gives $E=1$.

### 6. Exact inverse-CDF frequencies

Write $C_i=\sum_{j\le i}y_j$ and $C_0=0$. The half-open intervals $[C_{i-1},C_i)$ partition $[0,1)$ after empty intervals are dropped. The unique answer for $u$ is the first index with $C_i>u$. On the grid $u=j/L$, $0\le j<L$, if every $Ly_i$ is integral then interval $i$ contains exactly $LC_i-LC_{i-1}=Ly_i$ points. Conversely each frequency must be an integer multiple of $1/L$, so the divisibility condition is necessary. For retained integer masses the choice $L=R$ always works.

**Counterexample to arbitrary grids.** With probabilities $(2/3,1/3)$, both $0$ and $1/2$ lie in the first interval. A two-point grid gives frequencies $(1,0)$.

### 7. A flat vocabulary

For $x_i=1/V$, the first crossing satisfies $m-1<pV\le m$, hence $m=\lceil pV\rceil$. For every fixed positive $p$ this grows linearly in $V$. All ratios $x_i/x_1$ equal one, so Min-p always keeps $V$ tokens. With whole-group inclusion the nucleus also contains all $V$.

### 8. Temperature orders concentration

On positive entries define $q_i(\beta)=x_i^\beta/\sum_j x_j^\beta$ for inverse temperature $\beta=1/T>0$. Zeros stay zero. For $\gamma>\beta$, cross-multiplication of the two prefix sums at rank $m$ gives a difference with positive denominator and numerator

$$
\sum_{i\le m<j} x_i^\beta x_j^\beta
   (x_i^{\gamma-\beta}-x_j^{\gamma-\beta})\ge0 .
$$

Cooling therefore cannot increase the first crossing length. The ratios $(x_i/x_1)^\beta$ cannot increase either, so the Min-p count cannot grow. Differentiating $\log\sum_i x_i^\beta-\beta\sum_i q_i(\beta)\log x_i$ on the positive support gives

$$
\frac{d}{d\beta}H(q(\beta))=-\beta\,\mathrm{Var}_{q(\beta)}(\log x_i)\le0 .
$$

The derivative vanishes exactly when the positive entries are equal. Equivalently, raising temperature increases entropy strictly for any non-flat positive support. The stored rational cases use $\beta=1,2,3$, cumulative level $3/4$ and relative level $1/2$. The verifier checks prefix dominance, both counts and entropy powers.

### 9. Typical sampling by rational comparisons

Rank positive tokens by increasing distance $|-\log x_i-H(x)|$, with index order for ties. Exponentiating $D$ times this distance preserves the order. The resulting score is

$$
\max(r_i,1/r_i),\qquad r_i=x_i^D E(w).
$$

Both arguments are rational. The generator uses reciprocal ratios derived directly from the masses. The verifier uses the entropy power and the probabilities. In this order take the shortest prefix reaching the requested mass, which exists by the same monotone sum argument as in result 1.

**Counterexample to agreement with nucleus sampling.** For masses $(5,3,2)$, the score order is second, first, third. At level $1/2$ the typical set contains the second and first tokens. Top-p keeps only the first.

### 10. Relative thresholds under scaling and splitting

Multiplying every mass by a common positive factor cancels from $w_i/w_1$. Now split each token of a rejected tail into $s\ge2$ equal children, conserving total mass. The maximum is unchanged and each child is still strictly below the cutoff. All unsplit tokens keep their decisions, so the retained law is unchanged. This also holds for unequal non-negative refinements of rejected tokens.

**Counterexample to nucleus invariance.** Compare $(12,8,4,4)$ with $(12,8,2,2,2,2)$. At $\tau=1/2$ both relative filters keep $(12,8)$. At $p=13/14$ the nucleus needs 26 of 28 units. Its length changes from four to five and its mass from $1$ to $13/14$. Even the first token's conditional probability changes, from $3/7$ to $6/13$.

**Counterexample to unrestricted Min-p invariance.** At $\tau=1/3$ the cutoff is four units. Both original tail tokens qualify by equality and none of the children qualifies. The relative count falls from four to two.

### 11. Closing boundary ties restores permutation symmetry

Take the value $c$ of the last selected token and include every token with mass at least $c$. A vocabulary permutation preserves the ordered multiset of masses, hence the crossing rank and $c$. The set defined by that inequality moves with the labels, and its total mass stays fixed. After undoing the permutation the same conditional law is recovered. If a tied group straddles the boundary, no deterministic proper non-empty subset of the group is invariant under every swap within it.

**Counterexample for Top-k.** With $(3,3,2,1)$ and $k=1$, swapping the first two labels changes the winning label. Group inclusion assigns each maximiser probability $1/2$.

**Counterexample for Top-p.** With $(4,2,2,1)$ and $p=2/3$, exactly six units are needed. Either token of mass two can accompany the first. The closed law is $(1/2,1/4,1/4,0)$. For each method the certificate lists all 24 permutations, the two distinct index-based laws and the one closed law.

## Two counterexamples from binary32 addition

The [rounding witness](data/rounding.jsonl) uses a common denominator $D=2^{25}$. All six inputs and both thresholds are representable. Prefix additions round to nearest, with ties to even. In $[1/2,1)$ a binary32 step is $2^{-24}=2/D$. An odd numerator lies halfway between candidates. The numerator divisible by four has the even significand. The [verifier](rounding.py) checks this condition on each sum of the previous rounded prefix and the next exact mass.

| Rank | Mass in units of $1/D$ | Exact prefix | Sequential binary32 prefix |
| ---: | ---: | ---: | ---: |
| 1 | 16,777,218 | 16,777,218 | 16,777,218 |
| 2 | 6,291,457 | 23,068,675 | 23,068,676 |
| 3 | 4,194,305 | 27,262,980 | 27,262,980 |
| 4 | 3,145,729 | 30,408,709 | 30,408,708 |
| 5 | 2,097,153 | 32,505,862 | 32,505,860 |
| 6 | 1,048,570 | 33,554,432 | 33,554,430 |

**Early crossing.** At $23\,068\,676/D$ the rounded prefix reaches the threshold at rank two. The exact prefix needs rank three.

**Late crossing.** At $32\,505\,862/D$ the exact prefix reaches the threshold at rank five. The rounded prefix needs rank six.

## Integer implementation and scope of verification

For masses of total $D\le 2^{32}-1$, a cumulative level $a/b$ becomes the integer target $\lceil Da/b\rceil$. A relative threshold $c/d$ becomes the lower bound $\lceil w_1c/d\rceil$. With positive 32-bit numerators at most their denominators, the largest product plus denominator minus one fits in 64 unsigned bits. A nucleus of integer mass $R$ has $Z=R/D$. For a draw $j<R$ the strict sample search is the inclusive crossing of $j+1$, which cannot overflow.

The [kernels](native/kernels.c) add disjoint non-negative terms, so each partial sum fits in an unsigned 32-bit lane. A block is skipped only if its sum is strictly less than the residual target. Subtracting it preserves the first crossing in the remaining suffix. The search narrows from blocks of eight vectors to a single vector, then scans the crossing positions in order. The relative test locates the first lane below its unsigned bound. Incomplete vectors use scalar code.

Run `make check` for the full reproduction. The finite checks exercise the identities and implementations. The arguments above cover arbitrary vocabulary sizes subject to the stated hypotheses. On the small sweep, $r=1,\ldots,16$ gives $p=r/16$, $\tau=(17-r)/16$ and $k=1+((r-1)\bmod V)$. Every positive prefix of an eight-unit law is reached by some level. The larger native tests include maximal totals, ties, unaligned starts and zero tails.

The benchmark uses masses $\lfloor 2^{25}/(1024+i)\rfloor$ for $0\le i<32768$. The cumulative queries target the last fifth of total mass. Relative bounds come from sampled ranks. The mass query uses the precomputed nucleus length, and sample queries span the original grid. One warm-up precedes the seven timed rounds. Every batch checksum is compared with a separate integer calculation. Only timing and speedup reporting use floating point.
