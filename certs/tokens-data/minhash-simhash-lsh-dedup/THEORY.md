# From signatures to candidates

A row collision means that the two inputs give the same minimum rank
or the same sign bit. A band collision requires every row in that band to
match. A candidate needs at least one matching band. These events have
different probabilities.

## Permutation MinHash

Let $A,B$ be non-empty subsets of a finite universe. Give the tokens
distinct ranks by a uniform permutation. The first token of $A\cup B$
is uniform on that union by symmetry. The two minima agree precisely
when this token lies in $A\cap B$. Hence

$$
\Pr[\min \pi(A)=\min \pi(B)]
=\frac{|A\cap B|}{|A\cup B|}=J.
$$

[The generator](proofs/minhash.py) visits every permutation for each
universe size from one to seven. For each subset and minimum rank it sets
one bit per permutation realising that rank. Counting common bits at
equal ranks gives the collision matrix. Its row and column for a subset
with non-zero membership mask $a$ have index $a-1$. The verifier walks token
orders independently, counts first tokens for every possible union and
checks the resulting fraction against the set cardinalities in every cell.
The largest matrix has $127^2$ cells and uses $7!=5,040$ permutations.

Let $X_i$ be the collision indicator on draw $i$. For $k$ independent
draws with replacement, write $S=\sum_i X_i$. Then
$\mathbb E S=kJ$ and $\mathbb E S^2=kJ+k(k-1)J^2$.
Subtracting the squared mean and dividing by $k^2$ gives

$$
\operatorname{Var}(\hat J_k)=\operatorname{Var}(S/k)=J(1-J)/k.
$$

The verifier checks both coefficients of the variance polynomial in $k$
for each of the 19 distinct Jaccard values. It also sums squared errors
under the binomial law at ten widths from 1 to 256.

### How a modular family fails

Choose $a$ uniformly from $\{1,2,3,4\}$ and $c$ uniformly from
$\{0,1,2,3,4\}$ independently. Use $h(x)=(ax+c)\bmod 5$.

* On five tokens every map is a bijection. For $A=\{0,1\}$ and
  $B=\{0,2\}$ only seven of the twenty maps give equal minima. The
  uniform permutation count is $40/120=1/3$. Uniform ranks for each
  individual token do not ensure a uniform first token on every subset.
* On six tokens the singleton sets $\{0\}$ and $\{5\}$ always collide
  although they are disjoint. Here the reduction itself loses information.

## Finite hyperplane probes

Take the sign of the dot product with a uniformly chosen normal. If
$D$ of $T$ probes separate a pair then $p_{\rm sep}=D/T$ and the
one-bit collision probability is $1-D/T$. Linearity gives the mean
Hamming distance $kD/T$ whenever each bit has this marginal law.
For independent draws the verifier also counts all words recursively.
Given $W$ words with $H$ mismatches in total, appending one probe gives
$TW$ words and $TH+DW$ mismatches.

[The geometry certificate](proofs/geometry.py) obtains the separation
counts in two ways.

* On a regular $2M$-gon, input $i$ has angle $i\pi/M$. Normal $j$ has
  angle $\pi/2+(j+1/2)\pi/M$. The dot product has the sign of
  $\sin((2(i-j)-1)\pi/(2M))$. Odd numerators avoid ties. Reducing
  the numerator modulo $4M$ gives the sign with integers alone.
  The positive probes form a block of $M$ consecutive indices. Two
  vertices $d$ steps apart on the shorter arc lose $d$ probes and
  gain $d$. Their collision probability is $1-2d/(2M)=1-\theta/\pi$.
  The checked half-sizes are $2$ through $16$, then $32$ and $64$.
* In three dimensions take all signed permutations of $(1,2,4)$ as
  inputs. The normals in $\{-1,0,1\}^3$ with one, two or three active
  coordinates form the octahedral, cuboctahedral and cubic families
  of 6, 12 and 8 probes respectively. Each family has its own uniform
  distribution. The largest active magnitude exceeds the sum of the
  others, ruling out ties. On a fixed support, different dominant
  coordinates give opposite signs for half the choices of normal signs.
  A shared dominant coordinate gives disagreement for either all or
  none. This predicts each distance independently of the dot products.
  These finite separation fractions need not equal the Euclidean angle
  divided by $\pi$.

### Support and term frequency

With equal positive inverse-document-frequency weights, the cosine of
the weighted vectors equals the term-frequency cosine. Two examples
suffice to separate it from support Jaccard similarity.

| Vectors | Support Jaccard | Cosine |
| --- | --- | --- |
| $(1000,1)$ and $(1,1000)$ | $1$ | $2000/1000001 < 1/100$ |
| Each has a common count of 1,000 and ten singleton tokens unique to that document | $1/21$ | $100000/100001 > 99/100$ |

All entries are non-negative. Comparing squared cosines with squared
thresholds preserves the inequalities and avoids square roots.

## Independent bands

Let $b,r$ be positive integers. Assume all $br$ row events for the pair
are independent with probability $s$ of a match. A whole band matches
with probability $s^r$. Taking the complement of missing every band gives
$P_{b,r}(s)=1-(1-s^r)^b$. Reusing correlated rows can invalidate this law.

[The probability verifier](proofs/banding.py) counts binary strings with
exactly $k$ matching positions. Inclusion and exclusion over sets of $j$
complete bands give the number of accepted strings

$$
N_k=\sum_{j=1}^{\lfloor k/r\rfloor}(-1)^{j+1}
  \binom bj\binom{br-jr}{k-jr}.
$$

Summing $N_k s^k(1-s)^{br-k}$ recovers the probability independently for
$b,r=1,\ldots,8$ at each $s=i/20$ from zero to one. All $2^{br}$ masks
are also inspected for the 34 layouts on this grid with $br\le16$.

### Monotonicity and curvature

On $0<s<1$ the derivative $brs^{r-1}(1-s^r)^{b-1}$ is positive.
Together with the endpoint values zero and one this gives strict
increase in similarity on the closed interval. One extra band gains
$s^r(1-s^r)^b>0$. For one extra row put $x=1-s^r$ and $y=1-s^{r+1}$.
The loss is

$$
P_{b,r}(s)-P_{b,r+1}(s)
=y^b-x^b=s^r(1-s)\sum_{j=0}^{b-1}x^j y^{b-1-j}>0.
$$

Changing either parameter leaves the two endpoints fixed. For $b,r>1$,

$$
P''_{b,r}(s)=brs^{r-2}(1-s^r)^{b-2}
\left[(r-1)-(br-1)s^r\right].
$$

The bracket decreases strictly through zero. The unique interior
inflection is $s_{\rm inf}=((r-1)/(br-1))^{1/r}$. Each certificate
stores its exact rational $r$th power and two rational isolating points.
The verifier checks the coefficients of both factored derivatives
against the binomial expansion, then evaluates the expanded second
derivative on either side of the root. A single band is convex for
$r>1$. Single-row bands give a concave curve for $b>1$. At $b=r=1$
the curve is linear.

### Precision and recall

Adding bands increases recall and also admits more unrelated pairs.
Widening a band reduces both probabilities. To specify the precision
trade-off, suppose all near pairs have higher match probability than
all unrelated pairs. For $F(x)=1-(1-x)^b$, its logarithmic derivative
with respect to $x$ on the log scale is

$$
e(x)=xF'(x)/F(x)=b\bigg/\sum_{j=0}^{b-1}(1-x)^{-j}.
$$

It is positive and non-increasing. The fraction of candidates retained
after adding a row is $R(s)=F(s^{r+1})/F(s^r)$. Since
$sR'(s)/R(s)=(r+1)e(s^{r+1})-r e(s^r)>0$, the more similar class
retains a larger fraction. Thus the ratio of expected true candidates
to expected total candidates increases for two non-empty classes with
strictly separated interior similarities. It is the probability that
a uniformly sampled pair is near given candidacy, averaging over the
hash draws. The expected precision of an entire random candidate list
can differ.

For the [worked design](README.md#choosing-a-band-layout), let
$T=1000P_{7,6}(9/10)$ and $U=10^6P_{7,6}(1/10)$. By monotonicity and
linearity the expected misses are at most $1000-T<5$, expected spurious
candidates at most $U<7$, and the expected-count ratio is at least
$T/(T+U)>99/100$. No independence across pairs is needed. The search
considers every $br\le64$, orders feasible layouts by length and checks
the result again by counting words over ten symbols.

## A false zero in binary32

Take $s=1/2$, $r=26$, $b=64$ and write $x=s^r=2^{-26}$. The predecessor
of one is $1-2^{-24}$. Rounding to nearest sends $1-x$ to one, so raising
the rounded result to the 64th power and subtracting from one gives zero.
At $x=2^{-25}$ the midpoint tie also rounds to one under ties-to-even.
The inequality $x<2^{-24}$ alone is insufficient. This loss of significance
occurs well above the exponent underflow range.

The first two terms of inclusion and exclusion give the lower bound.
The union bound, equivalently Bernoulli's inequality, gives the upper bound.

$$
0 < 64x-\binom{64}{2}x^2
\le 1-(1-x)^{64} \le 64x.
$$

Multiplying the bounds by ten million places the expected number of
candidates strictly between nine and ten. The certificate retains the
full rational probability. The hardware experiment is separate from
this proof.
