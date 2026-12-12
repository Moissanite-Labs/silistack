# Proofs and certificate conventions

A record marked `theorem` supplies a finite instance of a result proved
below. A `counterexample` supplies a witness against a stronger assertion.
The verifier checks identities and inequalities in the records. The
arguments below explain which conclusions hold for arbitrary dimensions,
scores or distributions.

| Records | Theorems | Counterexamples | Construction and verification |
| --- | --- | --- | --- |
| [Geometry](certificates/geometry.json) | 4 | 3 | [Spherical frames](proofs/geometry.py) |
| [InfoNCE](certificates/contrastive.json) | 5 | 4 | [Dyadic weights and finite populations](proofs/contrastive.py) |
| [Binary32](certificates/binary32.json) | 1 | 1 | [Rounding intervals](proofs/binary32.py) |

## Geometry on the unit sphere

Let $U$ have $K\ge 2$ unit rows $u_i\in\mathbb R^d$, $G=UU^\top$ and
$t_{ij}=G_{ij}$. All off-diagonal sums count ordered pairs. Write
$M=K(K-1)$, $a=-1/(K-1)$ and $c=\lVert\sum_i u_i\rVert^2$.
Expanding the square gives

$$
\sum_{i\ne j}t_{ij}=c-K\ge -K,\qquad
\max_{i\ne j} t_{ij}\ge \frac{c-K}{M}=a+\frac cM\ge a.
$$

The sum reaches its lower bound exactly when the centroid is zero.
For instance, the square with vertices $\pm(3,4,0)/5$ and
$\pm(-4,3,0)/5$ has sum $-4$ and largest inner product $0$.
This already occurs with $K=d+1$.

For the maximum to equal $a$, every entry must equal the mean and $c$
must vanish. Conversely, constant off-diagonal entries $a$ give both
equalities. The resulting Gram matrix is

$$
G=\frac{K}{K-1}\left(I-\frac{\mathbf 1\mathbf 1^\top}{K}\right).
$$

It has rank $K-1$ and a single distinct non-zero eigenvalue $K/(K-1)$
with multiplicity $K-1$. Thus the simplex is an equiangular tight frame
on its span. Over the reals it exists precisely when $K\le d+1$.
Rational realisations require additional care. For example, two rational
unit vectors in the plane with inner product $-1/2$ would have a rational
determinant whose square is $3/4$, which is impossible.

### A full-dimensional rational simplex

Take $B$ block diagonal with five copies of
$\left(\begin{smallmatrix}3&1\\1&-3\end{smallmatrix}\right)$.
Then $BB^\top=10I$. For its first column $b$, let
$v=b-\mathbf 1$. Since $v^\top v=12$ and $v^\top b=6$, the reflection
$H=I-vv^\top/6$ maps $b$ to $\mathbf 1$. Removing that column from
$HB$ leaves row Gram matrix $10I-\mathbf 1\mathbf 1^\top$.
Dividing the rows by three produces rational unit vectors on $S^8$.
The file stores the last nine columns of $6HB$ with denominator 18.
The verifier reconstructs every entry by dot product and by polarisation.

### Uniformity with a strictly convex energy

For any strictly increasing, strictly convex function $f$, Jensen's
inequality gives

$$
\frac1M\sum_{i\ne j}f(t_{ij})\ge f(a+c/M)\ge f(a).
$$

Equality requires the simplex Gram matrix. In particular this applies to
$f(t)=\exp(-2\lambda(1-t))$ at **any fixed** $\lambda>0$. The logarithm
of the mean has the same minimisers. The finite-batch convention here
excludes self-pairs. Adding all diagonal terms contributes a fixed $K$
to the sum. The distinction between positive-pair alignment and marginal
uniformity follows [Wang and Isola](https://proceedings.mlr.press/v119/wang20k.html).

The exact check uses $f(t)=2^{b(t-1)}$ with a positive integer $b$
clearing the denominators of all $t_{ij}$ and $a$. Different batches
may use different $b$, so compare each sum with its own simplex bound.
For integer $n=b(t-a)$ the gap
$R(n)=2^n-1-3n/4$ is non-negative, with equality only at zero.
For $n\ge1$ use $2^n\ge1+n$, for $n=-1$ the gap is $1/4$, and for
$n\le-2$ the supporting line is negative. Hence

$$
\frac{\sum_{i\ne j} f(t_{ij})}{f(a)}
=M+\frac{3b}{4}c+\sum_{i\ne j}R\big(b(t_{ij}-a)\big).
$$

This gives a rational certificate of strictness without evaluating any
logarithms.

### Frame potential, tightness and rank loss

The frame operator $S=U^\top U$ has trace $K$. Let $r$ be the row rank
and $P$ the orthogonal projector onto the span of the rows. Then $SP=S$
and $\operatorname{tr}P=r$. By cyclicity of trace,

$$
F=\sum_{i,j}G_{ij}^2=\operatorname{tr}(S^2),\qquad
F-\frac{K^2}{r}=\left\lVert S-\frac Kr P\right\rVert_F^2.
$$

The corresponding ambient identity uses $I_d$ and $d$ in place of $P$
and $r$. Thus $F\ge K^2/d$ with equality precisely for an ambient
unit-norm tight frame, which requires $K\ge d$. Every non-tight frame
has a strict gap, though tight minimisers need not be unique. When
$r<d$, $F\ge K^2/r>K^2/d$. A simplex with $K<d+1$ is tight on its
span and has this ambient gap.

The producer builds the projector by rational orthogonalisation.
The verifier counts pivots by fraction-free elimination and checks
symmetry, idempotence, trace and action on every row. Both squared
residuals are recomputed entry by entry. The signed orthonormal basis in
four dimensions gives $K=8,F=16$. Embedding a planar tight frame by
$(x,y)\mapsto(3x,3y,4x,4y)/5$ gives $K=8,r=2,F=32$.

### Alignment and uniformity can vary independently

Set $A=K^{-1}\sum_i\lVert u_i-u_{\pi(i)}\rVert^2$ for the paired views.
Four copies of $(3,4,0,0)/5$ give $A=0$ and every inner product is one.
For the other direction, the rows $(1,1,1,0)$, $(1,-1,0,1)$ and
$(1,0,-1,-1)$ are orthogonal with squared norm three. Combine them with
the four sign triples of product one and divide by three. The resulting
tetrahedron has every distinct inner product $-1/3$. Exchanging adjacent
vertices to form the second view preserves its distribution and gives
$A=8/3$. At $b=3$ the ordered Gaussian sums are 12 for the constant map
and $3/4$ for the tetrahedron.

## InfoNCE on a rational grid

Take index zero as the positive. For $\beta=1/\tau>0$ define
$w_i=2^{\beta s_i}$, $Z=\sum_i w_i$, $p_i=w_i/Z$ and
$L=\ln Z-\ln w_0$. This is a dyadic surrogate, equivalent to natural
exponentials at inverse temperature $\beta\ln 2$. The real function is
differentiated before restricting evaluations to integral $\beta s_i$.
Weights, probabilities and suitably scaled derivatives are then rational.

With $m_j=s_0-s_j$ the odds and loss obey

$$
\frac{w_i}{w_j}=2^{\beta(s_i-s_j)},\qquad
e^L=1+\sum_{j>0}2^{-\beta m_j}.
$$

For the scores $(3/5,4/5,0,-3/5)$ at $\beta=5$ the weights are
$(8,16,1,1/8)$ and $e^L=201/64$. If $m_*=\min_{j>0}m_j$, this identity
also bounds $e^L$ between $1+2^{-\beta m_*}$ and
$1+(N-1)2^{-\beta m_*}$ for $N$ candidates.

### Convexity and temperature

Writing $y_i$ for the one-hot target, differentiation gives
$\partial L/\partial s_i=\beta\ln(2)(p_i-y_i)$. In direction $z$,

$$
\frac{z^\top\nabla^2 L\,z}{(\beta\ln 2)^2}
=\sum_i p_i z_i^2-\left(\sum_i p_i z_i\right)^2
=\sum_{i<j}p_i p_j(z_i-z_j)^2.
$$

The verifier constructs the entire matrix from pairwise contributions
and compares it with $\operatorname{diag}(p)-pp^\top$. All weights are
positive, so only constant shifts have zero curvature. The affine
positive term leaves the Hessian of log-sum-exp unchanged.

Let $h$ be a highest-scoring negative. Its share of the sum of negative
score derivatives is

$$
q_h=\frac{w_h}{\sum_{j>0}w_j}
=\left(\sum_{j>0}2^{-\beta(s_h-s_j)}\right)^{-1}.
$$

Every term in the denominator is non-increasing in $\beta$. Any strictly
easier negative makes the decrease strict. A unique hardest negative
therefore attracts the full conditional share in the limit. If there are
$m$ tied maxima each gets a limiting share $1/m$. Two equal negatives
alone keep shares $1/2$ at every temperature.

Including the positive in the denominator yields the same monotonicity
when the hardest negative also beats the positive. When $s_0>s_h$,
$p_h\le 2^{-\beta(s_0-s_h)}$, so even $\beta p_h$ tends to zero. The
certificates check both regimes at $\beta=10$ and $20$ by cross-multiplying
the relative odds.

### A false negative

Labelling candidate $j$ as a negative gives a positive logit derivative
$p_j$. Making it the sole positive changes the derivative to $p_j-1<0$.
For the second candidate in the example above the **score** derivatives
divided by $\ln 2$ are $640/201$ and $-365/201$. This compares two labels
at the same scores.

For unit anchor $u$ and candidate $v$, the derivative along the sphere
also contains $u-(u^\top v)v$. Its squared norm is $1-(u^\top v)^2$.
Thus gradient descent reduces the false-negative similarity to first
order for a freely varying, non-collinear candidate. At $u=v$ the
tangential contribution vanishes even though the logit derivative stays
positive. Shared parameters may introduce further contributions.

### Batch size and information

For $N>1$ finite positive weights give $0<p_0<1$. The row estimate
$\ln(Np_0)=\ln N-L$ is strictly below $\ln N$. This ceiling applies to
its expectation as well. To see the population lower bound, draw a
uniform positive index $J$ and let $D=(X,Y_1,\ldots,Y_N)$. Conditional
on $J=j$, draw $(X,Y_j)$ jointly and the other candidates independently
from the marginal of $Y$. Call this law $P_j$, its mixture $\bar P$ and
the independent product law $Q=P_X\prod_i P_Y$.

Under this sampling scheme, expanding the log density ratio through
$\bar P$ gives

$$
I(X;Y)=\frac1N\sum_j D_{\rm KL}(P_j\Vert Q)
=I(J;D)+D_{\rm KL}(\bar P\Vert Q).
$$

Conditional cross-entropy satisfies
$\mathbb E L=H(J\mid D)+\mathbb E D_{\rm KL}(P_{J\mid D}\Vert p)$.
Since $H(J)=\ln N$, non-negativity gives
$\ln N-\mathbb E L\le I(J;D)\le I(X;Y)$.
A shared score function is invariant to relabelling the candidate
positions together with their positive index, so the expectation can
be computed with the positive first. See [Poole et al., section 2.3](https://proceedings.mlr.press/v97/poole19a/poole19a.pdf)
for the InfoNCE lower bound and its saturation.

Take $X=Y$ uniform on eight symbols with standard basis embeddings.
Then $I(X;Y)=\ln 8$. With $N=3$ and $\beta=10$, each anchor has 64
equiprobable ordered pairs of marginal negatives. Exactly $k=0,1,2$
extra matches occur with counts $49,14,1$. The verifier enumerates
all 512 triples and checks the product

$$
\exp(64(\ln 3-\mathbb E L))=
\prod_{k=0}^2
\left(\frac{3\cdot1024}{(k+1)1024+2-k}\right)^{c_k}
<3^{64}<8^{64}.
$$

The likelihood ratios in the joint table independently certify $\ln 8$.
This is an explicit small-batch obstruction even with exact arithmetic.

## Binary32 without floating-point evaluation

Here the weights are ordinary natural exponentials. Multiply the scores
$(1,31/32,7/8,0,-1)$ by the exactly representable integer inverse
temperature $\beta$ in $\{100,128,256\}$. Each logit and each subtraction
of the maximum is exact in binary32. In particular, the first case uses
multiplication by 100. Rounding the temperature $1/100$ before division
would define a different computation.

The model rounds each exponential, each addition from left to right,
the probability division, the logarithm and the final addition to nearest
with ties to even. It allows gradual underflow. These are mathematical
rounding specifications, independent of any particular maths library.

The largest finite word represents $2^{128}-2^{104}$. The overflow
midpoint is $2^{128}-2^{103}$. For every $\beta\ge100$,

$$
\exp(\beta)\ge \exp(100)>(1+1/8)^{800}>2^{128}.
$$

The last comparison is integral after clearing denominators. With the
unit score in this batch, the unshifted log-sum-exp is positive infinity.
The positive probability is $\infty/\infty$, which yields NaN. The
certificate records the exceptional class without assuming a NaN payload.

Write $m=\max_i x_i$ for the largest logit. In exact arithmetic,

$$
\ln\sum_i e^{x_i}=m+\ln\sum_i e^{x_i-m},\qquad
p_0=\frac{e^{x_0-m}}{\sum_i e^{x_i-m}}.
$$

All shifted exponentials lie in $(0,1]$ and the maximum contributes
exactly one. The rounded sums in the witness stay between one and five.
The following words describe the result of the specified sequence of
rounded operations.

| Inverse temperature | Positive probability | Log of shifted sum | Log-sum-exp |
| --- | --- | --- | --- |
| 100 | 0x3f753984 | 0x3d30238c | 0x42c81604 |
| 128 | 0x3f7b653f | 0x3c94af79 | 0x430004a5 |
| 256 | 0x3f7fea06 | 0x39afd873 | 0x4380000b |

For a non-negative argument $y$, truncate the exponential series at
degree $n$ with $y<n+2$. Its remainder is bounded above by the first
omitted term divided by $1-y/(n+2)$, by comparison with a geometric
series. For negative arguments invert the positive endpoints in reverse
order. The producer first divides the magnitude by a power of two to
reach $[0,1]$, uses degree 16 and squares back. The verifier works
directly at the original magnitude with $n=2\lfloor y\rfloor+48$.

For the logarithm of the rounded shifted sum $s$, put $z=(s-1)/(s+1)$.
Integrating the geometric series gives

$$
0\le \ln s-2\sum_{j=0}^{n-1}\frac{z^{2j+1}}{2j+1}
\le\frac{2z^{2n+1}}{(2n+1)(1-z^2)}.
$$

The producer searches ordered encodings. The verifier checks both
endpoints of every enclosure against the midpoints to adjacent words,
including parity at ties. A zero word can be correct for a positive
value up to $2^{-150}$. At inverse temperatures 128 and 256 the last
two shifted weights both round to zero. Exact margins
$\beta/32,\beta/8,\beta,2\beta$ preserve the strict ranking.
