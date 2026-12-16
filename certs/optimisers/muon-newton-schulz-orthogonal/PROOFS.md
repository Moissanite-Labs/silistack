# Proofs and counterexamples

All statements concern exact arithmetic except the explicit rounding experiment.
Decimals in bounds denote rationals. Matrices are real. The finite matrix
certificates use rational entries and rational singular systems.

## Singular coordinates

Let $X=U\Sigma V^\top$ with full orthogonal bases and a rectangular diagonal
$\Sigma$. For $p(t)=at+bt^3+ct^5$, define
$P(X)=aX+b(XX^\top)X+c(XX^\top)^2X$. Cancellation of adjacent orthogonal
factors gives

$$
(XX^\top)^jX=U(\Sigma\Sigma^\top)^j\Sigma V^\top,
\qquad P(X)=U\,p(\Sigma)\,V^\top.
$$

Here $p(\Sigma)$ applies $p$ to the diagonal. Its entries may be signed.
The new singular values are their absolute values, up to ordering. Keeping
the original bases tracks sign reversals through repeated steps. A zero
entry stays zero, and both original null spaces remain null. Rank can only
decrease. For example, $(2t+3t^3-5t^5)/7$ annihilates a unit mode.

For the rational examples, $U=I-2ww^\top/(w^\top w)$ with
$w=(1,-2,3,\ldots)^\top$ alternating in sign, and
$V=(I+S)^{-1}(I-S)$ with $S_{ij}=(i-j)/(n+1)$. The projector formula
gives $U^\top U=I$. Skew symmetry gives $z^\top(I+S)z=z^\top z$,
so $I+S$ is invertible. The factors $I\pm S$ commute and are transposes,
giving $V^\top V=I$. The checker verifies both construction equations
and both orthogonality identities.

## Optimal update on the spectral unit ball

Take the compact SVD $G=U_r\Sigma_r V_r^\top$ with $r$ positive singular
values. The support polar factor is $Q=U_r V_r^\top$, with $Q=0$ for
$r=0$. For any $D$ with $\|D\|_2\le1$,

$$
\langle G,D\rangle = \sum_{i=1}^r \sigma_i u_i^\top Dv_i
\le \sum_{i=1}^r \sigma_i = \langle G,Q\rangle = \|G\|_* .
$$

Each summand uses $u_i^\top Dv_i\le\|Dv_i\|_2\le1$. Equality forces
$Dv_i=u_i$ for every active pair and, applying the same argument to
$D^\top$, also $D^\top u_i=v_i$. If $r=\min(m,n)$ one of the two bases
is complete, which determines $D=Q$ uniquely, including rectangular cases.
Otherwise a missing pair of unit basis vectors gives another maximizer
$Q+u_{r+1}v_{r+1}^\top$. For a loss gradient, the minimizing direction is
$-Q$.

When $G\ne0$, $G/\|G\|_F$ is feasible with pairing $\|G\|_F$.
The improvement factor obeys

$$
1\le \frac{\sum_i \sigma_i}{\sqrt{\sum_i\sigma_i^2}}\le\sqrt r.
$$

The cross terms in the squared numerator are positive for $r>1$, so
rank one is the only lower equality case. Cauchy–Schwarz gives the upper
bound with equality for equal positive singular values. This compares
the two directions at their stated scalings.

## Classical maps and prescaling

Write $C(t)=(3t-t^3)/2$ and $H(t)=(15t-10t^3+3t^5)/8$.
The label `pade5` denotes this polynomial. In fact
$H(t)=t[1+(1-t^2)/2+3(1-t^2)^2/8]$.
Both are odd and fix $0,\pm1$. Expanding in powers of $t$ gives

$$
\begin{aligned}
1-C(t)&=(1-t)^2(2+t)/2,\\
1-C(t)^2&=(1-t^2)^2(1-t^2/4),\\
1-H(t)&=(1-t)^3(3t^2+9t+8)/8,\\
C(t)-t&=t(1-t^2)/2,\\
H(t)-t&=t(1-t^2)(7-3t^2)/8 .
\end{aligned}
$$

Thus on $(0,1)$ either map gives a strictly larger value below one.
The increasing bounded sequence has a fixed-point limit by continuity,
necessarily one. The limits of the error ratios are $3/2$ for the square
and $5/2$ for the cube, so the respective orders are exactly two and three.

For $1<t<\sqrt3$, $C(t)=t(3-t^2)/2$ lies in $(0,1)$, after which the
same convergence applies. For every $0<t<\sqrt3$ except $t=1$,

$$
0<1-C(t)^2<(1-t^2)^2.
$$

At one both sides vanish. A start above one may increase the absolute
distance from one on the first step.

For $G\ne0$, the squared singular values of $G/\|G\|_F$ are
$y_i=\sigma_i^2/\sum_j\sigma_j^2$. They sum to one and lie in $[0,1]$.
The maximum equals one exactly at rank one. Both classical iterations
therefore converge to $Q$ on every nonzero input after this scaling.
For a zero gradient, return zero without division. The squared formulation
requires no approximation of an irrational square root.

## Sign loss and escape for the cubic

The coordinate vanishes at $t^2=3$ and reverses sign for $t^2>3$.
For $y=t^2$,

$$
y'=y(3-y)^2/4,\qquad y'-y=y(y-1)(y-5)/4.
$$

If $3<y<5$, successive values decrease until they reach $[0,3]$.
Otherwise their limit would be a fixed point in $[3,y]$, where none exists.
Landing on three kills the mode. Entering $(0,3)$ preserves the current
sign thereafter. At $y=5$ the coordinate alternates between $\pm\sqrt5$.
The rational columns $(1,1,1)^\top$ and $(1,2)^\top$ realize the two exact
boundaries by $C_{\rm mat}(x)=x(3-x^\top x)/2$.

For $y_0>5$ the ratio $y'/y$ stays at least $(y_0-3)^2/4>1$.
Eventually $y\ge9$, where $(y-3)^2-4y=(y-1)(y-9)\ge0$ gives $y'\ge y^2$.
This proves at least doubly exponential escape in magnitude.

| Initial coordinate | Exact steps | Limit behavior |
| --- | --- | --- |
| $9/5$ | $-27/125$ | converges to $-1$ |
| $2$ | $-1,-1$ | fixed at $-1$ |
| $5/2$ | $-65/16,224705/8192$ | alternating signs, unbounded magnitude |

## Tuned quintic

Let $M(t)=(34445t-47750t^3+20315t^5)/10000$.
The following inclusive enclosures are proved over whole intervals.

| Input | Enclosure of the image |
| --- | --- |
| $[0,0.270]$ | $[0,1.203]$ |
| $[0.270,1.203]$ | $[0.681,1.203]$ |
| $[0.681,0.760]$ | $[1.036,1.136]$ |
| $[1.036,1.136]$ | $[0.681,0.760]$ |

For each piece $[l,r]$, set $s=(t-l)/(r-l)$. The verifier expands

$$
M(t)=\sum_{j=0}^5 b_j\binom{5}{j}s^j(1-s)^{5-j}
$$

in the original variable, clears $(r-l)^5$, and compares every coefficient.
The basis functions are nonnegative and sum to one. Bounding all six
$b_j$ proves the image bound on that piece. The checker verifies coverage
without gaps and joins the 14 pieces into the four enclosures.

For $0<t\le0.270$, $M(t)/t\ge3.4445-4.775(0.270)^2>3$.
Consequently all positive starts at most one stay positive and bounded by
$1.203$. Every start in $[0.01,1]$ reaches $[0.270,1.203]$ by step three
because $3^3/100=0.270$. By step four it is in the invariant interval
$[0.681,1.203]$. When all active modes start in the given range, the
condition number on their support is then at most $1203/681$ and
$\|M_{\rm mat}^{\circ k}(X)-Q\|_2\le0.319$ for $k\ge4$.
Since $M(1)=701/1000$, the orbit from one alternates between the last two
intervals after its first step. This proves persistent non-unit oscillation
without assuming that every orbit is periodic.

At $t_0=1/100$, the fifth tuned iterate lies strictly between $0.698917$
and $0.698918$. The interval $[0.7,1.3]$ therefore fails as a uniform
five-step guarantee. From this seed the cubic first exceeds $0.7$ at
step 11 and first exceeds $0.9$ at step 13.

## Small singular values

With $\kappa=10^4$, the smallest positive singular value after scaling
is at most $10^{-4}$. On $[0,1]$, $C(t)\le1.5t$ and $M(t)\le3.4445t$
by the signs of their nonlinear terms. Both upper bounds iterated through
five steps remain below one. The cubic result is at most
$243/320000=0.000759375$. For the tuned map the gain is bounded by
$3.4445^5$, strictly between 484 and 485. The normalized spectrum of
$\operatorname{diag}(10000,1)$ realizes a gain greater than 484, yet
the resulting small mode is below $0.0485$.

The trace for this mode starts with adjacent multiples of $10^{-18}$
bracketing $1/\sqrt{100000001}$ by squaring. For each nonnegative
interval $[l,h]$ the lower bound uses $al+bh^3+cl^5$, the upper bound
$ah+bl^3+ch^5$, with $a>0,b<0,c\ge0$. Integer inequalities certify the
outward rounding to the same grid at every step. The proof does not
require monotonicity of the tuned polynomial.
