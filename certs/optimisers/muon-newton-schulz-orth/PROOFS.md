# Certificates and obstructions

All finite decimals in the proofs denote rationals. The matrix identities
below hold over the reals. The stored examples use rational inputs and
orthogonal bases so every displayed equality can be checked without an
approximate SVD.

## 1. Signed modes and polar factors

Let $m\le n$, $E=[I_m\;0]$, and $D=\operatorname{diag}(s_i)$ with
$s_i\ge0$. Write $G=UDE V^\top$ with square orthogonal $U,V$. The
generator multiplies Householder reflections $I-2ww^\top/(w^\top w)$
by planar rotations with cosine $(1-t^2)/(1+t^2)$ and sine $2t/(1+t^2)$.
The verifier checks both full bases and $U^\top G V=DE$.

For $A=GG^\top=UD^2U^\top$, cancellation of adjacent orthogonal factors gives

$$
A^jG=UD^{2j+1}EV^\top,\qquad j=0,1,2,\ldots
$$

Linearity proves the claim for every coefficient triple $(a,b,c)$,
with $p(s)=as+bs^3+cs^5$. The same argument covers higher odd degrees.
The verifier checks the three monomials separately. For each stored update
$Y$, it also checks

$$
\|U^\top YV-p(D)E\|_F^2=0,\qquad
\|YY^\top-I_m\|_F^2=\sum_i(1-p(s_i)^2)^2.
$$

These are **signed coordinates** in a fixed pair of bases. Singular values
are $|p(s_i)|$, possibly reordered. Degeneracy permits other bases.
A negative output can reverse an update even with zero leakage.

Set $H=UDU^\top$, $O=UEV^\top$ and
$S=U\operatorname{diag}(\mathbf{1}_{s_i>0})EV^\top$.
Then $H\succeq0$, $H^2=A$, $HO=HS=G$, $OO^\top=I_m$, and
$SS^\top S=S$. At rank loss, $O$ completes the missing directions and
$S$ is the canonical partial isometry. Every odd map fixes zero. If all
initially positive modes tend to 1, the iterates approach $S$ and the
limiting squared row defect is $m-\operatorname{rank}(G)$.

## 2. Spectral steepest descent and normalization

For $\|\Delta\|_2\le1$ write $d_i=\Delta v_i$ for the first $m$ right
singular vectors. Since $\|d_i\|_2\le1$, the exact dual slack is

$$
2(\|G\|_*-\langle G,\Delta\rangle_F)
=\sum_i s_i\big(\|u_i-d_i\|_2^2+1-\|d_i\|_2^2\big)\ge0.
$$

Both $O$ and $S$ attain equality by mapping every active $v_i$ to $u_i$.
The negative of a maximizer is a steepest descent direction. The verifier
checks both attainments and the slack identity for $E$ and, when defined,
$G/\|G\|_2$. Under a Frobenius unit constraint, Cauchy–Schwarz gives the
maximizer $G/\|G\|_F$ for $G\ne0$, with value $\|G\|_F$. This maximizer
is feasible for the spectral constraint as well.

Let $f^2=\sum s_i^2$, $N=\sum s_i$ and $r$ be the number of positive
modes. Summing only over positive indices gives

$$
N^2-f^2=2\sum_{i<j}s_i s_j,\qquad
rf^2-N^2=\sum_{i<j}(s_i-s_j)^2.
$$

Thus $1\le N/f\le\sqrt r$. Equality on the left requires rank one and
equality on the right requires equal positive modes. The verifier checks
$N^2/f^2$ without taking a potentially irrational square root. It leaves
normalization undefined at $G=0$.

Dividing by $\|G\|_2$ places the largest mode at 1. Dividing by $f$ puts
$t_i=s_i^2/f^2$ in $[0,1]$ and makes their sum 1. The `normalized` field
stores $fP_3(G/f)=(3G-AG/f^2)/2$. This is rational even when $f$ is
irrational. The smallest positive normalized mode is at most $1/\sqrt r$.
Since $p_3(s)\le 3s/2$ on $[0,1]$, after $k$ steps this mode is at most
$(3/2)^k/\sqrt r$. The flat-spectrum records give the exact squared value
after five iterations and the first $k$ for which the upper bound reaches
$1/2$. For $r=65536$ the mode needs at least 12 steps to reach $1/2$.

## 3. Classical iterations

Write $z=s^2$ and $e=1-z$. For the cubic $p_3=s(3-z)/2$ and polynomial
quintic $p_5=s(15-10z+3z^2)/8$ the residuals factor as

$$
1-p_3^2=e^2(1-z/4),\qquad
1-p_5^2=e^3(64-33z+9z^2)/64.
$$

The producer divides the residual polynomials by $1-z$ repeatedly.
The verifier checks the identities at four and six distinct rational
nodes in $z$. Both sides have degree at most three and five respectively,
so the checks prove polynomial identities. At $z=1$ the cofactors are
$3/4$ and $5/8$. The nonzero limits give exact orders two and three in
the squared-mode residual, and hence in the distance to 1 near 1.
The quintic is the quadratic Taylor truncation of $(1-e)^{-1/2}$
multiplied by $s$. It uses no rational-function solve.

For $0<s<\sqrt3$ the cubic is positive and its residual is nonnegative.
One step places the mode in $(0,1]$. There $p_3-s=s(1-z)/2\ge0$.
The positive sequence converges by monotonicity and its only possible
limit is 1. For $0<s\le1$, the quintic cofactor is positive and
$p_5-s=s(1-z)(7-3z)/8\ge0$, giving the same conclusion.

**Sign and magnitude have different thresholds.** The cubic cofactor
has a minus sign. At $s=2$ the residual is zero, whereas the expression
with a plus sign gives 18. At $\sqrt3$ the mode is annihilated.
Above $\sqrt3$ it reverses sign. The magnitude ratio is $(s^2-3)/2$,
below one up to $\sqrt5$, equal to one at $\sqrt5$ and greater than one
beyond it. In particular $2\mapsto-1\mapsto-1$ has zero defect after
one step but the polar sign is wrong. At $\sqrt5$ the sign alternates
forever with constant magnitude.

For $|s|>\sqrt5$, $|p_3(s)|>|s|^3/5$. With $x_k=|s_k|/\sqrt5$ this
implies $x_{k+1}>x_k^3$ and $x_k\ge x_0^{3^k}$. The witness
$5/2\mapsto-65/16$ starts in this region. A uniform convergence
guarantee for arbitrary gradients therefore needs scale control.
A known spectral bound can suffice without Frobenius normalization.

## 4. Steep quintics

Take the decimal coefficients of the
[Muon iteration](https://github.com/KellerJordan/Muon/blob/master/muon.py)
as exact rationals,

$$
q(s)=(34445s-47750s^3+20315s^5)/10000.
$$

The derivative at zero is 3.4445. For $0<s\le1/2$ the gain $q(s)/s$
exceeds both classical gains. Two distinct bounds describe larger modes.

* On $[1/10,3/4]$, $|1-q(s)^2| < 9(1-s^2)/10$. This is a one-step
  estimate. The image may leave this interval.
* The interval $[1/10,121/100]$ maps strictly inside itself. Here
  invariance allows overshoot. For example $q(1)=701/1000$ and
  $q(q(1))>1$. Continuity rules out convergence to 1.

### Exact interval checks

For a degree-$n$ polynomial, substitute $s=l+(h-l)t$ and denote the
power coefficients by $c_j$. Its Bernstein coefficients on $[l,h]$ are

$$
b_i=\sum_{j=0}^i c_j\binom{i}{j}/\binom{n}{j}.
$$

The basis $\binom{n}{i}t^i(1-t)^{n-i}$ is nonnegative and sums to 1.
The polynomial lies between the extreme $b_i$. The verifier applies
this to the two gain differences in $z$ on $[0,1/4]$, to both signs of
the residual inequality on subintervals of width $1/20$, and directly
to $q$ on subintervals of width $1/100$ for invariance. Every interval
is covered, including its endpoints.

### Period four from a unit input

Use these closed intervals, in order, with all endpoints divided by 10000.

| Interval | Lower numerator | Upper numerator |
| --- | ---: | ---: |
| $I_0$ | 6818 | 6821 |
| $I_1$ | 11340 | 11345 |
| $I_2$ | 7524 | 7534 |
| $I_3$ | 10460 | 10480 |

Starting at 1, the checker bounds $q'$ on each enclosure to verify a
constant derivative sign before evaluating endpoints. Rounding outward
to a grid of spacing $10^{-12}$ encloses the exact iterate at every
step. Step 17 lies in the interior of $I_0$.

The same monotonicity check proves $q(I_i)$ lies strictly inside
$I_{(i+1)\bmod4}$. The product of the four upper bounds for $|q'|$
is less than $1/5$. The mean value theorem therefore makes the iterate $q^{\circ 4}$ a
contraction on $I_0$. Completeness gives a unique fixed point there.
The intervals are disjoint, so the full orbit of this point has least
period four. Iterates from 1 approach it, alternating below and above
1 with $(1-s^2)^2>1/125$ throughout the four boxes. This proves a
limiting cycle without claiming its coordinates are rational.

For a separate, exactly rational period-two example, take
$(a,b,c)=(13/4,-575/144,625/432)$. The map exchanges $3/5$ and $6/5$.
The derivative product is $-1/8$. The squared defects alternate between
$256/625$ and $121/625$ for all time. Each scalar example is a one-row
matrix example. For $sE$ the squared defect is multiplied by $m$.

## 5. Rounding and rank loss

Use rotation matrices $R(c,s)$ with first column $(c,s)^\top$ and
second column $(-s,c)^\top$. Set

$$
U=R(4/5,3/5),\quad V=R(1023/1025,64/1025),\quad
X_0=U\operatorname{diag}(1,1/10000)V^\top .
$$

The condition number is exactly 10000. No normalization error is needed.
The rounded runs store the input and round every product, sum and
subtraction separately to nearest with ties to even. The significands have
8 or 24 bits including the leading bit. Every nonzero operand requiring
rounding stays in the normal exponent range. There is no fused operation.

At each step form $A=XX^\top$, measure $A^2$ separately, then update
$X\gets 3X/2-(AX)/2$ with the stated rounding. The square is a diagnostic
for quintic evaluation. The cubic uses only $A$. The verifier recomputes
the determinants, leakage and squared defect from stored entries over
the rationals. For $2\times2$ matrices it uses
$\operatorname{tr}((XX^\top)^2)=\|X\|_F^4-2\det(X)^2$.

| Arithmetic | Initial determinant of stored Gram square | Outcome |
| --- | ---: | --- |
| Exact | $10^{-16}$ | Zero leakage. At step 28 the squared defect lies strictly between 0 and $2\cdot10^{-40}$. |
| bfloat16 | $-1/262144$ | The input determinant is $51/262144$. Step 1 has rank one and squared defect $17592196783145/17592186044416$. Step 2 is identical. |
| binary32 | $-6710887/562949953421312$ | At step 28 the rounded Gram is identity. The exact squared defect of the stored iterate is $12292239348841/2475880078570760549798248448$. Step 29 is identical. |

The exact run stores four complete states. Monotonicity of the cubic and
outward rounding of the small mode on a $2^{-80}$ grid bound the later
exact state. The negative determinants of the rounded squares demonstrate
loss of positive semidefiniteness. Different accumulation or fusion rules
can produce different rounded trajectories.
