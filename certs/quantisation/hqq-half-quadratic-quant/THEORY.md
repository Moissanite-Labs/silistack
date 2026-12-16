# Exact optimisation with fixed codes

Let $n\ge 1$, $q_i\in\{0,\ldots,2^b-1\}$ and $w_i\in\mathbb Q$.
The scale $s$ is positive. The zero-point $z$ is unconstrained and may
be fractional. Write

$$
\hat w_i=s(q_i-z),\qquad a_i=q_i-w_i/s,\qquad
r_i=w_i-\hat w_i=s(z-a_i).
$$

Codes stay fixed throughout. The scale stays fixed except in the joint fit.
Losses are sums. For $p>0$ we minimise $\sum_i |r_i|^p$, which has the
same minimisers as its positive $p$th root. The proofs below give the
general statements. The linked certificates supply exact finite examples
whose defining equations can be checked separately.

## Location and scale

[Location, separation and joint witnesses](certificates/optima.json)

### Theorem 1. Squared loss and the influence of one weight

Put $\mu=\sum_i a_i/n$. Expanding about $\mu$ cancels the cross term since
$\sum_i(\mu-a_i)=0$. Thus

$$
\sum_i r_i(z)^2-\sum_i r_i(\mu)^2=ns^2(z-\mu)^2.
$$

The mean is the unique minimiser. Increasing $w_1$ by $M$ decreases
$\mu$ by $M/(ns)$ and increases every reconstruction by $M/n$.
This describes a change from $w_1=0$ to $w_1=M$ in particular.
Every unchanged weight's **signed** residual shifts by $-M/n$.
If its original residual was zero, its absolute error is exactly $|M|/n$.
For any fixed original residual the same linear rate holds asymptotically.

### Theorem 2. Median interval, rank bounds and exact invariance

Use one-based order statistics. Let $l=\lceil n/2\rceil$ and
$h=\lfloor n/2\rfloor+1$. The minimisers of $\sum_i |r_i|$ form
$[a_{(l)},a_{(h)}]$. Indeed each term contributes slope $-s$ to the
left of its knot and $s$ to the right. The one-sided slopes bracket
zero precisely when at most half the knots lie strictly on either side.

Leave $n-k$ knots $y_1\le\cdots\le y_{n-k}$ unchanged, with $k<n/2$.
After any replacements the new order statistics satisfy

$$
y_{j-k}\le a'_{(j)}\le y_j \qquad (j=l,h).
$$

At most $k$ new knots can precede the unchanged ones, and at least $j$
unchanged knots are at or below $y_j$. Both bounds have valid indices
because $k<l$ and $h\le n-k$. Three consequences follow.

* The median interval stays bounded by unchanged observations.
* If the changed knots lie outside the inlier range with exactly $d$
  below it, the endpoints are $y_{l-d},y_{h-d}$. Further changes of
  magnitude on those same sides leave the entire interval unchanged.
  Choosing a fixed endpoint or the midpoint then preserves each inlier error.
* If **more than half of all entries** remain at one knot $c$, both
  endpoints equal $c$ for every possible value of the other entries.
  The zero-point and all inlier errors are exactly invariant. In the
  five-entry witness, three knots stay at $4/3$ while two weights change.

### Counterexample 1. A minority need not preserve the original median

Set $s=1$, $q=(0,0,0)$ and $w=(0,1,2)$. Replacing $w_1$ by any $M>2$
changes the median knot from $-1$ to $-2$. The second weight's absolute
error goes from zero to one. There is only one replacement and each
median is unique.

### Theorem 3. Strict separation on inliers, trimmed loss and Huber loss

For $n\ge3$, let $s=3/2$, $q_1=1$ and $q_i=(i-1)\bmod 4$ for $i>1$.
Take $w_1=M\ge2n$ and $w_i=s(q_i-1)$ otherwise. Every inlier has knot
one. The median gives $z=1$ and residuals $(M,0,\ldots,0)$. The mean
gives $z=1-M/(ns)$ and residuals $((n-1)M/n,-M/n,\ldots,-M/n)$.

Trimming the largest absolute residual leaves zero for the median and
$(n-1)M/n$ for the mean. These are also the sums of absolute inlier errors.
With $H(x)=x^2/2$ for $|x|\le1$ and $H(x)=|x|-1/2$ otherwise, the
respective total Huber losses are

$$
M-\tfrac12,\qquad 2(n-1)M/n-n/2.
$$

Their difference in favour of the median is
$(n-2)M/n-(n-1)/2\ge(3n-7)/2>0$. The certificate checks four group
sizes and three magnitudes per size, including $M=n\,2^{80}$.

### Theorem 4. A unique joint optimum for every power up to one

Let $q=(0,0,1,1,1,2)$ and take

$$
w=(-2/9,-2/9,4/9,4/9,4/9,10/9+M),\qquad M>0.
$$

The affine prediction with $s=2/3$ and $z=1/3$ fits the first five
weights exactly. Suppose another affine prediction differs from this one
by $x$ at code zero and $y$ at code one. Its change at code two is $2y-x$.
For $0<p\le1$, subadditivity gives

$$
M^p \le |M-2y+x|^p + 2|y|^p + |x|^p.
$$

Indeed, for non-negative $a,b$ with positive sum, dividing by
$(a+b)^p$ reduces $(a+b)^p\le a^p+b^p$ to $t^p\ge t$ on $[0,1]$
applied to both proportions. Apply this inequality to the triangle bound,
counting $|y|$ twice. The candidate's loss is therefore at least
$M^p+|x|^p+|y|^p$. Only $x=y=0$ attains the optimum, and the predictions
at two distinct codes determine both parameters uniquely. With $M=64$
the loss for $p=2/3$ is exactly $16$, certified by $16^3=64^2$.

For squared loss the optimal slope is $2/3+7M/17$ and the intercept
$-sz$ is $-2/9-3M/17$. The residual vector
$M(3,3,-4,-4,-4,6)/17$ is orthogonal to both the constant vector and
$q$. These normal equations suffice because the two columns have Gram
determinant $6\cdot7-5^2=17>0$ and the slope is positive.

## Half-quadratic splitting

[Alternating trajectories and penalty witnesses](certificates/splitting.json)

### Theorem 5. Exact alternating descent

Here $\psi(e)=|e|$, $\beta>0$ is fixed and $\lambda=1/\beta$. Define

$$
L_\beta(z,e)=\sum_i |e_i|+\frac{\beta}{2}\sum_i(r_i(z)-e_i)^2.
$$

For fixed $z$, minimise each scalar term by taking
$u_i=\operatorname{sign}(r_i)\max(|r_i|-\lambda,0)$. To see this,
write $g_i=\beta(r_i-u_i)$. Then $|g_i|\le1$ and $g_i u_i=|u_i|$.
These are exactly the subgradient conditions for absolute value,
including both threshold ties. Expanding the squares gives

$$
L_\beta(z,e)-L_\beta(z,u)
=\sum_i (|e_i|-g_i e_i)+\frac{\beta}{2}\sum_i(e_i-u_i)^2.
$$

Every summand is non-negative. Next minimise over $z$ with $u$ held fixed.
The normal equation $\sum_i(r_i(y)-u_i)=0$ gives

$$
y=\frac1n\sum_i\left(q_i-\frac{w_i-u_i}{s}\right).
$$

The cross term about $y$ vanishes. The second drop is exactly

$$
L_\beta(z,u)-L_\beta(y,u)=\frac{n\beta s^2}{2}(y-z)^2.
$$

Adding the two identities proves the requested lower bound on the full
drop. Equality of the initial and final objectives holds precisely when
both blocks are unchanged. Changing $\beta$ between sweeps changes the
objective, so the proof compares values at the same penalty.

### Theorem 6. Clipped balance and the step bound

Let $c_i=\min(\lambda,\max(-\lambda,r_i))$. Since $u_i=r_i-c_i$,
the normal equation reads

$$
y-z=-\frac{\sum_i c_i}{ns},\qquad |y-z|\le\frac{1}{\beta s}.
$$

A pair is fixed exactly when $e=u$ and $\sum_i c_i=0$. Eliminating
the auxiliary variable gives a convex sum with scalar terms
$\beta r^2/2$ for $|r|\le\lambda$ and $|r|-\lambda/2$ otherwise.
Its derivative in $z$ is $\beta s\sum_i c_i$, so balance characterises
global minimisers of this reduced objective.

For the next three counterexamples use $w=(12,0,0)$, $q=(0,0,0)$
and $s=1$. The absolute-loss median is zero and the mean is $-4$.

### Counterexample 2. A small penalty can recover the mean

Start at $z=0$. For $0<\beta\le1/12$ all residuals lie within the
threshold. Shrinkage returns zero and the next zero-point is $-4$.
The new residuals $(8,-4,-4)$ remain within the threshold, so the pair
is fixed. The inlier errors have grown from zero to four.

### Counterexample 3. A large penalty can make progress arbitrarily slow

Start at $z=2$, two units from the median. The residuals are $(14,2,2)$.
For $\beta\ge1/2$ every clipped value is $1/\beta$, so the first step
is exactly $-1/\beta$. It attains the bound in Theorem 6 and tends to
zero even though the initial absolute loss exceeds the optimum by six.
Over any fixed number $t$ of sweeps the total motion is at most
$t/(\beta s)$. The witness includes $\beta=2^{100}$.

### Counterexample 4. A finite-penalty fixed point need not be a median

At $\beta=1$ and $z=-1/2$ the residuals are $(23/2,-1/2,-1/2)$.
The clipped values $(1,-1/2,-1/2)$ sum to zero and
$e=(21/2,0,0)$ is unchanged by shrinkage. This fixed point has
absolute loss $25/2$, strictly above the median's $12$.

## Storage

[Metadata and rounding witnesses](certificates/storage.json)

### Theorem 7. Amortised bits per weight

Assume complete groups of $G$ weights, tightly packed $b$-bit codes
and one 16-bit field each for scale and zero-point. The group uses
$Gb+32$ bits. Dividing by $G$ gives $b+32/G$, hence $9/2$ or $5/2$
at $G=64$ for four or two bits respectively.

For a concrete double-quantised layout, give each metadata field an
eight-bit code. Each of the two streams has its own 32-bit scale and
offset pair per 256 groups. For a complete block the exact rate is

$$
\frac{256Gb+2(256\cdot8+32)}{256G}
=b+\frac{16+64/256}{G}<b+\frac{32}{G}.
$$

This counts storage only. It assumes no padding, headers or partial blocks
and makes no claim of lossless metadata compression.

### Counterexample 5. Rounding can destroy a perfect fit

For codes $(0,1)$ and weights $(-2/9,4/9)$, the unique exact fit is
$s=2/3$, $z=1/3$. Rounding each parameter to the nearest binary16
number, breaking ties towards the even significand, gives
$s'=1365/2048$ (`0x3955`) and $z'=1365/4096$ (`0x3555`).
Both exact values are one third of a local spacing above the stored value.
The resulting residuals are

$$
(-8191,4097)/75497472.
$$

The total absolute error rises from zero to $1/6144$. With a shared
positive scale, adjacent reconstructed values differ by that scale,
so their order is preserved. The deterioration here comes entirely from
rounding the metadata. The checker compares each word with both available
neighbours and checks parity at midpoints, including subnormal ties.
