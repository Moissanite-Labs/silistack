# Distillation obstructions

The 80 rows in `data/witnesses.jsonl` use zero-based indices. Divergences
are in bits. Gradients differentiate losses in nats with respect to natural
student logits. Stored logit coordinates are in units of $\ln 2$.

## Missing support (12 rows)

Write $F=D_2(p\Vert q)$ and $R=D_2(q\Vert p)$. A term with zero numerator
contributes zero. A positive numerator over zero gives infinite divergence.
For $p=(1/2,1/2,0)$ and $q=(1,0,0)$ the missing second mode gives
$F=+\infty$, while $R=1$. This endpoint uses the sentinel `n=0`.

For $e=2^{-n}$, $n\ge2$, let $q=(1-e,e,0)$ and $d=-\log_2(1-e)$. Then

$$
F=n/2-1+d/2,\qquad R=1-ne-(1-e)d.
$$

The positive series for $-\ln(1-e)$ puts it between $e$ and
$e+e^2/[2(1-e)]$. The series for $2\operatorname{atanh}(1/3)=\ln 2$
starts with $2/3$. Bounding every remaining denominator by 3 from below
bounds the tail by $1/36$, so $2/3 < \ln 2 < 7/10$.
The checker uses these facts to enclose $d$ strictly inside
$(0,2e/(1-e))$ and verify both stored intervals

$$
n/2-1 < F < n/2-1+e/(1-e),\qquad
1-(n+2)e < R < 1-ne.
$$

Thus $F$ grows logarithmically in $1/e$ and $R\to1$. Covering both
modes here requires no mass on the third class. A valley penalty needs
a constraint linking the probabilities.

## Capacity and convexity (42 rows)

Take $p=(1/2,0,1/2)$ and $q=(a,b,c)$. Minimizing $F$ maximizes $ac$,
since $F=-1-\tfrac12\log_2(ac)$ when $ac>0$. Reverse KL is finite
exactly when $b=0$.

A convex family symmetric under endpoint exchange cannot have the two
single-mode reverse minima. Including either endpoint forces both and
their midpoint $p$, which has zero loss in both directions. Even without
symmetry, any convex family containing $e_0$ and $u=(1/3,1/3,1/3)$
contains $(e_0+3u)/4=(1/2,1/4,1/4)$. Its product $1/8$ beats $1/9$.
The checker verifies both mixtures across rows.
The checker also enumerates all 4,753 points of the denominator-96
simplex and checks the optima of both linear constraints below.

**Linear constraint.** On $a\ge b\ge c$,

$$
ac \le c(1-2c)=1/8-2(c-1/4)^2 .
$$

Equality at the maximum forces $b=c=1/4$. Thus forward KL spends
one quarter of the mass on the valley and costs $1/2$ bit. Reverse
KL forces $b=c=0$, dropping half the teacher mass for a cost of one
bit. The `linear` rows trace the boundary $b=c=\text{index}/24$.
For the alternative linear constraints $b\ge a,b\ge c$, the uniform
law uniquely maximizes $ac\le (1-b)^2/4\le 1/9$. Every reverse cost
there is infinite.

**Symmetric unimodal curve.** Let $\alpha\in[-1,1]$,
$r=|\alpha|$ and $x=1-r$. Start with

$$
q_\alpha=(3-2x,2x-x^2,x^2)/3
$$

and reverse the coordinates for $\alpha>0$. The successive differences
before reflection are $(1-x)(3-x)/3$ and $2x(1-x)/3$, both nonnegative.
The identity $1/9-ac=r^2(3-2r)/9$ gives a unique forward minimum at
$\alpha=0$, the uniform law. Only $\alpha=\pm1$ gives $b=0$.
Both reverse minima cost one bit and retain half the teacher mass.
The `curve` rows use $\alpha=\text{index}/16$. The factorization covers
the whole nonconvex family.

## Hard labels (8 rows)

Two teachers have the same unique largest logit at class 0 and opposite
strict rankings on all other classes. Each nonwinning odds ratio against
the winner tends to zero as temperature tends to zero. Both targets
therefore become $e_0$. Holding the student fixed with $q_0=1/2$ gives
one bit of hard loss and gradient $q-e_0$ in either case.

At temperature one the checker recovers each teacher distribution from
the claimed gradient $q-p$ and verifies all odds. For the difference
$d$ between the two gradients restricted to the $m=K-1$ other classes,
$\sum_i d_i=0$ because the winner's probability is unchanged. The
stored `energy` satisfies
$\sum_i d_i^2=\sum_{i,j}(d_i-d_j)^2/(2m)>0$.
This contrast disappears entirely with hard labels. A tie for first
place would instead give a uniform limit over the maximizers.

## Temperature mismatch (12 rows)

With teacher temperature $A$ and student temperature $B$, the unscaled
forward gradient is $(q-p)/B$. At $s=t$, unequal temperatures change
at least one pairwise odds ratio for every nonconstant $t$. The gradient
vector is then nonzero. Gibbs equality requires matching all odds,
equivalently $(s_i-s_j)/B=(t_i-t_j)/A$ for every pair. Thus the complete
set of optima is $s=(B/A)t+c\mathbf{1}$, unique once the additive gauge
is fixed. The checker verifies a representative and a translated copy.
Constant logits give uniform probabilities at all positive temperatures.

## Binary32 (6 rows)

This experiment requires IEEE binary32 with round-to-nearest and a
process exposing the C math function `expf` through `ctypes`. The checker
rounds inputs, calls `expf`, and rounds sums and quotients to binary32.
The expected distributions come separately from exact power-of-two odds.
For $m\in\{160,192,256\}$ the cases are as follows.

- At $T=1$, logits $(m,m-1)\ln 2$ give $(2/3,1/3)$. Both rounded
  exponential arguments exceed $128(7/10)$, so both exponentials
  overflow. Dividing infinity by infinity produces NaNs. Subtracting
  the maximum first restores two finite positive entries.
- At $T=1/16$, logits $(0,-m/16)\ln 2$ give odds $2^{-m}$ for the
  second class against the first. Its rounded argument is below
  $-150(7/10)$, putting its exponential below $2^{-150}$, half the
  smallest positive subnormal. Even after maximum subtraction the
  result is $(1,0)$. Forward KL from the exact distribution to this
  rounded one is infinite.
