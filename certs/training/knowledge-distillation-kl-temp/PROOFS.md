# Proofs and certificate arithmetic

## Positive distributions

Let $p,q$ have positive entries summing to one. Put $d=p-q$ and
$A(x)=\sum_i x_i\ln x_i$. The Bregman gap
$A(p)-A(q)-\nabla A(q)\cdot d$ equals $D(p\Vert q)$ in nats since
$\sum_i d_i=0$. Its Hessian along the segment gives the exact remainder

$$
D(p\Vert q)=\int_0^1(1-u)\sum_i\frac{d_i^2}{q_i+u d_i}\,du.
$$

At any $u$ the denominator vector is a probability law. Cauchy–Schwarz
bounds the sum below by $(\sum_i|d_i|)^2$. Each denominator is at least
$(1-u)q_i$. Integrating gives

$$
\tfrac12\lVert d\rVert_1^2
\le (\ln 2)D_2(p\Vert q)
\le \sum_i d_i^2/q_i.
$$

This proves both bounds and Gibbs equality for arbitrary positive laws.
For bit units divide **both** bounds by $\ln 2$.

### Integer log ratios

When $p_i/q_i=2^{k_i}$ the two divergences in bits are
$\sum_i p_i k_i$ and $-\sum_i q_i k_i$. The generator either splits
dyadic masses into equal halves or chooses exponents and balances the
unnormalized totals with one extra coordinate. The checker recovers the
exponents from reduced ratios, proves the powers by integer arithmetic,
and checks each local gap $p_i k_i\ln 2-p_i+q_i\ge0$, with equality only
at equal entries.

For rational $1\le y\le2$ put $w=(y-1)/(y+1)$. Integrating the geometric
series for $2/(1-w^2)$ gives the enclosure

$$
L_m=2\sum_{j=0}^{m-1}\frac{w^{2j+1}}{2j+1},\qquad
0\le\ln y-L_m\le\frac{2w^{2m+1}}{(2m+1)(1-w^2)}.
$$

With $y=2$, the lower endpoint proves Pinsker and the upper proves the
Pearson bound for each exact bit value. Inequalities use rational endpoints
throughout. Negative factors reverse the choice of endpoint.

### General rational ratios

For example, normalizing $(1,2)$ and $(1,4)$ gives a first-coordinate
ratio $5/3$. If $\log_2(5/3)=a/b$ with $b>0$, then $(5/3)^b=2^a$,
contradicting prime factorization. More generally, a positive rational
has rational base-two logarithm exactly when it is an integer power of two.

Each `rational.jsonl` value $h$ certifies
$h/2^{64}\le D < (h+1)/2^{64}$ in one direction. Both programs factor
a ratio as $2^k y$ with $1\le y<2$. The producer uses $L_{32}$ above.
The checker independently sums $\sum_{i\ge1}x^i/i$ for $x=1-1/y\le1/2$.
It scales by $2^{128}$ and floors each successive scaled power after
multiplication by $x$. The lost amount obeys $e_i\le x e_{i-1}+1$,
so $e_i<2$. Flooring the quotient by $i$ loses less than one more unit.
After 128 terms the scaled tail is at most $1/129$. Adding 385 units
encloses all losses. Exact signed interval arithmetic must certify both
the stored integer and the sandwich. An undecided comparison fails.

## Softmax and the high-temperature limit

Use natural logits here. Write $\beta=1/T$, $Z_z=\sum_i e^{\beta z_i}$,
$p_z(i)=e^{\beta z_i}/Z_z$, $c_i=z_i-\bar z$, and $v=K^{-1}\sum_i c_i^2$.
A shift by $a$ multiplies numerator and partition by $e^{\beta a}$.
It preserves every probability and hence all KL gradients, even for
different teacher and student shifts.

At zero, $Z_z=K>0$. Exponentials, their normalized quotients and the
log partition are analytic near zero. Thus the formal coefficients
determine the actual limit. Differentiating yields
$p_z'(i)=p_z(i)(z_i-E_{p_z}z)$ and $(E_{p_z}z)'=\operatorname{Var}_{p_z}z$.
Consequently

$$
p_z(i)=1/K+\beta c_i/K+\beta^2(c_i^2-v)/(2K)+O(\beta^3).
$$

The generator divides the degree-two exponential series by their sum.
The checker uses centered moments and recomputes the derivatives of
the quotient after translating each logit vector. Entries of `pt` and
`ps` hold coefficients in increasing order, including the constant.

Write $p=p_t$ and $q=p_s$. The loss in nats is

$$
D(p\Vert q)=\beta\,p\cdot(t-s)+\ln Z_s-\ln Z_t.
$$

Its student gradient is $\beta(q-p)$. After scaling by $T^2$, the
constant and linear coefficients are the differences of the respective
first and second softmax coefficients. The constant is $(Cs-Ct)/K$
for $Cz=z-\bar z\mathbf 1$. The generator expands the displayed loss
using $[\beta^2]\ln Z_z=v/2$. The checker expands each log ratio directly
using $\ln(1+x)=x-x^2/2+O(x^3)$. The constant and linear loss terms
vanish. The quadratic term is

$$
[\beta^2]D=K^{-1}(Ct)\cdot(Ct-Cs)
 + (\lVert Cs\rVert^2-\lVert Ct\rVert^2)/(2K)
 =\lVert Cs-Ct\rVert^2/(2K).
$$

This is the limit of $T^2D$. Its gradient is the limit above because
$C$ is an orthogonal projection. For $d=s-t$ the two identities

$$
\lVert d\rVert^2=\lVert Cd\rVert^2+K\bar d^2,\qquad
K\lVert Cd\rVert^2=\sum_{i<j}(d_i-d_j)^2
$$

give an independent check of the gauge penalty. In particular, the
penalty is positive precisely for unequal means. All coefficient
residuals are zero. Finite-temperature KL still has higher-order terms.

## Temperature, entropy and non-target variance

In nats $H=\ln Z_z-\beta E_{p_z}z$, hence $H'=-\beta\operatorname{Var}_{p_z}z$.
For exact samples set $z=(\ln 2)u$ and choose $\beta$ with integral
$\beta u_i$. Then $Z=\sum_i2^{\beta u_i}$ is rational. In bits,

$$
H_2=\log_2 Z-\beta E_p u,\qquad
H_2'/\ln 2=-\beta\operatorname{Var}_p u.
$$

The stored slopes `dp,dq` are the rational coefficients of $\ln 2$.
The checker derives them from the probability tangent and computes
$\operatorname{Var}_p u=\sum_{i<j}p_i p_j(u_i-u_j)^2$.
Positive support makes this strictly positive for nonconstant $u$.
Thus entropy decreases strictly between any $0\le\beta_0<\beta_1$
for nonconstant logits even though its derivative vanishes at zero.
At zero the law is uniform and its entropy is exactly $\log_2 K$.
Gibbs applied to the uniform reference proves this is the maximum.
Constant logits remain uniform. The checker also encloses the actual
entropy difference using the log series above with range reduction.

Select one maximizer $y$, write $r=p_y$ and condition on the complement
to obtain mean $m_-$ and variance $v_-$. Expanding around the global
mean yields

$$
\operatorname{Var}_p u=(1-r)v_-+r(1-r)(u_y-m_-)^2.
$$

The sum of these two contributions accounts for the full variance
at each temperature. Its value can change with temperature.

## Background

The [distillation paper, section 2.1](https://arxiv.org/pdf/1503.02531)
motivates the centered high-temperature limit. The
[notes on divergences, section 7.4](https://people.lids.mit.edu/yp/homepage/data/LN_fdiv.pdf)
give the total-variation convention for Pinsker's inequality.
