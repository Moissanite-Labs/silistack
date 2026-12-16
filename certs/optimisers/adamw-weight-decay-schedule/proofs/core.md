# Exact moment and decay identities

Use the bias correction in [Kingma and Ba, Algorithm 1](https://arxiv.org/pdf/1412.6980)
and the decoupled update of [Loshchilov and Hutter](https://arxiv.org/abs/1711.05101).
Here $\lambda$ denotes decay per unit learning rate. Write $\theta_0$ for the
initial weight and $g_t$ for the loss gradient at $\theta_{t-1}$.

## Constant input and positive rescaling

For $0\le b<1$, $z_0=0$ and $z_t=bz_{t-1}+(1-b)y$, unroll the recurrence.

$$
z_t=(1-b)y\sum_{j=0}^{t-1} b^j=(1-b^t)y.
$$

Subtracting the sum shifted by one power leaves only $1-b^t$. Equivalently,
the residual $z_t-(1-b^t)y$ starts at zero and is multiplied by $b$ at
each step. Division by $1-b^t>0$ is valid for every $t\ge1$.
With $(b,y)=(\beta_1,c)$ and $(\beta_2,c^2)$ this gives
$\hat m_t=c$ and $\hat v_t=c^2$ for any rational $c$, including zero.
With time-independent first and second moments of random inputs, linearity
of expectation gives the corresponding unbiased moment estimates. This
does not imply an unbiased quotient.

For an arbitrary gradient stream, a constant positive rescaling by $\alpha$
multiplies the first moment by $\alpha$ and the second by $\alpha^2$,
by induction. The same scaling holds after correction. Write
$s_t=\sqrt{\hat v_t}$. For $s_t>0$ and $\varepsilon=0$ the normalized
direction is unchanged. AdamW applies

$$
\theta_t=(1-\eta_t\lambda)\theta_{t-1}
          -\eta_t\frac{\hat m_t}{s_t+\varepsilon}.
$$

Its decay factor is common to all coordinates for every $\varepsilon$.
A positive $\varepsilon$ can break scale invariance of the gradient term.

## Three comparisons with coupled L2

Coupled Adam feeds $g_t+\lambda\theta_{t-1}$ into **both** moments
and omits the explicit decay factor. The portion of its update from
the regularizer in the numerator is

$$
-\frac{\eta_t\lambda}{s_t^{\rm reg}+\varepsilon}
 \frac{1-\beta_1}{1-\beta_1^t}
 \sum_{j=1}^t \beta_1^{t-j}\theta_{j-1}.
$$

For $t>1$ this generally involves past weights. Comparing two actual
runs also requires accounting for the change in the denominator.

### First step

Take $g=(\alpha q,q)$, $\theta_0=(q,q)$ with $q>0$, $\alpha>1$,
$\lambda=1/2$, $\eta=1/4$ and $\varepsilon=eq$ for $e=0$ or $1/8$.
AdamW retains $7/8$ before the gradient term. The coupled rates attributable
to the numerator are $\rho_i=\eta\lambda/(g_i+\lambda q+\varepsilon)$.
Their ratio is

$$
\frac{\rho_2}{\rho_1}=\frac{\alpha+1/2+e}{1+1/2+e}
\ \in\ (8\alpha/13,\alpha).
$$

At zero epsilon the full coupled step is simply $-\eta$ on both coordinates.
The next two constructions measure the **actual** excess shrinkage
$\theta^{\rm plain}_2-\theta^{\rm coupled}_2$ against unregularized Adam.

### Constant gradients with proportional histories

Set $\theta_0=7$, $\eta=1$, $\lambda=1/2$, $\varepsilon=0$,
$\beta_1=2/3$ and $\beta_2=1/3$. For each coordinate use the same gradient
on both steps. Choose parameters $r>75$ and $75$ for the two coordinates,
respectively, and set

$$
g(r)=\frac{r-50-3/r}{16},\qquad \alpha=\frac{g(r)}{g(75)}>1.
$$

Both plain Adam coordinates end at $5$, and both AdamW coordinates end
at $1/4$. The coupled first step gives $6$. Its two inputs are
$u=g+7/2$ and $v=g+3$, so at step two

$$
\hat m=(2u+3v)/5=g+16/5,\qquad
s^2=(u^2+3v^2)/4,\qquad s=(r+3/r)/16.
$$

The excess shrinkage is $\Delta(r)=\hat m/s-1=6(r-5)/(5(r^2+3))>0$.
At $75$ it is $1/67$. Therefore

$$
R=\frac{\Delta(75)}{\Delta(r)}=\frac{5(r^2+3)}{402(r-5)},\qquad
\frac{104}{335}\alpha<R<\alpha.
$$

Indeed $R/\alpha$ is $104/335$ times
$(1+3/r^2)/[(1-5/r)(1-50/r-3/r^2)]$. This multiplier decreases
strictly toward one, and $R/\alpha=1$ at $75$. Also $R>1$ since
$(r^2+3)/(r-5)=r+5+28/(r-5)$ increases on this interval.
Rational $r$ gives arbitrarily large rational scale ratios.

### Matched second moments

This second family isolates the inverse denominator. Use
$\theta_0=\eta=1$, $\lambda=2/13$, $\beta_1=1/16$, $\beta_2=1/3$
and $\varepsilon=0$. For each coordinate supply the two gradients
$(-6g-1,g)$ with $g>0$. Plain and coupled Adam both reach $2$ at
step one. In the coupled inputs replace $(-6g-1,g)$ by
$(-6g-1+\lambda,g+2\lambda)$. The change in four times the second
corrected moment is $-2\lambda+13\lambda^2=0$. Thus both runs have
$4s^2=39g^2+12g+1$. The first corrected moment increases by
$33\lambda/17=66/221$. Actual excess shrinkage is exactly $66/(221s)$.
AdamW's excess shrinkage is $2-(11/13)(24/13)=74/169$ in each coordinate.

Take $g_2=5/7$ and $g_1=2(r-6)/(39-r^2)$ for rational
$31/5<r<\sqrt{39}$. This gives $2s_1=1+rg_1$ and $s_2=19/7$.
The generator takes successively finer lower decimal bounds on $\sqrt{39}$
by integer square root. As $r$ approaches the endpoint, $g_1$ is unbounded.
Since $s/g=\sqrt{39+12/g+1/g^2}/2$ decreases from $19/5$ at $g_2$
and stays above $3$, the shrinkage ratio $s_1/s_2$ lies strictly between
$15\alpha/19$ and $\alpha=g_1/g_2$.

## Stationary weights

For a constant $c\ne0$, $\lambda>0$ and $\varepsilon=0$, AdamW satisfies

$$
x_*=-\mathrm{sign}(c)/\lambda,\qquad
\theta_t-x_*=(1-\eta_t\lambda)(\theta_{t-1}-x_*).
$$

The fixed weight is independent of $|c|$ and the positive step size.
For constant $\eta$, $0<\eta\lambda<2$ gives convergence.
For $f(x)=ax^2/2+bx$ with $a\ge0$ and $|b|>a/\lambda$, the gradient at
$-\mathrm{sign}(b)/\lambda$ has the sign of $b$. Starting there keeps the
weight fixed by the constant-input identity. This is a stationary weight
with evolving raw moments. No claim of global attraction on quadratics
is needed.

For coupled Adam the regularized gradient vanishes at $y_*=-b/(a+\lambda)$.
Its magnitude $|y_*|$ increases strictly with $|b|$ for fixed $a,\lambda$.
For $a=0$ this gives $-c/\lambda$. From zero moments the coupled run
stays there for every positive epsilon. The data use $1/1024$. With
zero epsilon the literal formula gives $0/0$ at that point and requires
an explicit zero-direction convention.

## Warmup, stable phase and decay

A linear segment from $x$ to $y$ in $n>0$ steps uses
$\eta_i=x+i(y-x)/n$ for $1\le i\le n$. Its area is
$((n-1)x+(n+1)y)/2$. Warmup goes from zero to the peak, the stable
phase repeats the peak and the tail interpolates through rational
fractions of the peak. Zero-length phases contribute no steps.

The contribution of the initial weight after $T$ steps is multiplied by
$P_\eta(\lambda)=\prod_t(1-\lambda\eta_t)$. With $A_\eta=\sum_t\eta_t$
and $k>0$,

$$
A_{k\eta}=kA_\eta,\qquad
P_{k\eta}(\lambda)=P_\eta(k\lambda),\qquad
P_{k\eta}(\lambda/k)=P_\eta(\lambda).
$$

The verifier expands the product as a polynomial and checks scaling of
every coefficient. Area determines only the linear coefficient $-A_\eta$.
For peak $p=1/4$, the two curves $p(1/2,1,1,1/2,0)$ and $p(1,1,1,0)$
both have area $3/4$. At $\lambda=1/3$ their retentions are
$(23/24)^2(11/12)^2$ and $(11/12)^3$, which differ. Equal retention
alone also need not preserve the gradient contributions to the trajectory.

## Global clipping

For $S=g^\top g$ and $\tau>0$, keep $g$ when $S\le\tau^2$, including
equality and zero. Otherwise return $y=\tau g/\sqrt{S}$.
The witness stores $y=n/\sqrt{D}$ with rational vector $n$ and $D>0$.
Rational roots are absorbed into $n$ when possible. The verifier checks
$n^\top n=D\min(S,\tau^2)$, and for $S>0$ it checks $g^\top n>0$
and $(g^\top n)^2=S(n^\top n)$. These give cosine exactly one, including
when the scale is irrational. Cosine is undefined for the zero vector.

## Reading the records

[core.jsonl](../data/core.jsonl) uses reduced fraction strings and integer
indices. In `scale` each coordinate stores $[m_2,v_2,\hat m_2,s_2,\theta_2]$.
In `paired` paths are indexed by rule, coordinate and step. Each step
stores $[m_t,v_t,\hat m_t,\hat v_t,s_t,\theta_t]$. In `wsd` a tail entry
gives a segment length and its endpoint as a fraction of the peak.
In `clip` the fields `numerator` and `radicand` give $n$ and $D$.
