# Derivations and scope

All computations below are per coordinate. For isotropic kernels, use the
same coefficients in each coordinate and sum the quadratic costs. We use
closure of independent Gaussians under affine maps. Equality of mean and
variance determines each scalar Gaussian, including a point mass at zero
variance.

## Forward composition and posterior

Set $c_0=1$, $s_0=0$. At step $t$ write $p=c_{t-1}$, $h=s_{t-1}^2$,
$c=c_t$, $H=s_t^2$, $a=c/p$ and $B=\beta_t=1-a^2$. We have
$c^2=\bar\alpha_t$, $H=1-c^2$. A rational schedule of variances need
not have rational amplitudes. The tables choose increasing rational
$0<u_t<1$ and use

$$
c_t=\frac{1-u_t^2}{1+u_t^2},\qquad s_t=\frac{2u_t}{1+u_t^2}.
$$

This gives positive amplitudes and $0<B<1$ without root extraction.
For $j=t/(T+1)$, the short and uniform grids use $u=j$ with $T=8,64$.
The late and early grids use $2j-j^2$ and $j^2$ with $T=32$.

Suppose $x_{t-1}\mid x_0$ has mean $p x_0$ and variance $h$.
The independent transition with gain $a$ and variance $B$ gives

$$
a p x_0=c x_0,\qquad a^2 h+B=1-a^2p^2=H.
$$

This proves the jump law by induction. The producer uses the recurrence.
The verifier unrolls the variance as $\sum_{i=1}^t B_i\prod_{j=i+1}^t a_j^2$
and checks the product of gains separately.

For $t\ge2$, the negative log density of $w=x_{t-1}$ given $x_0=x$
and $x_t=y$, doubled and up to constants, is

$$
(w-px)^2/h+(y-aw)^2/B.
$$

Collecting coefficients gives precision $1/h+a^2/B=H/(hB)$ and
linear parameter $px/h+ay/B$. Hence the [DDPM posterior](https://arxiv.org/abs/2006.11239)
has mean $P_0 x+P_t y$ and variance $V$, where

$$
P_0=pB/H,\qquad P_t=ah/H,\qquad V=hB/H.
$$

Since $H-h=p^2B>0$ and $H-B=a^2h>0$, we have $0<V<B$ and
$V<h$. At $t=1$ the posterior is the known $x_0$ with coefficients
$(1,0)$ and variance zero. Its precision formula would divide by zero.

## Prediction errors and conditioning

The [velocity parameterization](https://arxiv.org/abs/2202.00512) maps
$(x,e)$ to $(y,v)=(cx+se,ce-sx)$, where $s=s_t$ and $e=\varepsilon$.
The columns are orthogonal unit vectors and the determinant is one. Thus

$$
x=cy-sv,\qquad e=sy+cv,\qquad x^2+e^2=y^2+v^2.
$$

At fixed $y$ and $cs>0$, either $x$ or $e$ also determines the other
by the forward equation. Substitution gives the same posterior mean
$(y-Be/s)/a$. For a clean prediction error $\delta x$ at fixed $y$,

$$
\delta e=-c\,\delta x/s,\qquad \delta v=-\delta x/s.
$$

The squared-error multipliers relative to clean error are
$\mathrm{SNR}=c^2/s^2$ and $1+\mathrm{SNR}=1/s^2$. The latter is
finite on each finite interior grid and tends to one at zero SNR.
For $u=1/n$, $s<2/n$, so it exceeds $n^2/4$ near the clean endpoint.
Here the **conditional** score $-(y-cx)/s^2=-e/s$ has magnitude above
$n/2$ when $e=1$. A smooth marginal score can stay finite.

Near the noisy endpoint take $u=1-1/n$, $n\ge4$. Then $c<2/n$ and
$s>1/2$. Unit observation and noise errors in $(y-se)/c$ have squared
gains $1/c^2$ and $s^2/c^2$, exceeding $n^2/4$ and $n^2/16$ respectively.
The velocity inverse has gain $s\le1$. At $c=0$, $y=e$ is independent
of the clean signal. The noise inverse is undefined, while an exact
target gives $x=-v$ with unit gain.

## DDIM for every admissible variance

Let $z=\sigma_t^2\in[0,h]$ and $r\ge0$ satisfy $r^2H=h-z$.
The [DDIM conditional](https://arxiv.org/abs/2010.02502) is
$w=(p-rc)x+ry+\xi$ with independent $\xi$ of variance $z$ and mean zero.
Conditionally on $x$, the marginal coefficients are

$$
(p-rc)x+rcx=px,\qquad r^2H+z=h.
$$

For fixed $H>0$, varying $r^2$ from zero to $h/H$ covers the entire
interval for $z$. `identities.py` expands both expressions with a free
indeterminate $r$ and $z=h-r^2H$. The tables store $r^2$, since even
rational $\eta$ need not give rational $\sigma$ or $r$. The verifier
cancels the coefficient of $r$ in the mean before using $r^2$ in the
variance. Repeating this argument backwards from $q(x_T\mid x_0)$
preserves every one-time marginal. Different choices can change the joint law.

For $z=\eta^2V$ the range $0\le\eta\le1$ is admissible. At $\eta=0$
the update is deterministic. At $\eta=1$, $hH-hB=a^2h^2$, hence
$r^2=P_t^2$. Positivity fixes $r=P_t$ and $p-rc=P_0$, so the full
conditional agrees with DDPM. The six table cases use $0,V/9,V/4,V,2h/3,h$.

**Overshoot.** The transition $(p,s_{t-1})=(4/5,3/5)$ to
$(c,s)=(3/5,4/5)$ has $V=63/256$. Taking $\eta=2$ gives $4V>h$,
so no real residual slope exists. In the deterministic coordinates
$Y=y/c$ and $\lambda=s/c$, an exact step adds
$(\lambda_{\rm prev}-\lambda)e$ to $Y$. Tripling that step here takes
$\lambda$ from $4/3$ past $3/4$ to $-5/12$, crossing the clean boundary.

## Gaussian inversion and path costs

For $x\sim N(\mu,\tau^2)$ write $D=c^2\tau^2+H$. The marginal score is
$(c\mu-y)/D$. For $c>0$ the conjugate posterior mean satisfies

$$
\frac{\mu/\tau^2+cy/H}{1/\tau^2+c^2/H}
=\frac{y+H(c\mu-y)/D}{c}.
$$

This is Tweedie's identity. A finite mixture score is the sum of
component scores weighted by posterior responsibilities, by differentiating
the density sum. The same responsibilities combine component posterior
means, so the identity extends by linearity. For exact numeric examples
the two means are $y/c\pm2$ at common variance $4/7$. Equal likelihoods at
the probe $y$ keep the responsibilities exactly $1/4$ and $3/4$.
General responsibilities may be irrational.

For scalar Gaussians with means $m_q,m_p$ and variances $Q,P>0$,

$$
2D_{\rm KL}(q\Vert p)=\frac{Q+(m_q-m_p)^2}{P}-1+\log(P/Q).
$$

The Bayes table probes a clean prediction shifted by $1/5$ and a reverse
variance $B$. It stores the rational KL contribution and the argument
of the half-log separately. At $t=1$ it stores the decoder quadratic
$(x_0-m_p)^2/(2P)$ instead. These rows are local tests.

For a fixed $x_0$, `vlb.py` compares the expected joint log-density ratio
$\mathbb E_q[\log q(x_{1:T}\mid x_0)-\log p(x_{0:T})]$ with

$$
D_{\rm KL}(q_T\Vert N(0,1))
+\sum_{t=2}^T\mathbb E_{q_t} D_{\rm KL}(q(x_{t-1}\mid x_t,x_0)\Vert p_t)
-\mathbb E_{q_1}\log p_1(x_0\mid x_1).
$$

Here $q_t$ denotes the conditional marginal and $p_t$ the reverse kernel.
The direct calculation expands each state in independent forward innovations.
The decomposition integrates the posterior quadratics. Each doubled cost
has the exact form $A+\log B'+k\log(2\pi)$ with rational $A,B'$ and
$B'>0$. Addition multiplies log arguments. No logarithm is rounded.

The paths use $T=1,4,12,32$ and $x_0=-3/5,0,7/11$. The affine reverse
mean is $(t+3)y/(t+4)+(-1)^t/(3t+1)$ with variance $(2t+1)/(5t+7)$.
Alongside DDPM, the stochastic DDIM path takes $A'=B/H$,
$\eta=4/(4+A')$ and correlation $\rho=(4-A')/(4+A')$ for $t\ge2$.
Then $\rho^2+\eta^2 A'=1$, giving rational forward and reverse slopes.
The deterministic conditional has no ordinary Gaussian density and is
covered by the marginal proof.

## Terminal leakage and rounding

Every finite product with $0<\beta_t<1$ is positive. To obtain $c_T=0$
the boundary example takes $\beta_T=1$. For $b=c_T^2\in(0,1)$,

$$
2D_{\rm KL}(q(x_T\mid x_0=x)\Vert N(0,1))
=b(x^2-1)-\log(1-b).
$$

The positive series for $-\log(1-b)$ lies between $b+b^2/2$ and
$b+b^2/[2(1-b)]$ by bounding every denominator from the second term on
by 2. In particular the KL is at least $bx^2/2+b^2/4>0$.

To exhibit the [terminal mismatch](https://arxiv.org/abs/2305.08891),
take data $N(\mu,1)$. The true terminal law is $N(c_T\mu,1)$.
The exact reverse conditional mean is $\mu+c_T(y-c_T\mu)$. Starting
instead with $y\sim N(0,1)$ changes the output mean by $-b\mu$.
For $\beta=(1/2,49/50)$ and $\mu=2$, $b=1/100$, the terminal mean is
$1/5$ and the generated mean is $99/50$. A 1,000-step linear schedule
from $10^{-4}$ to $0.02$ gives $40/10^6<b<41/10^6$ by exact product.
A brightness coordinate can therefore be biased. The example with
$\mu=0$ has no marginal mismatch despite positive conditional KL.

Immediately below one, binary32 spacing is $2^{-24}$. Round-to-nearest
chooses two spacings for $10^{-7}$ and zero for $10^{-8}$.
The former has relative error $12589/65536$ in the recovered complement.
The latter makes the unsimplified posterior data coefficient divide by zero.
`obstructions.py` checks the exact midpoint inequalities and the stored
bit values. It also checks that `-expm1(log1p(-beta))` rounds back to the
stored input for these two examples. That last check is numerical.
