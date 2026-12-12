# Proofs and witnesses

The seven theorems below state the assumptions used in the checks. The two counterexamples concern a reversed ramp and rounded phase storage. Counts of rows and position pairs describe finite tests of the proofs.

## Wavelength partition and blind extrapolation

**Theorem.** Let $d=2h$, $b=a^h$ with rational $a>1$, and $0\le i<h$. For positive integral lengths $L<L'$ write $s=L'/L$ and $\tau=2\pi$. Then

$$
\theta_i=b^{-2i/d}=a^{-i},\qquad
\lambda_i=\tau/\theta_i,\qquad
r_i=L/\lambda_i.
$$

The wavelengths increase strictly and the rotation counts $r_i$ decrease strictly. Any ordered thresholds $0<\alpha<\beta$ therefore partition the indices into consecutive high, ramp and low bands, possibly empty. The high band includes $r_i=\beta$ and the low band includes $r_i=\alpha$.

Take positions from 0 through $L$, both inclusive. For a pair with $r_i\le1$ set

$$
j=\lfloor 2L\theta_i/\pi\rfloor+1,\qquad
m_*=\lfloor j\pi/(2\theta_i)\rfloor+1.
$$

Under blind extrapolation, if $j\le3$ and $m_*\le L'$, the first entry into a new quadrant occurs at $m_*$. Indeed, the last training phase is below $j\pi/2$. No positive multiple of a rational frequency can equal a positive multiple of $\pi/2$. The first integer step past that boundary lands below the next boundary since $\theta_i\le1<\pi/2$. All preceding quadrants were visited because the same step bound prevents skipping one. When $j=4$ the crossing returns to the first quadrant. If $m_*>L'$ the extension never reaches the boundary.

For $a=2$, $L=4096$ and $i=12$, the training endpoint is 1. The exact inequalities $6433/4096<\pi/2<6434/4096$ certify the first new quadrant. Each non-null `crossing` stores $[j,m_*]$. A null entry on a low pair requires a proof that the extended endpoint is still short of the next boundary.

### Rational enclosures

The [generator](generate_geometry.py) encloses $\pi$ in a cell of width $10^{-50}$ using

$$
\pi=16\arctan(1/5)-4\arctan(1/239).
$$

The double-angle formula twice gives $\tan(4\arctan(1/5))=120/119$. Subtracting $\arctan(1/239)$ gives tangent 1 in the first quadrant. The [verifier](verify_geometry.py) uses a different identity, $\pi=4(\arctan(1/2)+\arctan(1/3))$, by tangent addition. Consecutive sums of $\sum_{k\ge0}(-1)^k x^{2k+1}/(2k+1)$ bracket each arctangent. Both calculations use integer powers and reduced fractions.

Write the cell as $[p_-,p_+]$. The bounds for $r_i$ are $L\theta_i/(2p_+)$ and $L\theta_i/(2p_-)$. The verifier checks each frequency by positivity and $\theta_i^h b^i=1$. It checks the band, phase crossings and frequency order over the whole cell. The stored `gamma` and `rate` use the rational representative $\tau_*=p_-+p_+$. The `enclosure` field bounds the rate at the true $\tau$.

| $a$ | $h$ | $L$ | $s$ | High | Ramp | Low |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 16 | 4096 | 32 | 5 | 5 | 6 |
| 3 | 12 | 4096 | 8 | 3 | 3 | 6 |
| 3/2 | 24 | 4096 | 64 | 8 | 8 | 8 |
| 2 | 12 | 2048 | 3/2 | 4 | 5 | 3 |

## High-frequency local collapse under linear interpolation

**Theorem.** Linear position interpolation reduces the separation between offsets 1 and 2 by exactly $1/s$ on every pair. Their phases change from $(\theta_i,2\theta_i)$ to $(\theta_i/s,2\theta_i/s)$. Subtracting gives $\theta_i$ and $\theta_i/s$. Both differences are below $\pi$, so the same result holds for shortest angular distance. In particular $\theta_0=1$ and the interpolated separation falls below any tolerance $\varepsilon>0$ when $s>1/\varepsilon$.

This collapse is a loss of angular resolution. At every finite scale the exact difference is positive. The rounding counterexample below gives an actual equality of stored words.

## Simultaneous preservation by the ramp

**Theorem.** Define

$$
\gamma(r)=\min(1,\max(0,(r-\alpha)/(\beta-\alpha))),\qquad
f_i=\theta_i\frac{1+(s-1)\gamma(r_i)}s.
$$

* If $r_i\ge\beta$ then $f_i=\theta_i$. Every relative phase on that pair retains its original separation.
* If $r_i\le\alpha$ then $f_i=\theta_i/s$. For every $0\le m\le L'$, $0\le m f_i\le L\theta_i$, with equality at the upper endpoint.
* If $\alpha<r_i<\beta$ then $0<\gamma<1$ and $\theta_i/s<f_i<\theta_i$. The multiplier increases strictly with $r$ in the open ramp.

In all bands the multiplier is positive and non-decreasing in $\theta$ since $r=L\theta/\tau$. Multiplication by the strictly increasing positive variable $\theta$ gives a strictly increasing rate as a function of $\theta$. Thus $f_{i+1}<f_i$, including across band boundaries. This argument also justifies bracketing non-rational frequencies between grid points in the [large head check](tests/head.py).

**Counterexample to ordering with reversed thresholds.** Equal thresholds make the quotient undefined. For a strict inversion exchange 1 and 32, giving weight $1-\gamma$. Take the first table and $i=4,5$. The faster pair has $r_4=256/\tau>32$ and reversed rate $1/512$. The next pair has $r_5=128/\tau$ between 20 and 21, so its reversed weight exceeds $11/31$ and its rate exceeds $12/1024>1/512$. Wavelength order reverses. The verifier compares disjoint rational intervals for the two reversed rates using $f_i^{\rm rev}=(1+1/s)\theta_i-f_i$.

## Norm preservation

**Theorem.** For any non-zero integer pair $(u,v)$ put $A=u^2-v^2$, $B=2uv$ and $D=u^2+v^2$. The matrix

$$
R=\frac1D\begin{pmatrix}A&-B\\B&A\end{pmatrix}
$$

has orthogonal columns and $A^2+B^2=D^2$. Hence $R^\mathsf{T}R=I$, $\det R=1$ and $\|R^m q\|_2^2=\|q\|_2^2$ for every integer $m$.

For the rational rate representative $f$ each `step` stores the coprime positive integers satisfying $v/u=f/2$. This Cayley parametrisation gives a rational rotation through $2\arctan(f/2)$. Its difference from $f$ is bounded by

$$
0\le f-2\arctan(f/2)=2\int_0^{f/2}\frac{x^2}{1+x^2}\,dx\le f^3/12.
$$

The rate theorems concern the specified angular frequencies. The matrix identities concern the exact rational rotations. The latter do not require rational sine or cosine values at a prescribed radian angle.

## Relative offsets

**Theorem.** Use the same step matrix on query and key in each pair, with $R(m)=R^m$. Transposition inverts an orthogonal matrix, so

$$
\langle R(m)q,R(n)k\rangle
=\langle (R^n)^\mathsf{T}R^m q,k\rangle
=\langle R^{m-n}q,k\rangle.
$$

This holds for every integer offset, including negative ones. Summing over the independent two-dimensional blocks gives the full head identity. Computing the power is essential. Substituting $mf/2$ directly as a half-angle parameter would generally violate this law.

The generator rotates $q=(2,-3)$ five times and $k=(-5,7)$ three times for each of the 64 pairs. The verifier derives the same `dot` using the query at offset 2. It also checks the whole matrix identity by integer cross multiplication for every $m,n\in[-5,5]$, with powers built by squaring.

## Inverse temperature

**Theorem.** Under the specified YaRN scaling rule the softmax logit multiplier

$$
c(s)=1/t=(1+\ln(s)/10)^2
$$

exceeds 1 and increases strictly for $s>1$. This follows from positivity and strict increase of $\ln(s)$ there. Scaling both vectors by $1+\ln(s)/10$ multiplies their dot product by $c(s)$.

The [bounds generator](generate_bounds.py) reduces $x=2^k y$ to $1\le y\le2$. With $z=(y-1)/(y+1)$ it sums $2\sum_{j=0}^{29}z^{2j+1}/(2j+1)$ for $\ln y$. The remaining positive tail is at most $2z^{61}/(61(1-z^2))$. The [verifier](verify_bounds.py) instead sums the first 96 terms of $\sum_{j\ge1}(1-1/y)^j/j$, whose tail is below $2^{-96}$. Both methods also bound $\ln 2$. Each stored interval for $\ln s$ and $c(s)$ has width $10^{-20}$. For example,

$$
1.81326043403949566558<c(32)<1.81326043403949566559.
$$

## Entropy and context length

**Theorem.** For fixed finite logits $\ell_j$, let $p_j=\exp(c\ell_j)/Z$. Shannon entropy in nats is $H=\ln Z-c\sum p_j\ell_j$. Differentiating gives $dH/dc=-c\,\mathrm{Var}_p(\ell)$. For $c>0$ increasing the multiplier strictly sharpens every non-constant set of logits. Equal logits stay uniform.

When the number of logits changes, a separate argument is needed. Take one logit 12 and all others zero. For $L=4096$, $s>1$ and integral $sL$, the following stronger result holds.

$$
H(sL,12c(s)) < H(L,12) < H(sL,12).
$$

Here $H(n,g)$ uses a single gap $g$. Set $u=\ln s$, $N=4096\exp(u)-1$, $z=N\exp(-g)$ and $p=1/(1+z)$. Then $H=\ln(1+z)+g(1-p)$. With $b=N'/N\le4096/4095$ and primes denoting derivatives in $u$,

$$
\frac{H'}{1-p}=b+gp(b-g').
$$

For a fixed gap this is positive. For $g=12(1+u/10)^2$, $g'\ge12/5>b$, so $z$ decreases from $4095\exp(-12)<1$ and $p>1/2$. The derivative ratio is bounded above by $4096/4095+6(4096/4095-12/5)<0$. The continuous inequality restricts to every allowed integral length. There is no general guarantee of recovering the original entropy for arbitrary added logits.

The generator encloses $\exp(x)$ for $x=g/32<1$ through degree 27, adding at most $(x^{27}/27!)x/(28-x)$ for the tail before taking the 32nd power. The verifier brackets $\exp(-x)$ by alternating sums through degrees 29 and 28 and squares the interval five times. All intermediate rounding is outwards. Eleven lengths from 4,097 to 262,144 have independently checked entropy intervals of width $10^{-12}$.

## A finite phase collision

**Counterexample to injective binary16 storage.** In the first table pair 10 is low, so $f=1/32768$. At $m=131072$ the exact angle is 4. The following angle is $4+1/32768$. The next binary16 value after 4 is $4+1/256$, placing both angles nearer to 4. Their binary32 values are exact.

| Position | Exact angle | binary16 word | binary32 word |
| ---: | ---: | ---: | ---: |
| 131072 | 4 | `0x4400` | `0x40800000` |
| 131073 | 131073/32768 | `0x4400` | `0x40800040` |

The experiment rounds each exact scaled angle once to nearest with ties to even. It never casts the unscaled position to binary16. Position 131073 probes one step beyond the extension endpoint. Positions 131071 and 131072 also collide inside the extension. For each low pair 10 through 15 the six probes include both tie directions at $m+64$ and $m+192$. The verifier decodes the proposed words and checks the midpoints of their two neighbours. For every positive rational rate, multiplication by the integer position remains injective in exact **unwrapped** phase.
