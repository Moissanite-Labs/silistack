# Derivations and scope

## Polar iteration

Let $U,V$ have orthonormal columns, $X=U\operatorname{diag}(s_i)V^\top$, and $p(s)=as+bs^3+cs^5$. Multiplying out $X^\top X$ shows that

$$aX+bX(X^\top X)+cX(X^\top X)^2=U\operatorname{diag}(p(s_i))V^\top.$$

The initial $s_i$ are positive. Subsequent diagonal entries carry signs. Taking absolute values would erase a polar reversal. [polar.py](src/certs/polar.py) compares each dense step with this expansion. [polar.c](csrc/polar.c) uses the left Gram matrix on independently constructed integer inputs.

For $p(s)=s(3-s^2)/2$, comparison of all coefficients gives

$$4(1-p(s)^2)=4-9s^2+6s^4-s^6=(1-s^2)^2(4-s^2).$$

Thus $e=1-s^2$ evolves by $e'=e^2(3+e)/4$. On $0<s<\sqrt3$, $p(s)>0$ and $1-p(s)=(1-s)^2(s+2)/2\ge0$. For $0<s<1$, $p(s)-s=s(1-s^2)/2>0$, so the Gram defect decreases. For $1<s<\sqrt3$, the ratio of absolute defects is $(s^2-1)(4-s^2)/4\le9/16$. Every orbit in the interval enters $(0,1]$ in one step and then increases to the unique positive fixed point. The distance $|s-1|$ can increase on the first step.

This is the maximal positive interval around 1 that preserves orientation. The full basin has more components.

- At $s=0$ the mode stays zero. At $|s|=\sqrt3$ it becomes zero.
- For $\sqrt3<|s|<\sqrt5$ each step reverses sign. The magnitude ratio $(s^2-3)/2$ is less than 1 and decreases until entry into $[0,\sqrt3]$. For example $7/4$ reverses once, while $11/5$ reverses twice. The limits are $-1$ and $+1$ respectively.
- At $|s|=\sqrt5$ the iterates alternate between the two signs. For larger inputs the magnitude ratio is greater than 1 and increasing. At $5/2$ its initial value is $13/8$. Divergence to a single signed infinity is impossible.

The function `cubic_basin` encloses the magnitude in dyadic intervals with outward rounding. On the intermediate region the magnitude map is increasing. Refinement resolves each comparison since rational iterates cannot hit either irrational boundary. Finite entry follows from the initial geometric upper bound on the magnitude ratio.

For $q(s)=(15s-10s^3+3s^5)/8$, the identities $q(s)-s=s(1-s^2)(7-3s^2)/8$ and $1-q(s)=(1-s)^3(8+9s+3s^2)/8$ prove convergence on $(0,1]$. The separate quintic $(6889s-9550s^3+4063s^5)/2000$ is evaluated exactly with no limiting claim.

## Products and a condition-number floor

Write $L=A D A^\top$ and $R=B E B^\top$ with unit lower triangular factors and positive diagonal pivots. The mixed-product rule gives

$$L\otimes R=(A\otimes B)(D\otimes E)(A\otimes B)^\top.$$

The pivots are pairwise products. Their cumulative products equal the leading principal minors, proving positive definiteness. The mixed-product rule also gives the factored inverse. With column stacking, the entry at row $i$ and column $j$ of $RGL^\top$ is $\sum_{a,b}R_{ia}G_{ab}L_{jb}$, exactly the corresponding component of $(L\otimes R)\operatorname{vec}(G)$. Python uses triangular solves. C computes cofactors and determinants of the full four-dimensional product.

Consider $H=\operatorname{diag}(p,q,q,p)$ with $p>q>0$. Fix a $2\times2$ factor shape on each side. Rearrange each $2\times2$ block into a row. This is a permutation of entries and sends every single product to a rank-at-most-one matrix. For $H$ only rows and columns 1 and 4 are active. Their block is

$$\begin{pmatrix}p&q\\q&p\end{pmatrix}.$$

Its singular values are $s_1=p+q$ and $s_2=p-q$. Any rank-one approximation kills a unit vector in this active plane. Its Frobenius error is at least $s_2$. The product $(s_1/2)I_4$ attains that error.

For any SPD product $K$, let $m,M$ be the extreme generalized eigenvalues of $(H,K)$. We measure $\kappa=M/m$, equivalently the spectral condition number of $K^{-1/2}HK^{-1/2}$. Set

$$a=\frac{2mM}{m+M},\qquad E=I-aH^{-1/2}KH^{-1/2},\qquad \delta=\frac{M-m}{M+m}.$$

The eigenvalues of $H^{-1/2}KH^{-1/2}$ range from $1/M$ to $1/m$, giving $\|E\|_2=\delta$. Scaling $K$ preserves product structure. With $h_i=H_{ii}$, symmetry of $E$ and $2h_ih_j\le h_i^2+h_j^2$ give

$$s_2^2\le\|H-aK\|_F^2=\sum_{ij}h_i h_j E_{ij}^2
\le\sum_i h_i^2(E^2)_{ii}\le\delta^2\|H\|_F^2.$$

Hence $\kappa\ge(\|H\|_F+s_2)/(\|H\|_F-s_2)$. With $(p,q)=(7,1)$ this gives $16/4=4$. For the sharp result use the coordinate Rayleigh quotients $r_i=h_i/K_{ii}\in[m,M]$. Any product has $K_{11}K_{44}=K_{22}K_{33}$, so $(p/q)^2=r_1r_4/(r_2r_3)\le\kappa^2$. The nearest product $4I_4$ achieves $\kappa=7$. This bound allows arbitrary real SPD products of the specified shape. [The rational implementation](src/certs/kronecker.py) requires a rational Frobenius norm to store the distance bound.

## Quadratic modes

Let $m\le\lambda\le L$ with $m>0$, and $t=\sqrt{m/L}$. The GD multiplier $1-\alpha\lambda$ with $\alpha=2/(L+m)$ takes opposite endpoint values of magnitude $(L-m)/(L+m)$. Heavy-ball has polynomial

$$z^2-(1+\beta-\alpha\lambda)z+\beta,\qquad
\alpha=\frac{4}{L(1+t)^2},\quad r=\frac{1-t}{1+t},\quad\beta=r^2.$$

Its trace varies affinely from $2r$ to $-2r$. The discriminant is nonpositive and the roots have modulus $r$. A repeated endpoint root can give a transient proportional to $kr^k$. The claim is about spectral radius.

Both tunings are minimax in their respective families. For a common radius bound $b<1$, evaluating either monic polynomial at 1 bounds $\alpha\lambda$ between $(1-b)^d$ and $(1+b)^d$, where $d$ is its degree. Dividing the endpoint bounds gives $L/m\le((1+b)/(1-b))^d$. Both choices attain equality. Conversely, a GD step above $2/L$ has multiplier below $-1$ at $\lambda=L$.

## Nesterov dissipation

Translate the minimizer and minimum value to zero. Write $\rho=1-t$, $y=(x+tz)/(1+t)$ and $g=\nabla f(y)$. Take $x'=y-g/L$ and $z'=\rho z+t(y-g/m)$. Direct substitution gives $y'=x'+\rho(x'-x)/(1+t)$. Define

$$V(x,z)=f(x)+\tfrac m2\|z\|^2,\quad
D(a)=f(a)-f(y)-\langle g,a-y\rangle-\tfrac m2\|a-y\|^2,$$

$$S=f(y)-f(x')-\|g\|^2/(2L).$$

Strong convexity gives $D(a)\ge0$ and smoothness gives $S\ge0$. The exact identity is

$$\rho V(x,z)-V(x',z')=\rho D(x)+tD(0)+S+
\frac{m\rho t}{2(1+t)}\|x-z\|^2.$$

The residual is linear in function values and homogeneous quadratic in each coordinate triple $(x,z,g)$. Testing the basis and pair sums determines all coefficients by polarization. [Python](src/certs/momentum.py) uses these coordinates. [C](csrc/optimizer.c) clears denominators in $(y,z,g/m)$.

## A smooth function with a heavy-ball cycle

[Lessard, Recht and Packard, equation 4.11 and Appendix B](https://arxiv.org/pdf/1408.3595#page=39) give a counterexample with continuous derivative. Normalizing the minimum to zero yields

$$f(x)=\begin{cases}
25x^2/2 & x\le1,\\
x^2/2+24x-12 & 1<x<2,\\
25x^2/2-24x+36 & x\ge2.
\end{cases}$$

Both values and derivatives match at 1 and 2. Every gradient secant slope is a weighted average of 1 and 25. Thus $m=1$, $L=25$ and the unique minimizer is 0.

With $\alpha=1/9$, $\beta=4/9$, the recurrence is $9x_{k+1}=13x_k-4x_{k-1}-f'(x_k)$. Set $(p,q,r)=(792,-2208,2592)/1225$ and initialize $(x_{-1},x_0)=(r,p)$. The three substitutions give $q,r,p$ in order with nonzero gradients.

Starting instead at $x_{-1}=x_0=33/10$, let $e_k$ be the difference from this periodic sequence and $d_k=e_k+2e_{k-1}/3$. At step 9 the exact norm $|e_k|+3|d_k|=843008/8037225$ is below $142/1225$, the minimum distance from the cycle to a knot. On the same outer pieces, the errors evolve by $e_{k+1}=-2(e_k+d_k)/3$, $d_{k+1}=-2d_k/3$. The norm contracts by a factor at most $8/9$, keeping the branch choices valid forever.

## Sign descent

Let $g$ be the true gradient, $b=\beta_1m+(1-\beta_1)\hat g$, and $d=\operatorname{sign}(b)$ with $\operatorname{sign}(0)=0$. The new momentum is $\beta_2m+(1-\beta_2)\hat g$. Set $E=\|g\|_1-\langle g,d\rangle$. Wrong signs cost twice the gradient magnitude and zero signs cost it once. The triangle inequality gives $0\le E\le2\|g-b\|_1$. For $L$-smooth objectives,

$$f(x)-f(x-\eta d)\ge\eta(\|g\|_1-E)-\tfrac L2\eta^2\|d\|^2.$$

On diagonal quadratics with entries $h_i$, the exact slack is $\eta^2\sum_i(L-h_i)d_i^2/2$. Only a positive lower bound guarantees strict descent. [The sign module](src/certs/sign.py) also accepts a supplied gradient estimate.

## Precision experiments

[rounding.py](src/certs/rounding.py) rounds rationals with 8 or 24 significant bits. It models normal finite binary results and zero. There is no fused multiply-add. The diagonal update is $\operatorname{fl}(s\,\operatorname{fl}(3-\operatorname{fl}(s^2))/2)$ after input rounding. At $s=4330127/2500000$ the exact first step is $709582241617/31250000000000000000>0$. The rounded squares are $193/64$ and $3$. A second experiment rounds the rotation with cosine $3/5$ and sine $4/5$. Its computed Gram is the identity while the true diagonal defects of the stored matrices have magnitudes $205/65536$ and $13421773/2^{48}$ respectively.

For the inverse example use $L=\begin{pmatrix}1&1\\1&1+\epsilon\end{pmatrix}$ and $R=\begin{pmatrix}2&1\\1&2\end{pmatrix}$. At precision $b$, use $\epsilon=j/2^{b+1}$. For $j=1$ the rounded left factor is singular. For $j=3$ the rounded determinant is $\hat\epsilon=2^{1-b}$ and $r=\epsilon/\hat\epsilon=3/4$. Solving with the stored factors against the exact curvature gives

$$ (\hat L^{-1}\otimes R^{-1})(L\otimes R)
=\begin{pmatrix}1&1-r\\0&r\end{pmatrix}\otimes I_2.$$

The discrepancy persists with exact solves. Only the stored input changed.
