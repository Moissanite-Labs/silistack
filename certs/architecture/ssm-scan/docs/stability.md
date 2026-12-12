# Rational LegS and LTI certificates

## A diagonal change of coordinates

Use zero-based indices, weights $w_i=2i+1$, and $D=\operatorname{diag}(\sqrt{w_i})$.
For the normalized LegS matrix $A$, conjugation by $D$ gives

$$
\widetilde A = D A D^{-1},\qquad
\widetilde A_{ij} =
\begin{cases}
-w_i & j<i \\
-(i+1) & j=i \\
0 & j>i.
\end{cases}
$$

The factor on an entry below the diagonal is
$-\sqrt{w_i}\sqrt{w_i w_j}/\sqrt{w_j}=-w_i$.
The input vector with entries $\sqrt{w_i}$ becomes $w$.
The verifiers check triangularity and every diagonal entry for $N=2,4,6,8$.
The characteristic polynomial is $\prod_{k=1}^N(\lambda+k)$, so each continuous pole is strictly negative.

Let $p_i(s)=P_i(2s-1)$ be the shifted Legendre polynomial, with $p_i(1)=1$.
For a monomial $x(t)=t^m$, write

$$
u_i=\int_0^1 s^m p_i(s)\,ds,\qquad h_i=\sqrt{w_i}\,u_i,\qquad z_i=w_i u_i.
$$

Here $h$ is the normalized moment vector at time one and $z=Dh$.
Integration by parts gives

$$
(s p_i)'=(i+1)p_i+\sum_{j<i}w_j p_j,\qquad
m u_i=1-(i+1)u_i-\sum_{j<i}w_j u_j.
$$

For the first identity, the leading coefficient fixes the multiple of $p_i$.
Against $p_j$ with $j<i$, the boundary term is one and the integral of
$s p_i p'_j$ vanishes by orthogonality. The squared norm of $p_j$ is $1/w_j$.
Integrating the first identity against $s^m$ gives the second.

Both verifiers check the normalized action with the row radical divided out,
its image under the diagonal change of basis, and $\widetilde A z+w=m z$.
For each order they use every $m=0,\ldots,2N$. This includes a basis of
moment vectors since $u_i$ vanishes for $i>m$ and $u_m$ is positive.
Python uses $u_0=1/(m+1)$ and
$u_i=u_{i-1}(m+1-i)/(m+1+i)$ from Rodrigues' formula.
C integrates the coefficients $(-1)^{i-j}\binom{i}{j}\binom{i+j}{j}$ of $s^j$ directly.
The recorded witness is $z_{N-1}$ at $m=2N$.

## The discrete Lyapunov identity

Take $P=\operatorname{diag}(1/w_i)$ and let $\mathbf 1$ be the vector of ones.
The entries of the lower triangle give

$$
-(\widetilde A^\top P+P\widetilde A)=\mathbf 1\mathbf 1^\top+P.
$$

For $M=I-\Delta\widetilde A/2$, $R=I+\Delta\widetilde A/2$, and $T=M^{-1}R$,
the matrices $M$ and $R$ commute. Consequently

$$
M^\top (P-T^\top P T)M
=M^\top P M-R^\top P R
=\Delta(\mathbf 1\mathbf 1^\top+P).
$$

For any positive $\Delta$, $M$ has positive diagonal and is invertible.
The right side is strictly positive definite. This proves that
$Q=P-T^\top P T$ is strictly positive definite.
The poles $(2-\Delta k)/(2+\Delta k)$ for $1\le k\le N$ also lie strictly in $(-1,1)$.

The finite certificates cover the Cartesian product of the four orders and
$\Delta\in\{1/4,1/2,1,2,10\}$. Python constructs $Q$ by inverse congruence
and checks the discrete residual. C solves for $T$ by triangular substitution,
forms $Q$ by subtraction and checks the congruence.
Each verifier checks the discrete triangular spectrum, tests every pivot of
$P$ and $Q$ for strict positivity and reconstructs both matrices from $LDL^\top$.
Two symmetric matrices with unit diagonal and off-diagonal entries one or two
exercise rejection of a zero or negative final pivot.
The recorded witness is the last pivot of $Q$.
At $N=8$ and $\Delta=10$ it is $1/1770$.

For forward Euler at $N=6$ and $\Delta=1/2$, the last coordinate vector is
an eigenvector with eigenvalue $1-6/2=-2$. Both implementations iterate
the full state from that vector, check all coordinates at every step and
return the signed last coordinate $(-2)^t$. This demonstrates exponential
growth for that initial condition.

## Convolution and recurrence

The independent LTI example uses

$$
\bar A=\tfrac12\begin{pmatrix}3&-4\\2&-3\end{pmatrix},\qquad
\bar B=\begin{pmatrix}1/2\\-1/4\end{pmatrix},\qquad
C=\begin{pmatrix}-2/3&3/5\end{pmatrix},\qquad D=1/7.
$$

Here $D$ denotes direct feedthrough. The dense transition has
$\bar A^2=I/4$, which keeps rational intermediates within the checked C range.
The state starts at zero and the output uses the updated state.
For lengths 8, 16, 32 and 64, input kinds 0, 1 and 2 denote an impulse
at time zero, a unit step and an alternating sequence starting at one.
Python propagates the row $C\bar A^k$ and C propagates the column
$\bar A^k\bar B$. Both compare every time sample against

$$
D u_t+\sum_{k=0}^t(C\bar A^k\bar B)u_{t-k}.
$$

The last output is the recorded witness.
