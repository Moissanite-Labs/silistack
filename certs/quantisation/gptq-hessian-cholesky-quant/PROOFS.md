# Identities and obstructions

Use column vectors for one weight row and zero-based indices. All equations
use exact rationals except the explicitly rounded binary32 sequence.

## A constrained step

For $H=2XX^\top+\lambda I$ with $\lambda>0$, the quadratic form on a
nonzero $v$ is $2\|X^\top v\|^2+\lambda\|v\|^2>0$. The proofs below
apply to any rational symmetric positive definite $H$. Set $G=H^{-1}$.

Minimize $\Delta^\top H\Delta/2$ subject to $e_q^\top\Delta=-\delta$.
Stationarity gives $H\Delta=-\mu e_q$. The constraint fixes
$\mu=\delta/G_{qq}$, so

$$
\Delta^*=-\frac{\delta}{G_{qq}}G_{:,q},\qquad
L^*=\frac{\delta^2}{2G_{qq}}.
$$

Every other feasible step is $\Delta^*+v$ with $v_q=0$. The cross term
$v^\top H\Delta^*$ vanishes and the excess loss is $v^\top Hv/2$.
This proves uniqueness and also explains why later changes on the free
coordinates can use the principal submatrix of $H$.

Permute $q$ to the front and write

$$
H=\begin{pmatrix} a & b^\top \\ b & A\end{pmatrix},
\qquad
G=\begin{pmatrix} p & r^\top \\ r & R\end{pmatrix}.
$$

From $HG=I$, $r=-pA^{-1}b$, $1/p=a-b^\top A^{-1}b$ and
$AR+br^\top=I$. Substitution yields

$$
A^{-1}=R-rr^\top/p,\qquad
L_{\mathrm{RTN}}-L^*=\tfrac12\delta^2 b^\top A^{-1}b.
$$

Since $A$ is positive definite, $ap\ge1$ with equality exactly for $b=0$.
Strict loss reduction additionally needs $\delta\ne0$. With no free
coordinates the contraction is empty and the loss gap is zero.
The verifier recomputes each deleted inverse by integer elimination after
clearing denominators. It tests the rank-one formula entry by entry.

## Precompute once

For fixed order, factor $G=U^\top D U$ with $U$ unit upper triangular.
At the first step write $U$ in blocks with first row $(1,u^\top)$ and
trailing block $V$. Then

$$
G=\begin{pmatrix}
d_0 & d_0u^\top \\
d_0u & d_0 uu^\top + V^\top D_{1:} V
\end{pmatrix}.
$$

The contraction cancels $d_0uu^\top$. Induction on the trailing block
identifies the current inverse pivot with $d_q$ and its normalized first
column with the transpose of $U_{q,q:}$. Each pivot is positive since the
remaining principal submatrix is positive definite. Every multiplier is
rational. The usual upper Cholesky factor would be $D^{1/2}U$ and its
row normalization cancels the square root.

Starting from identical rows, both algorithms see the same compensated
coordinate, apply the same rounding rule, then subtract the same vector
$\tilde\delta_q U_{q,:}^\top$. This proves equality of all eager states
including the final integer vector. Inverting the factorization gives
$UHU^\top=D^{-1}$. The step directions are pairwise orthogonal in the
$H$ metric, so

$$
w-\hat w=U^\top\tilde\delta,\qquad
\tfrac12(w-\hat w)^\top H(w-\hat w)
 = \tfrac12\sum_q \tilde\delta_q^2/d_q.
$$

For a matrix of rows, take a contiguous panel $P=[s,t)$ and suffix
$J=[t,n)$. Update columns inside $P$ immediately. No decision there reads
$J$, hence each residual equals its eager counterpart. Stack the residuals
as columns of $E$. By distributivity all omitted suffix changes sum to

$$
W_{:,J}\gets W_{:,J}-E U_{P,J}.
$$

In this normalization the residual needs no extra scaling. Applying that
single product restores the full eager state at $t$. Inside the panel only
the prefix through $t-1$ must agree. This also works for a shorter final panel.

## When positive definiteness fails

The two undamped Gram examples have $X=(1,2)^\top$ and
$X=((-1,1),(2,-2),(2,1))$ in row notation. Their null vectors are
$(2,-1)$ and $(2,1,0)$, respectively. The leading LDL pivots of $H_0$
are $(2,0)$ and $(4,0)$. There is no inverse to factor. With ridge one
the pivots become $(3,11/3)$ and $(5,21/5,211/21)$.

For fewer samples than coordinates the Gram rank is bounded by the sample
count. Positive damping guarantees definiteness for every such design.
An undamped full-row-rank design already suffices. For an indefinite example,
take $H=\operatorname{diag}(2, A)$ with $A=((2,3),(3,2))$ in row notation.
Its final LDL pivot is $-5/2$. Fixing coordinate zero leaves the direction
$(0,1,-1)$ with quadratic form $-2$, so the constrained loss is unbounded
below. Here ridge two restores positive pivots.

## Order and a global lower bound

Use the second design above with ridge one and

$$
H=\begin{pmatrix}5&-8&-2\\-8&17&4\\-2&4&11\end{pmatrix},
\qquad w=(9,6,6)^\top/10.
$$

Descending diagonal selects $(1,2,0)$. Greedy selection minimizes
$\tilde\delta_j^2/(2 G^{\mathrm{free}}_{jj})$ over the current free indices,
where $G^{\mathrm{free}}$ inverts the active principal submatrix.
It selects $(0,2,1)$. The [record](data/obstructions.jsonl) gives every
compensated error for every permutation. All six orders cost at least
$301/100$ in full squared error.

Since $H\succeq I$, the squared error dominates $\|w-z\|^2$. Outside
$\{-1,0,1,2\}^3$ some integer coordinate differs by at least $21/10$.
The resulting lower bound $441/100$ exceeds the best of the 64 points
inside. Thus the unique minimizer there, $(0,0,1)$ at $281/100$, is
globally optimal on $\mathbb Z^3$.

## A strictly negative binary32 pivot

Let $a=120998$, $b=121345$, $c=121693$ and $H=((a,b),(b,c))$ in row
notation. The entries are exactly representable in binary32. The determinant
is $589$ and the exact LDL pivots are $120998$ and $589/120998$.
For eigenvalue ratio $k\ge1$,

$$
k+1/k=(a+c)^2/589-2.
$$

Comparing this quantity with $m+1/m$ for consecutive integers gives
$99998166<k<99998167$.

Let $f$ denote one binary32 rounding to nearest, ties to even. In order,
compute $r=f(\sqrt a)$, $s=f(b/r)$, $p=f(s^2)$, $t=f(c-p)$, then
$\sqrt t$. The multiplication and subtraction round separately.

| Input | $r$ bits | $s$ bits | $p$ bits | $t$ | Final square root |
| --- | --- | --- | --- | ---: | --- |
| $H$ | `43adec80` | `43ae6c31` | `47edae81` | $-1/128$ | NaN |
| $H+I$ | `43adecaf` | `43ae6c02` | `47edae01` | $255/128$ | `3fb4aa5a` |

This witness concerns the stated operation order. Changing the precision,
fusing operations or changing the factorization can change the result.
