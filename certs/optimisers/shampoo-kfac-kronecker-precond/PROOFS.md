# Derivations and scope

The identities below apply under the stated hypotheses. The executable
certificates give exact instances. A single counterexample suffices to
disprove the corresponding unconditional claim.

## Kronecker algebra

Write $A$ and $B$ for square matrices of orders $n$ and $m$. Use pairs
of indices, with the second index varying fastest. For compatible $C,D$,
the entry of the product in row $(i,j)$ and column $(u,v)$ is

$$
\sum_{k,l} A_{ik}B_{jl}C_{ku}D_{lv}
=\left(\sum_k A_{ik}C_{ku}\right)\left(\sum_l B_{jl}D_{lv}\right).
$$

This gives $(A\otimes B)(C\otimes D)=(AC)\otimes(BD)$. For invertible
factors, taking $C=A^{-1}$ and $D=B^{-1}$ gives the identity in either
order. The [algebra verifier](algebra.py) checks this with integers.
For $K=A\otimes B$ it forms $W=hK$ and reads the proposed inverse
$Z/d$. It requires $WZ=ZW=hdI$ and checks the scale and numerator
against the product of the separate inverses.

Summing $A_{ii}B_{jj}$ gives the trace identity
$\operatorname{tr}(K)=\operatorname{tr}(A)\operatorname{tr}(B)$.
For real symmetric factors, tensor products of
orthonormal eigenvectors form a basis, with eigenvalues $\alpha_i\beta_j$.
Their product gives $\det K=(\det A)^m(\det B)^n$. The tests use a Gram
matrix plus a strictly positive rational diagonal on each side. Sylvester's
criterion checks the factors independently. [Bareiss elimination](exact.py)
evaluates the full determinant after clearing denominators. The unequal
orders distinguish the two exponents.

For arbitrary compatible rectangular factors, stack the columns of $X$.
Entry $(j,i)$ of $(B^\top\otimes A)\operatorname{vec}(X)$ is
$\sum_{r,k}B_{rj}A_{ik}X_{kr}=(AXB)_{ij}$, giving
$\operatorname{vec}(AXB)$. The test uses shapes $n\times(n+1)$,
$(n+1)\times m$ and $m\times(m+1)$ for the three matrices.

## When K-FAC is exact

Let $X$ be a parameter matrix with linear output $X^\top a$. A
backpropagated score $g$ gives the parameter score $g\otimes a$ in
column order. Its second moment is

$$
F=\mathbb E[(gg^\top)\otimes(aa^\top)].
$$

Independence of the two outer products allows each entry of the expectation
to factorise, giving $F=S\otimes A$ for $S=\mathbb E[gg^\top]$ and
$A=\mathbb E[aa^\top]$.

The [two laws](fisher.py) have the same uniform marginals. The possible
activations are $\pm(3,4)$ and $\pm(-8,6)$, and the possible scores are
$\pm(5,12)$ and $\pm(-36,15)$. Choose the pair of directions first,
then both signs independently and uniformly. Rows index score directions,
columns index activation directions. The respective direction laws are

$$
P_{\rm independent}=\frac18\begin{pmatrix}2&2\\2&2\end{pmatrix},
\qquad
P_{\rm dependent}=\frac18\begin{pmatrix}3&1\\1&3\end{pmatrix}.
$$

For a concrete likelihood, tilt the conditional probabilities at fixed
$a$ by multiplying each by $\exp(a^\top Xg)$ and normalising over $g$.
At $X=0$ the conditional mean of $g$ vanishes, so the score is exactly
$g\otimes a$. The Hessian of the negative log likelihood is
$J^\top\operatorname{Cov}(g\mid a)J$, where $J$ is the Jacobian of
$X^\top a$. This is also the generalised Gauss–Newton block because
the map is linear. The verifier averages these conditional Hessians and
compares the result with the score outer products. All calculations at
zero reduce to finite rational sums.

The signs keep $a$ and $g$ uncorrelated. Their squared lengths are
dependent in the second law. In the tensor basis of normalised directions
the eigenvalues are the direction probabilities multiplied by the
corresponding squared lengths. In units of $4225/8$ they are

| Block | First | Second | Third | Fourth |
| --- | ---: | ---: | ---: | ---: |
| K-FAC for both laws, and true independent Fisher | 2 | 8 | 18 | 72 |
| True dependent Fisher | 3 | 4 | 9 | 108 |

All four predictions miss. Moreover every product of two matrices of
order two has diagonal entries satisfying $d_1d_4=d_2d_3$. The dependent
Fisher violates this identity even in the original coordinates.

## Two-sided fourth roots

For the [Shampoo construction](shampoo.py), write $U,V,W$ for the rotations
whose first columns are $(3,4)/5$, $(5,12)/13$ and $(7,24)/25$. Take
$G_t=U D_t V^\top$ with

$$
D_1=\operatorname{diag}(16383,1),\quad
D_2=\operatorname{diag}(146,2),\quad
D_3=\operatorname{diag}(107,3),\quad D_4=W.
$$

At each prefix, recompute $L_t=I+\sum_{s\le t}G_sG_s^\top$ and
$R_t=I+\sum_{s\le t}G_s^\top G_s$ directly from row and column inner
products. Both the damping and the last sample add one in each direction.
Since $16383^2+146^2+107^2+2=128^4$ and $1^2+2^2+3^2+2=2^4$, the final
statistics have principal fourth roots

$$
M=U\operatorname{diag}(128,2)U^\top,\qquad
N=V\operatorname{diag}(128,2)V^\top.
$$

The checker verifies positive definiteness, $M^4=L_4$, $N^4=R_4$,
both inverse equations and $M\widetilde G N=G_4$. This constructs
$\widetilde G=L_4^{-1/4}G_4R_4^{-1/4}$ without assuming that a general
rational matrix has a rational fourth root.

### Conditioning

The quadratic $\operatorname{tr}(X^\top M X N)/2$ has Hessian
$K=N\otimes M$ with eigenvalues $16384,256,256,4$. The preconditioned
operator $(N^{-1}\otimes M^{-1})K$ is the identity. At $X=UV^\top$
the matrix action $H=MXN$ satisfies $U^\top HV=\operatorname{diag}(16384,4)$.
Consequently $\kappa_2(H)=4096$, whilst $M^{-1}HN^{-1}=UV^\top$ is
orthogonal and has condition number one. The contraction depends on the
alignment of the statistics and this quadratic.

### Zero damping

For one rank-deficient gradient $G$, the kernels of $GG^\top$ and
$G^\top G$ are the kernels of $G^\top$ and $G$, respectively. The
certificate uses $G=(3,4)^\top(5,12)$. On either null space, with
orthogonal projector $P$, adding $\epsilon I$ gives a restricted inverse
fourth root $\epsilon^{-1/4}P$. Taking $\epsilon=k^{-4}$ gives gain $k$
for every positive integer $k$. This proves divergence of the inverse
roots. A probe along both null directions has gain $k^2$ before it enters
the history. The original gradient has no component in these directions.

For a history, $x^\top L_t x=\sum_{s\le t}\lVert G_s^\top x\rVert^2$
at zero damping, with the analogous formula for $R_t$. Singularity needs
a common null direction on the side in question. A second rank-one sample
along the complementary directions makes both sums positive definite.

### Coupled iteration

Take $T=(3I-ZY)/2$, $Y'=YT$ and $Z'=TZ$. Even when $Y$ and $Z$ do
not commute, $T$ commutes with $ZY$, hence $Z'Y'=ZY(3I-ZY)^2/4$.
The [recorded pair](certificates/shampoo.json) starts with

$$
Y=\begin{pmatrix}2&1\\1&1\end{pmatrix},\qquad
Z=\begin{pmatrix}7&-7\\-7&8\end{pmatrix}.
$$

Both are positive definite. They do not commute and $ZY$ has eigenvalues
$7,1$. For $x\ge7$, the recurrence $f(x)=x(3-x)^2/4$ satisfies
$f(x)\ge4x$. The first mode grows through $7,28,4375,20906357500$ and
diverges. Scaling $Y$ by $1/4$ gives initial eigenvalues $7/4,1/4$.
For $0<x<2$, $1-f(x)=(1-x)^2(4-x)/4$, so both product eigenvalues
converge to one. The upper bound two is sufficient here. Exceeding it
alone does not imply divergence. This test concerns the product residual
with general positive definite starting factors.

## Binary32 failure with exact inputs

The [rounding verifier](precision.py) takes the Kronecker product of
$\left(\begin{smallmatrix}2&1\\1&1\end{smallmatrix}\right)$ with each
of the symmetric factors below. All factors have determinant one.
The exact blocks and their exact inverses have positive leading principal
minors and binary32-representable integer entries.

| Right factor, upper triangle | Infinity-norm condition number of the product | Exact second pivot | Rounded second pivot |
| --- | ---: | ---: | ---: |
| 12469, 6888, 3805 | 3,372,241,041 | 1/12469 | −1/4096 |
| 14125, 7443, 3922 | 4,186,607,616 | 1/14125 | −1/4096 |

Invert each factor by Gauss–Jordan elimination without row exchanges and
take the rounded product of the inverses. Every division, multiplication
and subtraction rounds separately to nearest with ties to even. For a
non-zero exact result of magnitude in $[2^e,2^{e+1})$ the spacing is
$2^{e-23}$. The generator rounds the scaled quotient. The checker solves
for the two columns directly, locating adjacent dyadics and comparing
distances. Range checks restrict both methods to the normal values and
zero needed here.

The first rounded inverse is symmetric with a diagonal entry of $-4096$
and a negative determinant on the first two coordinates. Its quadratic
form therefore takes both signs. For the second inverse, the two
off-diagonal entries in the leading block differ by $1/4096$. These
failures depend on the specified order of operations.
