# Exact identities and counterexamples

Vectors are columns. A token has key and query in $\mathbb Q^{d_k}$, value in
$\mathbb Q^{d_v}$, rate $\beta\in\mathbb Q$ and gate $\alpha>0$ in
$\mathbb Q$. The state has shape $d_v\times d_k$. We read after writing.

## From a rank-one update to a block

Write $H_i=I-\beta_i k_i k_i^\top$. Distributing the right multiplication gives

$$
S_i=\alpha_i S_{i-1}H_i+\beta_i v_i k_i^\top
    =\alpha_i S_{i-1}+r_i k_i^\top,\qquad
r_i=\beta_i(v_i-\alpha_i S_{i-1}k_i),\qquad o_i=S_i q_i.
$$

Restart the indices at 1 inside a block of length $c$ with incoming state $S_0$.
Let $K,V,Q,R$ have rows $k_i^\top,v_i^\top,q_i^\top,r_i^\top$.
Put $\gamma_i=\prod_{h=1}^i\alpha_h$ and set
$\Gamma_{ij}=\gamma_i/\gamma_j=\prod_{h=j+1}^i\alpha_h$ for $j\le i$,
zero otherwise. Thus $\Gamma_{ii}=1$ even when $\alpha_i\ne1$.
Expansion to any prefix gives

$$
S_i=\gamma_i S_0+\sum_{j\le i}\Gamma_{ij}r_j k_j^\top.
$$

In $\alpha_i S_{i-1}k_i$ the same sum stops at $i-1$. Substitute it into
$r_i$ and move all prior writes to the left. With
$D=\operatorname{diag}(\beta)$ and $G=\operatorname{diag}(\gamma)$ the result is

$$
L=\operatorname{strictLower}\big((D\Gamma)\odot(KK^\top)\big),\qquad
(I+L)R=D(V-GKS_0^\top).
$$

Since $L^c=0$, the inverse of $I+L$ is the finite sum
$\sum_{\ell=0}^{c-1}(-L)^\ell$. No inverse rate or key norm is needed.
Consequently the unique WY factors and corrected writes are

$$
T=(I+L)^{-1}D,\qquad U=TV,\qquad W=T GK,\qquad R=U-WS_0^\top.
$$

The producer builds $T$ by forward substitution. The verifier checks all
columns of $(I+L)T=D$ using decay ratios, including the upper triangle.
It checks $U$ and $W$ against $T$. Zero rates and zero keys are valid here.

## Parallel outputs and boundaries

The output matrix with rows $o_i^\top$ is

$$
O=GQS_0^\top+\big(\Gamma\odot(QK^\top)\big)R.
$$

Its diagonal attention terms include the current write. Let
$P_i=\operatorname{diag}(\Gamma_{i1},\ldots,\Gamma_{ic})$.
The entire prefix state is an affine function of the incoming matrix.

$$
S_i=\gamma_i S_0+R^\top P_iK=S_0 A_i+B_i,\qquad
A_i=\gamma_i I-W^\top P_iK,\qquad B_i=U^\top P_iK.
$$

The verifier checks these coefficients independently, starting at $(I,0)$ and
right-multiplying both coefficients by $\alpha_i H_i$ at each step, then
adding $\beta_i v_i k_i^\top$ to the second. This checks the map for every
incoming state in the given dimensions. A separate error-correction loop
checks the submitted state and output at every token.

For adjacent chunks with endpoint pairs $(A,B)$ and $(F,J)$, chronological
composition gives $(AF,BF+J)$. Function composition is associative. All
boundary states can therefore be found by a doubling prefix scan, with
each round using only the previous round. Once the boundaries are known,
each chunk uses the matrix formulas above independently. Induction over
any partition, including its last short chunk, yields exactly the sequential
trace. The implementation compares canonical rational bytes as well as values.

## Recall and additive interference

Take nonzero pairwise orthogonal keys, unit gates and
$\beta_i=1/(k_i^\top k_i)$. For any query $x$ a write to slot $i$ gives

$$
S' x=Sx+(v_i-Sk_i)\frac{k_i^\top x}{k_i^\top k_i}.
$$

At $x=k_i$ this is $v_i$. At any other stored key it is $Sx$. These two
facts give recall by induction for every $m\le d_k$ and any initial state.
They also cover any number of rewrites. On the same stream from zero,
the additive rule contributes $v_i$ at its own key on every write. After
the first rewrite it returns $v_i^{\rm old}+v_i^{\rm new}$, with error
$v_i^{\rm old}\ne0$ in the witnesses. Within this normalized rank-one
write rule the exact correction must subtract the old prediction.
This argument concerns the specified additive rule, without assumptions
about other memory architectures.

The examples rescale the columns of the reflection normal to $(1,\ldots,d)$.
Both memories receive the same old values followed by the same new values.
Every slot is read after every write, including as-yet empty slots.

## A dependence no state can interpolate

For $i=0,\ldots,d$ take $x_i=(i+1)/(d+2)$ and

$$
k_i=(x_i,\ldots,x_i^d)^\top,\quad
v_i=(x_i^{d+1},\ldots,x_i^{2d})^\top,\quad
c_i=(-1)^{d-i}\binom di/x_i.
$$

All pairs of keys have positive dot product. The first $d$ keys are
independent by the Vandermonde determinant and nonzero $x_i$. The signed
binomial sum takes a $d$-th forward difference with spacing $1/(d+2)$.
After division by $x_i$ the key powers have degrees $0,\ldots,d-1$, so
$\sum_i c_i k_i=0$. The first value power has degree $d$ after division,
giving $(\sum_i c_i v_i)_1=d!/(d+2)^d\ne0$. Any linear interpolant would
send zero to this nonzero vector. The verifier computes both sums and the
rank witness directly. Consistent dependent targets can still be recalled.

## Spectrum and its scope

For $k\ne0$, decompose the space into $k^\perp$ and the line spanned by
$k$. The action of $H$ on the first summand is the identity in dimension
$d_k-1$. On the second it is multiplication by $\lambda=1-z$, where
$z=\beta\|k\|^2$. At $z=0$ the eigenvalues coincide. The determinant is
$1-z$ and $H^\top H=I+\beta(z-2)kk^\top$.

| $z$ | $\lambda$ | Action along the key |
| --- | --- | --- |
| $z<0$ | $>1$ | Expansion |
| $0$ | $1$ | Identity |
| $0<z<1$ | $(0,1)$ | Strict contraction |
| $1$ | $0$ | Erasure by orthogonal projection |
| $1<z<2$ | $(-1,0)$ | Contraction with sign reversal |
| $2$ | $-1$ | Isometric Householder reflection, determinant $-1$ |
| $z>2$ | $<-1$ | Expansion with sign reversal |

In particular,

$$
\|SH\|_F^2=\|S\|_F^2-\beta(2-z)\|Sk\|_2^2.
$$

The condition $0\le z\le2$ is necessary and sufficient for nonexpansion of
the homogeneous ungated transition for all states. A gate multiplies the
transition by $\alpha$ and a value injects a new term. The bound alone
does not control arbitrary forcing or expanding gates. For a fixed $z>2$,
take $\alpha=1$, $v=0$ and a nonzero initial matrix whose rows are multiples
of $k^\top$. Then $S_t=(1-z)^t S_0$ and its Frobenius norm tends to infinity.
The certificates use $z=5/2$ and rows $k^\top,-2k^\top$, so the squared
norm is $5\|k\|^2(9/4)^t$. The zero key gives $H=I$ for every finite rate.

## A binary32 witness

Start at $I_5$ with unit gates, zero values and $\beta=1/4$. Repeat the
following rows as a four-key chunk 256 times.

$$
K=\begin{pmatrix}
 2&1&1&1&1\\
 1&-2&1&1&1\\
 1&1&2&-1&1\\
 1&-1&1&2&1
\end{pmatrix}.
$$

All four squared lengths are 8. The binary32 $T,W$ themselves satisfy
the exact triangular and corrected-key equations. With denominator $4^t$
the integer path checks every Gram matrix and compares every four steps
against the scaled block $4^4(I-W^\top K)$. Both residuals are zero.

The two rounded paths use left-to-right dot products and round each
operation separately to binary32. The sequential path applies each
rank-one correction. The chunk path evaluates $S-(SW^\top)K$.
Converting the final stored numbers back to exact dyadics gives

$$
\|S_{\rm seq}^\top S_{\rm seq}-I\|_F^2 =
\frac{72811678115822672951}{2^{102}},\qquad
\|S_{\rm seq}-S_{\rm WY}\|_F^2 = \frac{659989}{2^{54}}.
$$

Only the displayed decimal square roots are approximate. Different
reduction orders or fused operations can produce different witnesses.

## Native integer scaling

For the spectral test use $\beta=h/8$, so the key eigenvalue has numerator
$8-h\|k\|^2$. The kernel computes $(8H)^\top(8H)-64I$ directly. The reference
uses $h(h\|k\|^2-16)kk^\top$. Stability and reflection are checked separately
because a zero rate also gives an isometry. The four signed Hadamard memory
keys have squared norm four. With rate $1/4$ the integer recurrence stores
$4^i S_i$ through the fifth write and checks both full readouts.

For a native chunk let $k_i=2u_i$, $v_i=2x_i$, $\beta_i=b_i/4$ and
$\alpha_i=g_i/2$, with $g_i\in\{1,2\}$. In these variables the update is

$$
S_i=(g_i/2) S_{i-1}(I-b_i u_i u_i^\top)+b_i x_i u_i^\top.
$$

Write $D_i=2^i$ for one-based token indices and $D=\operatorname{diag}(D_i)$
locally in this section. Use $p_{ij}=\prod_{r=j+1}^i g_r$ and
$p_{i0}=\prod_{r=1}^i g_r$. The integer residual checks

$$
E=DLD^{-1},\qquad E_{ij}=b_i p_{ij}u_i^\top u_j\quad(j<i),\qquad
B=4DTD^{-1},\qquad (I+E)B=\operatorname{diag}(b).
$$

Here $E$ is strictly lower triangular. To generate column $j$ of $B$,
the reference starts a scaled impulse at $b_j u_j$ with $B_{jj}=b_j$.
Given its current vector $y$, it sets $B_{ij}=-g_i b_i u_i^\top y$
and updates $y$ to $g_i y+B_{ij}u_i$. This computes the response to a
single value impulse independently of the triangular residual.

The batched kernel accumulates the reduced writes and prefix states as

$$
z_i=\sum_{j\le i} B_{ij}(D_j x_j-p_{j0} S_0 u_j),\qquad
D_i S_i=p_{i0} S_0+\sum_{j\le i}p_{ij} z_j u_j^\top.
$$

A separate path uses the sequential prediction error. The reference multiplies
out each full transition in 64-bit integers and checks every narrowing.

Each $u_i$ is a signed axis or a signed pair of ones. Allowed $b_i$ are
0 and 1, plus 2 on an axis. Every homogeneous ungated transition is a
signed partial permutation. Thus each component of the scaled direct state
is bounded by $(1+6i)D_i$ for initial magnitudes at most one and
$|x_{ia}|\le3$. An impulse starts with component magnitudes at most two,
and its homogeneous evolution grows by at most two per token after scaling.
Even allowing the injected faults, $|B_{ij}|\le9D_i/D_j$ and
$|E_{ij}|\le4D_i/D_j$. A triangular residual has magnitude below
20 million. Each component of $z_i$ is bounded by $45iD_i$.
For at most 16 tokens, a two-coordinate readout has magnitude at most
$2(1+45\cdot136)2^{16}<2^{30}$. These bounds also cover partial sums.
The signed 32-bit kernels therefore need no modular interpretation.
