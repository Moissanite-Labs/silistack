# Rotation identities and their limits

Vectors are rows unless a transpose is shown. All division in the
certificates is rational. A pair $(v,r)$ with $r>0$ represents the vector
$v/\sqrt r$. This allows an irrational divisor to be shared exactly.
The proofs below establish the general claims. The [verifier](verify.py)
checks finite instances and counterexamples.

## Theorem 1. Rational Cayley rotations

Suppose $A\in\mathbb Q^{d\times d}$ and $A^\top=-A$. Write $B=I+A$ and
$C=I-A$. For every non-zero column $v$, the scalar $v^\top A v$ equals
its own negative by transposition. Therefore

$$
v^\top Bv=v^\top v>0.
$$

The kernel of $B$ is trivial and its inverse is rational by elimination.
Also $C=B^\top$ is invertible. Since $CB=BC=I-A^2$, their inverses
commute with both matrices. For $Q=CB^{-1}$ we obtain

$$
Q^\top=C^{-1}B=B C^{-1}=Q^{-1},\qquad
\det Q=\frac{\det B^\top}{\det B}=1.
$$

Thus both Gram matrices equal $I$ and $Q\in SO(d,\mathbb Q)$.
The image excludes rotations with eigenvalue $-1$ since $I+Q=2B^{-1}$.
Conversely, if $Q$ is rational orthogonal with $I+Q$ invertible, the
inverse formula $A=(I-Q)(I+Q)^{-1}$ gives a skew matrix. Substituting
$Q^\top=Q^{-1}$ into its transpose gives $A^\top=-A$.

The [group records](data/cayley.json) contain the skew matrix, inverse,
rotation and two determinants at orders 1, 2, 3, 4, 5 and 8. The generator
uses Gauss–Jordan elimination. The verifier multiplies on both sides,
checks the defining equation and recomputes determinants by Bareiss
elimination. The order-two instance will recur throughout these proofs.

$$
J=\begin{pmatrix}0&1\\-1&0\end{pmatrix},\qquad
A=J/2,\qquad P=\frac R5,\quad
R=\begin{pmatrix}3&-4\\4&3\end{pmatrix}.
$$

## Theorem 2. RMS normalisation and the forward map

Take $\epsilon\ge 0$ and restrict attention to positive divisors. Define
$r(x)=xx^\top/d+\epsilon$ and $N(x)=x/\sqrt{r(x)}$. If $Q$ is orthogonal,
then $r(xQ)=xQQ^\top x^\top/d+\epsilon=r(x)$. Hence

$$
N(xQ)=N(x)Q.
$$

Let $G$ be a diagonal channel gain, $U$ an upstream projection and $V$
a downstream projection. Set $U'=UQ$ and $V'=Q^\top(GV)$. For every
input $u$ in the domain,

$$
N(uU')V'=N(uU)QQ^\top GV=N(uU)GV.
$$

For $G=I$ this simply pairs $UQ$ with $Q^\top V$. Biases are omitted.
This substitution applies wherever all consumers of the rotated activation
are transformed consistently. It does not pass through arbitrary pointwise
nonlinearities.

The [forward records](data/network.json) use the six Cayley matrices, a
reflection and a rational normalised Hadamard matrix. They carry the
rotated projections, two output numerators and both squared divisors.
The shared canonical encoding gives bit-for-bit equality of the exact
output pairs. This statement applies before quantisation. Separate
rounding of intermediate products can change the result.

## Theorem 3. Conditions on centring and gain

Write $C_0=I-\mathbf1\mathbf1^\top/d$ for the centring projector.
Gain-free LayerNorm is $L(x)=N(xC_0)$. For orthogonal $Q$ with
$QC_0=C_0Q$, Theorem 2 gives $L(xQ)=L(x)Q$ wherever defined.
Commutation is equivalent to preserving the constant line, or
$Q\mathbf1=\pm\mathbf1$, since orthogonal maps then preserve its
orthogonal complement too. For $\epsilon>0$ this condition is necessary.
Apply the identity to a constant row. Its normalised output is zero, so
the rotated row must also be constant.

With RMS normalisation and gain applied last, the two orders yield
$N(x)QG$ and $N(x)GQ$. Equality for every input holds exactly when
$QG=GQ$, by testing basis vectors. In coordinates this requires
$Q_{ij}(\gamma_j-\gamma_i)=0$. For centred normalisation with centring
preserved, it suffices and is necessary that $C_0(QG-GQ)=0$, since the
normalised centred rows span the centred subspace. Folding $G$ into the
downstream matrix avoids both gain restrictions.

For a general invertible $T$, equality $N(xT)=N(x)T$ for all non-zero
$x$ forces equality of the two divisors. Thus the quadratic form of
$TT^\top-I$ vanishes everywhere. Polarisation gives $TT^\top=I$.

The three [normalisation counterexamples](data/network.json) isolate
each effect. Their two outputs use the same row convention.

| Failure | Input and parameters | Normalise after mapping | Map after normalising | Squared error |
|---|---|---|---|---:|
| Centring | $x=(1,1)$, $Q=P$, $\epsilon=9/25$, unit gain | $(4,-4)/5$ | $(0,0)$ | $32/25$ |
| Post-gain | $x=(1,-1)$, swap channels, $\gamma=(2,3)$, centred, $\epsilon=0$ | $(-2,3)$ | $(-3,2)$ | $2$ |
| Dilation | $x=(1,-1)$, $T=2I$, RMS, unit gain, $\epsilon=0$ | $(1,-1)$ | $(2,-2)$ | $2$ |

In the first row $xP=(7,-1)/5$ and the centred row is $(4,-4)/5$.
In the second row the swap preserves the constant line. The third map
has Gram matrix $4I$.

## Theorem 4. The Walsh–Hadamard scale

Start with $H_1=(1)$ and set

$$
H_{2d}=\begin{pmatrix}H_d&H_d\\ H_d&-H_d\end{pmatrix}.
$$

Symmetry follows by induction. In the product $H_{2d}^\top H_{2d}$,
the off-diagonal blocks cancel and both diagonal blocks equal
$2H_d^\top H_d$. Hence $H_d^2=dI$ for $d=2^k$.
The normalised transform $S_d=H_d/\sqrt d$ is real orthogonal. It is
rational exactly when $k$ is even, since every entry has magnitude
$2^{-k/2}$. In particular, $S_{32}$ lies outside $O(32,\mathbb Q)$.
The integer numerator with squared divisor 32 still gives exact norms
and comparisons.

The generator builds the Kronecker recursion. The verifier builds each
entry independently as $(-1)^{\operatorname{popcount}(i\mathbin{\&}j)}$
with zero-based indices. Each common set bit selects the negative block
at its recursion level.

## Theorem 5. Sharp range reduction and its reverse

For any non-zero row, define $\rho(x)=\|x\|_\infty^2/\|x\|_2^2$.
Summing squares gives

$$
\|x\|_\infty^2\le\|x\|_2^2\le d\|x\|_\infty^2.
$$

Thus $1/d\le\rho(x)\le1$. Equality at the lower bound requires all
magnitudes to agree. A unit spike $e_i$ has $\rho(e_i)=1$. Every entry
of $e_iH_d$ has magnitude one, so

$$
\rho(e_i S_d)=\frac{\|e_iH_d\|_\infty^2}{d\|e_i\|_2^2}=\frac1d.
$$

For a symmetric uniform grid with integer endpoints $\pm m$, $m>0$,
whose maximum represents the largest magnitude in the block, the step is
$\Delta(x)=\|x\|_\infty/m$. It falls by $\sqrt d$ on the spike. This is
the greatest possible reduction under an orthogonal map because the
Euclidean norm is fixed. It gives factors 4 at width 16 and 8 at width 64.
Other clipping rules or groups can give different steps.

**Counterexample to universal suppression.** Let $x=e_iH_d$. Then
$xS_d=\sqrt d\,e_i$, the largest possible peak for a vector of norm
$\sqrt d$. Taking the first row gives the all-ones example, equivalently
$H_de_1$ in one-based column notation. For every even order here, the
Cayley map of $I_{d/2}\otimes(J/2)$ is $I_{d/2}\otimes P$.
It maps each dense pair $(a,b)\in\{\pm1\}^2$ to
$(3a+4b,3b-4a)/5$. The two magnitudes are $1/5$ and $7/5$ in some
order. Its squared peak $49/25$ is strictly below $d$ for every $d\ge2$.
This is a constructive comparison on particular inputs. It cannot by
itself establish what an optimiser learns.

The [range records](data/spread.json) cover the first two rows at orders
2, 4, 8, 16, 32 and 64. The verifier also checks every spike in each order.

## Theorem 6. Residual additions require a common basis

Let the two rows be $x$ and $z$. If $xQ_1+zQ_2=(x+z)Q$ for all $x,z$,
setting each row to zero in turn gives $Q_1=Q=Q_2$. The converse follows
by linearity. If the intended basis is $Q_2$ and $z=f(x)$, the squared
defect is exactly

$$
\|xQ_1+f(x)Q_2-(x+f(x))Q_2\|_2^2
=\|(Q_1-Q_2)^\top x^\top\|_2^2.
$$

For matching block partitions equality is required on every diagonal
block. A Kronecker factorisation does not change the condition on the
assembled maps. One can explicitly convert between bases before adding.

**Counterexample to independent branch rotations.** Use
$Q_1=I_2\otimes P$ and $Q_2=P\otimes I_2$. For $x=(1,0,0,0)$ the
difference is $(0,-4,4,0)/5$ and its squared length is $32/25$.
For $x=(1,0,0,-1)$ the difference vanishes. The [residual witness](data/network.json)
and verifier illustrate why a single successful test cannot prove
mergeability. A restricted input subspace can conceal a mismatch.

## Two rounding counterexamples

The [traces](data/drift.json) use $M_0=I_2$ and store each entry of $P$
rounded to the target format. At each layer compute $M_{t+1}=M_t\,\widehat P$
with each multiplication and then each addition rounded separately to
nearest, ties to even. There is no fused operation. Measure the resulting
matrix exactly using $D_t=\|M_t^\top M_t-I\|_F^2$.

The replay uses 11 and 24 significant bits including the leading bit.
For each non-zero value before rounding, both implementations check
$2^{-14}\le |x|\le1$. Within this range the spacing in the binade
$[2^e,2^{e+1})$ is $2^{e+1-p}$ for precision $p$. The generator uses
fraction rounding in units of that spacing. The verifier uses integer
quotients, remainders and parity, replaying every entry of the matrix.
A stored value such as $1229/2048$ is an exact rational description of
a rounded entry.

| Format | $D_1$ | $D_{128}$ |
|---|---:|---:|
| binary16 | $670761/8796093022208$ | $758396521/549755813888$ |
| binary32 | $180143990463529/39614081257132168796771975168$ | $921015692644140625/9903520314283042199192993792$ |

The defects increase strictly at the sampled layers 1, 16, 32, 64 and 128.
Individual intervening steps can decrease. In the exact controls,
$(R^t)^\top R^t=5^{2t}I$ and $(H_{16}^t)^\top H_{16}^t=4^{2t}I$ by
Theorems 1 and 4. Retaining the integer scales gives $D_t=0$ at every
depth. These powers use arbitrary-precision integers.

## Counting the witnesses

The six general results above have seven families of counterexamples.
The three normalisation cases and one residual mismatch contribute four
individual witnesses. The dense alignment family contributes twelve
inputs. Each rounding format contributes one trace, giving **18 witnesses**
in total. Different layers of the same trace count once.
