# Certificates and constructions

## Two independent equality conditions

Write $W$ for the matrix of $M>d$ columns of squared norm $c>0$ and
$G=W^\top W$. The columns lie in the range of a symmetric idempotent $P$
of trace $d$. In ordinary $d$-row coordinates $P=I_d$. In an embedding,
the verifier checks $PW=W$, $P^2=P$ and the trace directly.

For $A=WW^\top$ we have $\langle A,P\rangle_F=Mc$, $\|P\|_F^2=d$ and
$\|A\|_F^2=\operatorname{tr}(G^2)$. Subtracting the orthogonal projection
onto the line spanned by $P$ gives the exact Frobenius–Cauchy–Schwarz slack

$$
D=\left\|A-\frac{Mc}{d}P\right\|_F^2
=\operatorname{tr}(G^2)-\frac{M^2c^2}{d}
=\sum_{i\ne j}G_{ij}^2-\frac{M(M-d)c^2}{d}\ge0.
$$

The last equality uses the $M$ diagonal terms $c^2$. Let $a$ and $p$ be
the mean and maximum of $G_{ij}^2/c^2$ over the **ordered** distinct pairs.
With $b=(M-d)/(d(M-1))$, the [Welch bound](https://doi.org/10.1109/TIT.1974.1055219)
follows from two nonnegative terms.

$$
p-b=\underbrace{\frac{\sum_{i\ne j}(pc^2-G_{ij}^2)}{M(M-1)c^2}}_{p-a}
+\underbrace{\frac{D}{M(M-1)c^2}}_{a-b}.
$$

Thus $a=b$ exactly when $A=(Mc/d)P$, and $p=a$ exactly when all squared
off-diagonal entries agree. Both conditions together characterise an
equiangular tight frame (ETF). The verifier checks these equivalences
and the identities with zero residual, including when $D>0$. The JSON
fields `slack` and `spread` store $D$ and $p-a$ respectively.

### Attainment

| Construction | Intrinsic $(d,M)$ | Rows stored | $c$ | $p$ |
| --- | --- | ---: | ---: | ---: |
| Centred simplex | $(2,3),(4,5),(5,6)$ | $d+1$ | $d/(d+1)$ | $1/d^2$ |
| Sign simplex | $(3,4),(7,8),(15,16)$ | $d$ | $d$ | $1/d^2$ |
| Steiner | $(6,16)$ | 6 | 3 | $1/9$ |
| Orthogonal complement | $(10,16)$ | 10 | 5 | $1/25$ |
| Conference grid | $(5,10)$ | 10 | $1/2$ | $1/9$ |
| Four parallel classes | $(25,50)$ | 25 | 49 | $1/49$ |
| Paley | $(3,6)$ | symbolic Gram | 1 | $1/5$ |

**Simplex.** With $J$ the all-ones matrix, $W=P=I-J/M$ projects onto
the sum-zero hyperplane. Deleting the constant row of a Sylvester
Hadamard matrix of order $M$ instead gives $G=MI-J$ in $M-1$ rows.

**Steiner pair.** In the [Steiner construction](https://arxiv.org/abs/1009.5730),
use the six edges of the complete graph on four vertices as rows.
At each vertex place the three nonconstant rows of a Hadamard matrix
of order four on its incident edges in a private block of four columns.
Rows are orthogonal with squared norm 8. Columns within a block have
inner product $-1$, and columns in different blocks meet on one edge.
For the complement, negate one endpoint block of each edge row and add
four rows formed by sums and differences of constant block vectors in
two disjoint pairs. Together the sixteen rows have Gram $8I$.

**Conference matrices.** If $C=C^\top$ has zero diagonal, signs elsewhere
and $C^2=(M-1)I$, then $G=I+C/\sqrt{M-1}$ satisfies $G^2=2G$.
Consequently $G/2$ is an orthogonal projector of rank $M/2$ and $G$ is
positive semidefinite. For order six, border a five-cycle with positive
signs, using $+1$ on its edges and $-1$ on nonedges. The integer check of
$C^2=5I$ certifies the algebraic Gram without rounding a radical.
For order ten use a $3\times3$ grid with positive signs for shared rows
or columns and negative signs otherwise. Border it the same way and
store $W=P=(3I+C)/6$.

**A rational conference frame in 25 rows.** On the 49 points $(x,y)$
modulo seven, group lines by the values of $x,y,x+y,x+2y$. The incidence
matrix $E$ has four classes of seven rows. Within each class the lines
are disjoint, and lines from different classes meet once. On the
24-dimensional space of coefficients summing to zero separately in
each class, $EE^\top$ acts as $7I$. Call the projector onto that space $Q$.

Start with seven copies of a four-row integer orthogonal block of squared
row norm 7 as a block diagonal matrix. Map its first four rows, one at a
time, to the class indicators by reflecting in the hyperplane normal to
the difference of the current and target rows. Each reflection is rational
and fixes the previous targets. Pair the remaining 24 rows, replacing
each pair by its sum and difference. The resulting matrix $U$ satisfies
$UU^\top=14I$ and $U^\top U=14Q$.

Use $(7,1,\ldots,1)$ as the first row and $[0\mid UE]$ below it.
The rows are orthogonal with squared norm 98. Two finite columns sharing
$r$ lines have inner product $1+14(r-4/7)=14r-7$. This is 49 on the
diagonal and $\pm7$ otherwise. The extra column has inner product 7
with each finite column. Thus $C=(G-49I)/7$ has $C^2=49I$.

## Limits of rational coordinates

A rational dictionary has rational $G_{ij}/c$. At $(3,6)$ the Welch
value $1/5$ is a nonsquare in $\mathbb Q$, which excludes rational
coordinates even in a larger Euclidean space.

For a simplex, the complementary rank-one projector has constant diagonal
$1/M$. Column sign changes therefore put the Gram in the form $t(MI-J)$
with $t=c/d$. Every $d$-column principal minor is $t^d M^{d-1}$.
In $d$ rational rows this must be a square. For even $d$ this requires
$M$ square, excluding $(2,3)$ and $(4,5)$.

At $(5,6)$ the determinant forces $t$ square. Divide the columns by
$\sqrt t$ and append a row of ones. The resulting six rows would be
orthogonal of squared norm 6. Four such rows can be sent to the explicit
four-dimensional block checked in `frames.py`, extended by two zeros.
The rational reflections above work in any positive definite rational
inner product space. The remaining two rows would then represent 6 as
a sum of two rational squares, which is impossible.

For $(5,10)$ any real ETF gives a conference matrix $C=3(G/c-I)$.
Change signs to make the first off-diagonal row positive. Since $C^2=9I$,
the positive edges on the remaining nine points form a 4-regular graph
with one common neighbour for adjacent vertices and two for nonadjacent
vertices. To identify the graph, fix a point. Its neighbours split into
two edges. Each of its four nonneighbours joins one endpoint of each
edge, and each cross pair occurs once by the common-neighbour count.
The four nonneighbours induce a cycle. Adjacent points of the cycle
must share one endpoint among the original neighbours. This determines
the grid up to relabelling.

The grid's $+3$ eigenspace has an orthogonal rational basis of squared
norms $18,6,6,18,18$, checked by reconstructing its projector. A rational
five-row ETF would supply another orthogonal basis with equal squared
norm $s$. A change of rational basis multiplies the determinant by a
square, so $s/18$ must be a square. Rescale to norm squared 18 and align
three rows with the three basis vectors of that norm by reflections.
The remaining space would represent $18=6(u^2+v^2)$ over the rationals.

For both impossibilities, clearing denominators and cancelling common
factors would give a primitive integer solution of $x^2+y^2=nz^2$ for
$n=6$ or $3$. The verifier exhausts residues modulo nine. Every solution
has all three entries divisible by three.

## Gerzon ceiling

For $d\ge2$ the Welch value is strictly below 1. Unit representatives of
equiangular lines of squared coherence $q<1$ give projectors $P_i=w_iw_i^\top$
with Frobenius Gram $(1-q)I+qJ$. For any nonzero real coefficient vector $a$,

$$
\left\|\sum_i a_i P_i\right\|_F^2=(1-q)\|a\|_2^2+q\left(\sum_i a_i\right)^2>0.
$$

Thus these projectors must be independent in the space of symmetric
matrices, of dimension $D=d(d+1)/2$. This excludes a real ETF for $M>D$.
In dimension one repeated unit lines have $q=1$, so this argument
requires distinct lines or the stated restriction on $d$.

The five examples use the axes and $(3e_i+4e_j)/5$ for $i<j$. Their upper
triangles span all $D$ coordinates. Adding $(3e_1-4e_2)/5$ gives a
distinct $(D+1)$st line. The two signed projectors on that pair sum to
$(18P_1+32P_2)/25$, where $P_1,P_2$ are the axis projectors. Exact rank
and this dependence are checked in dimensions 2, 3, 4, 5 and 7.

## From coherence to sparse recovery

For $x=Wz$, take the nonempty support $S$ of size at most $k$. Write
$\mu=\max_{i\ne j}|G_{ij}|/c$. The Babel function $B(t)$ is the largest
sum of $t$ absolute off-diagonal entries in a single Gram row, divided
by $c$. Sorting each row gives $B(t)\le t\mu$ exactly. The data record
$B(t)^2$ for $0\le t\le k$.

### Restricted Grams

Let $R=c B(k-1)$ and $r_i=\sum_{j\in S,\ j\ne i}|G_{ij}|$. For both signs
and all real vectors $u$ on $S$,

$$
R\|u\|^2 \pm u^\top(G_S-cI)u
=\sum_i (R-r_i)u_i^2+
\sum_{i<j}|G_{ij}|(u_i\pm\operatorname{sign}(G_{ij})u_j)^2\ge0.
$$

Here $G_S=W_S^\top W_S$. The verifier checks each diagonal remainder
on every size-$k$ support. Smaller supports follow by zero extension.
This gives the Gershgorin bounds

$$
(1-(k-1)\mu)c\|u\|^2 \le u^\top G_S u \le
(1+(k-1)\mu)c\|u\|^2 .
$$

### OMP, duality and the nullspace

Assume $(2k-1)\mu<1$. The lower bound gives full column rank. For each
$j\notin S$, set $a_j=G_S^{-1}W_S^\top w_j$. From
$\|(G_S-cI)a_j\|_1\le c(k-1)\mu\|a_j\|_1$,

$$
\|a_j\|_1\le\frac{k\mu}{1-(k-1)\mu}<1.
$$

This is the [exact recovery condition](https://users.cms.caltech.edu/~jtropp/papers/Tro04-Greed-Good.pdf).
Any nonzero residual $r$ in the active span has
$|w_j^\top r|=|a_j^\top W_S^\top r|<\|W_S^\top r\|_\infty$ for every
inactive atom. The largest absolute score therefore selects an active
atom. Orthogonal projection makes all previously selected scores zero
and keeps the residual in the active span. Induction and full rank give
exact coefficients after $|S|$ steps. The verifier checks each selection,
breaking ties by lowest index, then both $x-W\hat z=0$ and $\hat z-z=0$.

For any $h$ with $Wh=0$, $h_S=-\sum_{j\notin S}a_j h_j$.
A nonzero $h$ must have a nonzero inactive part, hence
$\|h_S\|_1<\|h_{S^c}\|_1$. This proves the strict nullspace inequality for
[basis pursuit](https://pmc.ncbi.nlm.nih.gov/articles/PMC153464/).
An explicit dual vector is

$$
v=W_S G_S^{-1}\operatorname{sign}(z_S).
$$

Its active scores equal the signs, all $+1$ here. Every inactive absolute
score is at most $\|a_j\|_1$. Thus $x^\top v=\|z\|_1$, and every feasible
code $y$ satisfies $\|y\|_1\ge y^\top W^\top v=x^\top v$. Equality forces
$y_{S^c}=0$ by strict dual slack and $y_S=z_S$ by full rank. Uniqueness
holds even among signed codes.

Welch implies that this particular coherence guarantee requires
$(2k-1)^2(M-d)<d(M-1)$. Failure of that inequality leaves individual
instances undecided. The collision examples below prove actual failures.

### Thresholding and collisions

Use the strict JumpReLU rule $J_\tau(s)=s\,\mathbf 1_{\{s>\tau\}}$ on
raw scores $s=W^\top x$. For $z\ge0$ let $L,H$ be the minimum and
maximum positive coefficients. Then

$$
\min_{i\in S}s_i\ge c(L-(k-1)\mu H),\qquad
\max_{j\notin S}s_j\le ck\mu H.
$$

If $(2k-1)\mu H<L$, choose $\tau$ strictly between the inactive upper
bound and active lower bound. The verifier squares only nonnegative
quantities when checking the interval. The mask recovers $S$ in one step.
Solving $G_S\hat z_S=s_S$ removes interference from the amplitudes.
OMP and basis pursuit need no amplitude ratio, as illustrated by the
`large-range` and `uneven-triple` records.

The weaker inequality $(k-1)\mu H<L$ ensures positive active scores.
For the tetrahedron, reverse the last two columns of the sign simplex.
Now $w_1+w_2=w_3+w_4$. Both disjoint codes have $k=2$ and
$(k-1)\mu H/L=1/3$, yet $s=(2,2,2,2)$. Threshold 1 fires both inactive
features. The strict OMP condition is exactly at equality.
For the centred triangle, reversing the third column gives
$w_1+w_2=w_3$ with $\mu=1/2$. The first code has scores
$(1/3,1/3,2/3)$, and the inactive atom scores highest.
No deterministic encoder of $x$ can return both distinct codes.

The paired records `separated-omp` and `inseparable-scores` show that
thresholding can fail even with unique sparse recovery. Reverse column
three of the seven-dimensional sign simplex and take $z=(5,1,0,\ldots,0)$.
Here $(k-1)\mu H/L=5/7$ and $(2k-1)\mu=3/7$. The active scores are
34 and 2, but the third atom scores 6. The same dictionary and code
pass the OMP and strict dual checks.

### Penalised reconstruction

Consider $F(y)=\|x-Wy\|_2^2/2+\lambda\|y\|_1$. In both records
$G_S=cI$, $0<\lambda<cL$, and $p_i=\max(0,z_i-\lambda/c)$.
Writing $r=x-Wp$, one gets $W_S^\top r=\lambda\mathbf 1$.
The verifier also checks $|w_j^\top r|<\lambda$ for every inactive atom.
Thus $W^\top r/\lambda$ is a strict subgradient certificate. Expanding
$F(p+h)-F(p)$ gives $\|Wh\|^2/2$ plus the nonnegative subgradient gap.
Equality forces $h_{S^c}=0$ and $Wh=0$, so full active rank forces $h=0$.

Every active feature loses $\lambda/c$ and the reconstruction term is
$|S|\lambda^2/(2c)>0$. The orthogonal example loses $8/27$ in
reconstruction and the union of two bases loses $25/4$. On these inputs
both the largest $|S|$ scores and JumpReLU at $\tau=\lambda$ recover
$z$ after dividing retained scores by $c$. Tightness alone would not
imply orthogonal active columns or the strict inactive KKT inequalities.

### Binary32 drift

The two examples use one and two active features respectively. All input
entries, the activations and the threshold are exactly representable.
Multiply and accumulate in row order, rounding each product and sum
separately to binary32, nearest with ties to even. One product of $2^{26}$
or two products of $2^{25}$ reach $2^{26}$. The next contributions are
$-1,-2,-2$. The predecessor of $2^{26}$ is $2^{26}-4$, so each addition
rounds back to $2^{26}$. The inactive score crosses strictly,

$$
67\,108\,859 < \tau=67\,108\,860 < 67\,108\,864 .
$$

The generator uses binary32 packing. The verifier computes the exponent,
spacing and integer quotient with rational tie tests. Other reduction
orders can give different results.

## Native arithmetic contract

The batch validator enforces $1\le d\le32$, $d<M\le64$, $|W_{ri}|\le8$,
equal positive squared norms, $0\le z_i\le64$, $1\le\lambda\le2^{17}$ and
$0\le\tau\le2^{24}$ for integer inputs. Each lane represents an independent
dictionary. Scalar and vector kernels store signed 64-bit values. The
vector instructions multiply signed 32-bit factors into 64-bit products.
The bounds below ensure each such factor fits.

* $|G_{ij}|,c\le2^{11}$, so $G_{ij}^2\le2^{22}$ and
  $d\sum_{i\ne j}G_{ij}^2\le2^{39}$. The integer slack is $dD$.
  The peak check compares $d(M-1)\max_{i\ne j}G_{ij}^2$ with $(M-d)c^2$.
* $|x_r|\le2^{15}$ and $|s_i|\le2^{23}$. The engine emits the strict
  threshold mask and whether it matches the code support.
* For the scaled proposal $p_i=\max(cz_i-\lambda,0)$, both $p_i$ and
  $cz_i-p_i$ are bounded by $2^{17}$. Hence
  $\|cx-Wp\|_\infty\le2^{26}$ and
  $\|W^\top(cx-Wp)\|_\infty\le2^{34}$. The last quantity needs 64-bit
  accumulation. The KKT check for $p/c$ requires active dual entries
  $c\lambda$ and inactive magnitudes at most $c\lambda$. It tests
  optimality, allowing equality on inactive atoms. The Python shrinkage
  examples separately require strict slack for uniqueness.

The C verifier recomputes slack from $\|dWW^\top-McI\|_F^2/d$ and
correlations and KKT scores from $G$. Python independently checks the
native dump with unbounded integers. Some fixtures deliberately fail
support recovery or KKT. A correct negative result passes verification.
