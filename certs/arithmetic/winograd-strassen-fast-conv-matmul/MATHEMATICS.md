# The algebra behind the certificates

## Transposed interpolation

Let $m,r\geq 1$ and $n=m+r-1$. We want $m$ consecutive outputs
from $n$ inputs. Choose $n-1$ distinct rational points $S$ and put
$P(X)=\prod_{t\in S}(X-t)$. Take the value at infinity of a polynomial
of width $w$ to mean its coefficient of $X^{w-1}$, even when that
coefficient is zero.

For $\deg h<n$, reduction modulo each $X-t$ gives $h(t)$. Subtract
the leading term $h_\infty P$ and interpolate the remainder of degree
at most $n-2$. This gives the Cook–Toom construction

$$
h(X)=\sum_{t\in S}h(t)\frac{P(X)}{(X-t)P'(t)}+h_\infty P(X).
$$

Indeed the difference has zero leading coefficient and $n-1$ distinct
roots, which forces it to vanish. The same reasoning includes $n=1$,
where the sum is empty.

Write $[X^k]$ for coefficient extraction. At a finite point $t$ take

$$
(A^\top)_{it}=t^i,\qquad G_{tj}=\frac{t^j}{P'(t)},\qquad
(B^\top)_{tk}=[X^k]\frac{P(X)}{X-t}.
$$

At infinity take the last unit vectors of widths $m$ and $r$ for the
first two factors and the coefficients of $P$ for the third. The infinity
value of $X^i X^j$ equals the product of the two infinity values since
$i+j=n-1$ requires both indices to be maximal. Substituting that monomial
in the interpolation formula yields

$$
\sum_t (A^\top)_{it}G_{tj}(B^\top)_{tk}=[k=i+j].
$$

Pair with $g_jd_k$ and sum to obtain the identity for arbitrary rational
data and filters,

$$
y=A^\top\big[(Gg)\odot(B^\top d)\big].
$$

For two axes the coefficient is the product of two such sums. This gives

$$
Y=A^\top\big[(GgG^\top)\odot(B^\top dB)\big]A.
$$

The coefficient argument covers non-separable tiles and filters. The
[verifier](proofs/winograd.py) checks every index of both tensors for
$r=3$ and $m\in\{2,4,6\}$. The six counts in increasing width, with the
one-dimensional case first at each width, are 24, 576, 72, 5,184, 144 and
20,736. The convention agrees with the minimal filtering formulation in
[Lavin and Gray](https://openaccess.thecvf.com/content_cvpr_2016/papers/Lavin_Fast_Algorithms_for_CVPR_2016_paper.pdf#page=2).

## A matching lower bound

Count one multiplication for the product of a linear form in the data
and a linear form in the filter, allowing arbitrary rational linear
preprocessing and recombination. Arrange the coefficients as a matrix
with rows $(i,j)$ and columns $k$. A single product with output weights
$u_i$, filter weights $v_j$ and data weights $w_k$ contributes
$(u_i v_j)w_k$, a matrix of rank at most one.

For each $k$ choose $i=\min(k,m-1)$ and $j=k-i$. The selected row has
a single one, in column $k$. The resulting identity minor has order $n$.
Making this choice independently on both axes gives one of order $n^2$.
The stored row indices let the verifier check the actual minors in the
transformed coefficients. Interpolation attains both lower bounds. Hence
$\mu(F(m,r))=n$ and $\mu(F(m\times m,r\times r))=n^2$ over the rationals.
The ratio to direct work is $(mr/n)^d$ for dimension $d$.

## Conditioning depends on the points and scaling

For $r=3$ and $m=2q$ use the finite points $0,1,-1,\ldots,q,-q$.
Let $V$ evaluate the $n$ monomials at these points and at infinity, and
let $D$ be diagonal with entries $1/P'(t)$ and final entry 1. The verifier
multiplies out $V B D=I$ and $B^\top V^\top D=I$ before computing the
maximum absolute row sums of each matrix and its inverse.

| $m$ | Largest magnitude in $V$ | $\kappa_\infty(V)$ | Largest magnitude in $B^\top$ | $\kappa_\infty(B^\top)$ |
| --- | --- | --- | --- | --- |
| 2 | 1 | 8 | 1 | 4 |
| 4 | 32 | $693/2$ | 5 | 40 |
| 6 | 2,187 | $491180/3$ | 49 | 925 |

The extreme point contributes $q^{m+1}$ to the largest entry of $V$.
The constant coefficient of the interpolant equals its value at zero,
so $(V^{-1})_{00}=1$. Thus $\kappa_\infty(V)\ge q^{m+1}$. In the actual
input transform, the last row represents $X\prod_{j=1}^q(X^2-j^2)$,
whose linear coefficient has magnitude $(q!)^2$. Other choices of
points or scalings can change both condition numbers. The growth
bound alone says nothing about the rounding error of a particular tile.

## Ordered multiplication

Write the two matrices in row-major order as $(a,b,c,d)$ and
$(e,f,g,h)$. The [coefficient tables](certificates/strassen.json)
describe the following products and recombinations.

$$
\begin{aligned}
M_1&=(a+d)(e+h) & M_2&=(c+d)e & M_3&=a(f-h) \\
M_4&=d(g-e) & M_5&=(a+b)h & M_6&=(c-a)(e+f) \\
M_7&=(b-d)(g+h).
\end{aligned}
$$

$$
\begin{aligned}
C_{11}&=M_1+M_4-M_5+M_7=ae+bg,\\
C_{12}&=M_3+M_5=af+bh,\\
C_{21}&=M_2+M_4=ce+dg,\\
C_{22}&=M_1-M_2+M_3+M_6=cf+dh.
\end{aligned}
$$

The [verifier](proofs/strassen.py) expands signed words in the free
associative ring and collects only identical words. Distributivity and
additive cancellation therefore suffice in every associative ring.
Matrices of equal square size form such a ring, so the same identity
applies at every level. With $T(0)=1$, $T(k+1)=7T(k)$ gives $7^k$ leaves.
Direct recursion branches eight ways. At depth four the ratio is
$4096/2401$, approximately 1.706. The certificate also checks the
observed leaf counts and full products for depths zero through four.

Replace $af$ in the expanded $M_3$ by $fa$, leaving $-ah$ untouched.
Both $C_{12}$ and $C_{22}$ gain $fa-af$. Sorting the letters within
each word proves the difference vanishes for all commuting scalars.
For $a=E_{12}$ and $f=E_{21}$, $af=E_{11}$ and $fa=E_{22}$.
The recorded 4 × 4 example checks the commutator in both affected
blocks and zero difference in the others.

## Two finite-precision failures

The [rounding oracle](proofs/rounding.py) computes the nearest multiple
of $2^{\max(e,e_{\min})-p+1}$ for a nonzero value with binary exponent
$e$. It breaks ties towards the even significand. The two formats use
$(p,e_{\min},e_{\max})=(11,-14,15)$ and $(24,-126,127)$ respectively,
following the [binary format parameters and rounding rules](https://pmc.ncbi.nlm.nih.gov/articles/PMC8905452/).
Zero is represented by the rational zero. Subnormals are retained.
Overflow raises an error and neither example reaches it. Input values
and transform coefficients are rounded on storage. Each dot product
rounds every multiplication and then every addition from left to right.
The two-sided transforms multiply on the left first.

* **Binary16.** Fill a 6 × 6 tile with ones except for 2,020 at zero-based
  position $(1,3)$. Set only $g_{2,2}=1$ in a zero 3 × 3 filter.
  The direct outputs all equal 1 because the exceptional row is never
  selected. Four overlapping width-two transforms return sixteen ones
  as well. The width-four transform returns a last row of
  $(0,0,0,-32)$. In the first inverse pass, the last row of the
  transform meets the leading-coefficient column. The recorded partial
  sums end with $40380-40380=0$ in rational arithmetic and
  $40352-40384=-32$ in binary16. The second pass carries that residual
  into the bottom-right entry. The maximum absolute and relative errors
  are both 33.
* **Binary32.** Put $t=2^{26}$, $P=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$
  and $Q=\left(\begin{smallmatrix}1&0\\-1&1\end{smallmatrix}\right)$.
  Multiply $\operatorname{diag}(tP,P)$ by $\operatorname{diag}(tQ,Q)$.
  In $M_1$ the two sums round to $tP$ and $tQ$, so the product loses
  $(2t+1)PQ$. The lower-right block computed by the seven-product
  schedule is zero. Direct binary32 gives the exact $PQ$ in that block
  and the exact $t^2PQ$ in the other diagonal block.

The [stored matrices](certificates/rounding.json) include every output,
the rounded operands of $M_1$ and its rounded product. Each witness
also runs through the same transforms with exact rational arithmetic.
