# Exact scaling, rounding and obstructions

Let $W$ be an $m\times n$ rational matrix, $X$ an $n\times T$ rational matrix and $D=\operatorname{diag}(s)$ with positive rational entries. Each row has its own quantization groups. For bit width $b$, put $q=2^{b-1}-1$. A group $v$ has step $\Delta=\max_j |v_j|/q$ and reconstruction $\Delta\,\operatorname{RTNE}(v_j/\Delta)$. A zero group has step, codes and reconstruction all zero.

## Diagonal identity and channel error

Each summand of $(WD)(D^{-1}X)$ equals $W_{ij}s_j X_{jt}/s_j=W_{ij}X_{jt}$. This proves zero residual for all positive scales, regardless of the grouping or number of tokens.

Write $\Delta'_{ij}$ for the scaled step of the group containing $W_{ij}$. Put $r(z)=\operatorname{RTNE}(z)-z$, taking the residual as zero for a zero group. The contribution $E_j$ of channel $j$ to reconstructed output minus original output satisfies

$$
(E_j)_{it}=\frac{\Delta'_{ij}}{s_j}\,r(W_{ij}s_j/\Delta'_{ij})X_{jt},
\qquad
\|E_j\|_F^2=\frac{\sum_t X_{jt}^2}{s_j^2}
\sum_i(\Delta'_{ij})^2 r(W_{ij}s_j/\Delta'_{ij})^2 .
$$

Every residual has magnitude at most $1/2$, with equality at a half-integer. Thus $|(E_j)_{it}|\le\Delta'_{ij}|X_{jt}|/(2s_j)$. The total squared error is $\|\sum_j E_j\|_F^2$. Cross terms need not vanish.

Fix one row and one group. Scale only the target by $s\ge1$. Let $d$ be its original absolute weight and $M$ the largest other magnitude, with empty maximum zero. The step is $\max(M,sd)/q$.

* When $sd\le M$, the step stays fixed. The target's absolute envelope contracts by exactly $1/s$, its squared envelope by $1/s^2$. At INT4, $(1/2,7)$ attains the bound at both 1 and 3. For $(1,7)$ the normalized residual instead moves from 0 to $1/2$ at $s=3/2$.
* When $sd\ge M$ and $d>0$, the target has code $\pm q$ and zero error. Its half-step envelope saturates at $d|X_{jt}|/(2q)$. For $M>0$, every other channel's weight envelope grows by $sd/M$ relative to the step $M/q$. Relative to $s=1$ the factor is $sd/\max(d,M)$. An actual error can fall. In $(1,7,3/2)$, moving from $s=7$ to $21/2$ raises the step from 1 to $3/2$ and makes the third weight exact.

## Optimal scale for the quadratic proxy

Use the exact RMS squares $a_j^2=\sum_t X_{jt}^2/T$. Write $A=a_j^2$ and $B=\sum_{k\ne j}a_k^2$ within the group. The factor $1/12$ is the variance of uniform unit-width rounding noise. Here it defines a proxy. Deterministic RTNE on fixed weights need not follow that noise law.

$$
12q^2\mathcal L(s)=\max(M,sd)^2(A/s^2+B)
=\begin{cases}
M^2(A/s^2+B) & sd\le M,\\
d^2(A+Bs^2) & sd\ge M.
\end{cases}
$$

For $d>0$ let $k=\max(1,M/d)$. Subtracting the value at $k$ gives the exact identity

$$
12q^2(\mathcal L(s)-\mathcal L(k))=
\begin{cases}
M^2A(s^{-2}-k^{-2}) & 1\le s<k,\\
d^2B(s^2-k^2) & s\ge k .
\end{cases}
$$

Both differences are nonnegative. With $A,B>0$ only $s=k$ gives equality. This proves global optimality, including when the target already dominates. No salience threshold is needed. For instance $d=1,M=4,A=1,B=1024$ violates $A>B(d/M)^2$ and still has unique optimum 4. A grid containing $k$ inherits the minimum. Otherwise monotonicity reduces the search to its nearest available neighbours on either side.

When $A=0$ the left branch is flat. When $B=0$ the right branch is flat. If $d=0$ and $M^2A>0$, the infimum is approached only as $s$ tends to infinity. The remaining $d=0$ cases are constant.

A deterministic triangle bound at token $t$ is $\max(M,sd)(|X_{jt}|/s+\sum_{k\ne j}|X_{kt}|)/(2q)$. It too decreases weakly up to $k$ and increases weakly afterwards. It bounds a sum of errors even when the channels are correlated.

## Uniform scales and incompatible rows

For any positive common multiplier $c$, the step is multiplied by $c$, codes stay fixed and the inverse scaling of $X$ cancels $c$ exactly. This also permits a common factor to be removed from a nonuniform scale vector.

For arbitrary positive scales set $H=\max_j |w_j|s_j$, $h=\min_j s_j$ and $P=\max_j |w_j|$. The largest effective per-weight envelope is $H/(2qh)\ge P/(2q)$, with equality precisely when $H=Ph$. If all magnitudes equal $P>0$, every nonconstant scale vector makes the inequality strict. Equal activations alone allow equality. For $(1,4)$ and scales $(4,1)$ the maximum envelope is unchanged. With input rows $(1,1)$ and $(1,-1)$, the INT4 squared output error falls from $2/49$ to zero.

The two-row matrix with rows $(1,4)$ and $(4,4)$ has unique proxy optima 4 and 1 for scaling column one when both activation energies are positive. Any common scale misses at least one optimum. On the actual RTNE grid $s=7$ happens to make both rows exact.

For an obstruction to simultaneous zero output error, use

$$
W=\begin{pmatrix}1&4&0\\4&4&4/7\end{pmatrix},
\qquad X=\begin{pmatrix}16&16&16&16\\1&-1&1&-1\\1&1&-1&-1\end{pmatrix}.
$$

The rows of $X$ are nonzero and orthogonal, so no weight error can cancel across all tokens. Row one is exact at 4 and inexact at 1. Row two is exact at 1. For every $s>1$ the third entry of row two needs code $1/s$, strictly between zero and one. Hence no $s\ge1$ attains both rows' minimum error.

## Refinement and parity

A child maximum cannot exceed its parent maximum and some child retains the maximum. At fixed bit width this proves weak monotonicity of the steps and half-step bounds. A weight's realized error is its distance to the lattice of multiples of the step. Extending the lattice beyond the finite code range leaves that distance unchanged for in-range inputs.

If a child step is exactly half of its parent's, the finer lattice contains the coarser one. A normalized integer becomes an even integer. For a nonnested split, take $(3,14,21,0)$ at INT4 and separate the first two weights from the last two. The first step falls from 3 to 2. Weight 3 moves from code 1 to the tie $3/2$, rounds to even code 2 and reconstructs as 4. The squared error rises from zero to one.

The refinement sweep checks every integer parent maximum from 1 to 32, each integer child maximum from zero through its parent, and every signed integer weight in that child range. It finds 2,732 increases in 12,528 cases, including zero increases in 288 exact halvings.

## Power-law search

For $\alpha=k/4$ with $k=0,\ldots,4$, choose $a=(256,1,\ldots,1)$ with 16 ones. Its mean is $16=2^4$, so $s_j=(a_j/16)^\alpha$ is rational in every case. Each token has $X_{jt}=a_j(-1)^{\operatorname{popcount}(j\mathbin{\&}t)}$ for zero-based $j$ and $0\le t<32$, with bitwise AND. Two distinct sign rows have cancelling products in token pairs differing at a bit where their indices differ. Thus the summed squared output error equals $32\sum_j(a_j e_j)^2$ for effective weight errors $e_j$.

Remove a common factor to obtain relative scales $(4^k,1,\ldots,1)$. Set the weights to $(1,4^r,\ldots,4^r)$ for $r=0,\ldots,4$. At $k=r$ every weight sets the scaled maximum. At every other index the smaller weight needs noninteger code $7/4^{|k-r|}$. Orthogonality makes the output error strictly positive there. The proxy also has unique optimum $k=r$. This gives three strict interior wins and two strict endpoint wins with identical activations.

With first weight 1 followed by eight pairs $(21,-1)$, the minimum squared output error is $104960/49$ at $3/4$, while the proxy reaches 204 at $1/2$. Replacing 21 by 111 produces a tie in actual loss at $1/2$ and $3/4$.

Fourth-power activations alone do not guarantee a rational fourth root of the mean. For $(16,1)$ the mean is $17/2$. Its reduced denominator precludes a rational fourth root. Removing the common normalization gives $(2^k,1)$ and exactly the same effective steps. For weights $(1,R)$ with integer $1\le R\le64$, seven cases have a strict interior win over both endpoints on orthogonal activations.

## Bit widths and affine ranges

At maximum magnitude $P>0$, the steps for INT3, INT4 and INT8 are $P/3,P/7,P/127$. Each half-step bounds the absolute rounding error. Adding a bit changes $q$ to $2q+1$, so the exact step ratio is $q/(2q+1)<1/2$. At fixed step the representable maximum is $q\Delta$.

Include zero in the calibration interval $[l,h]$ and set $R=h-l>0$, $P=\max(-l,h)$. For unsigned codes from 0 through $N$, use $\delta=R/N$ and integer zero point $z=\operatorname{RTNE}(-l/\delta)$. Quantize with $\operatorname{clip}(\operatorname{RTNE}(v/\delta)+z,0,N)$ and subtract $z$ before dequantizing. The translated interval lies within $[-1/2,N+1/2]$, so clipping still leaves error at most $\delta/2$.

Since $P\le R\le2P$, the ratio of symmetric step to affine step is $NP/(qR)$.

* Matching the symmetric interval count $N=2q$ gives ratios from 1 to 2. The endpoints occur for a balanced range and a one-sided range respectively.
* Using all unsigned codes gives $N=2q+1$ and ratios from $(2q+1)/(2q)$ to $(2q+1)/q$. The one-sided INT4 ratio is $15/7>2$.

## Binary16 limits

Take $w=2047/256$, $x=1/2048$, $s=2^{14}$. Both products in the diagonal identity equal $2047/524288$ over the rationals. The scaled operands are $131008$ and $2^{-25}$. The first rounds to positive infinity, the second ties to even zero. Their floating product is NaN.

Positive numbers round to finite nonzero binary16 values precisely in $(2^{-25},65520)$. The lower endpoint ties to zero and the upper endpoint carries into overflow. Therefore both scaled operands are safe exactly when

$$
\max(2^{-25}/w,x/65520)<s<\min(65520/w,2^{25}x).
$$

Intersecting with positive binary16 scales gives the closed discrete range $[2^{-24},8192]$ for this witness. Clamping to 8192 yields $65504$ and $2^{-24}$, whose product is exact. This criterion concerns the two operands. Other inputs can require additional bounds on accumulation.

The verifier rounds rationals to binary16 words, checks every positive finite scale and compares all midpoint decisions with the standard half encoder. On encoder overflow it supplies the positive infinity word explicitly. It unpacks the rounded operands and tests their product for NaN. On AVX-512F, an independent hardware check converts all four exact binary32 intermediates to binary16, widens them exactly and verifies both products.

## Integer implementation

The native INT4 groups have eight weights with $|w_j|\le31$, $s_j\in\{1,2,4,8\}$ and input $x_j=s_j x'_j$ with integer $|x'_j|\le31$. Let $H=\max_j |s_jw_j|$. Scalar code rounds by quotient and remainder. Packed code locates $14|s_jw_j|$ among the seven odd multiples of $H$ with three comparisons. Equality rounds up at the first two levels, down at the last. A separate cell check requires $2|7s_jw_j-Hc_j|\le H$ and an even code $c_j$ on ties.

The stored reconstructed dot product is $7\hat y=H\sum_j c_j x'_j$. Each scaled residual $|7s_jw_j-Hc_j|$ is at most 124, so $|7y-7\hat y|\le8\cdot124\cdot31=30752$. Its square fits in 30 bits. The sum across groups uses a signed 64-bit accumulator and represents 49 times the squared error.

The sweep uses magnitudes at most 63, $d\ge1$, $1\le A,B\le4096$ and $s=p/r$ with $1\le r\le p\le64$. Multiplying both proxy values by $12\cdot49(pr)^2$ gives

$$
\mathrm{best}=(d^2 A+\max(d,M)^2 B)(pr)^2,\qquad
\mathrm{trial}=\max(Mr,dp)^2(Ar^2+Bp^2).
$$

Both are bounded by $4032^2\cdot33554432<2^{49}$. The packed kernels use signed widening products of 32-bit factors in 64-bit lanes. The verifier independently checks the branch difference and its equality condition.
