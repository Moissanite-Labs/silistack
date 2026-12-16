# Where the error comes from

One row of attention answers a weighted-average question. Which changes of coordinates leave the answer alone? Changing the origin of the scores rescales both sums by the same positive number. Rotating the keys and queries together preserves an inner product. Rounding to an axis-aligned grid generally respects neither symmetry. These distinctions explain the counterexamples below.

## Why keep the maximum?

For a nonempty set of indices $A$, write

$$
m_A=\max_{i\in A}s_i,\qquad
Z_A=\sum_{i\in A} e^{s_i-m_A},\qquad
U_A=\sum_{i\in A} e^{s_i-m_A}v_i .
$$

The answer is $U_A/Z_A$. Subtracting a common scalar keeps every ratio of weights unchanged. Choosing the maximum ensures each weight is at most one and at least one equals one, so $1\le Z_A\le |A|$. The unshifted denominator can overflow even when the answer is inside $[-1,1]$. It can also round to zero.

### Why is the merge independent of tile boundaries?

For disjoint tiles $A,B$, choose $M=\max(m_A,m_B)$. For either $T=Z$ or $T=U$ the merge is

$$
T_{A\cup B}=e^{m_A-M}T_A+e^{m_B-M}T_B.
$$

A term from $A$ has exponent $(s_i-m_A)+(m_A-M)=s_i-M$. Every intermediate origin cancels along the path to the root. Thus every parenthesization gives the same coefficients of each formal exponential at the final maximum. The empty tile is a separate identity state. This is a commutative monoid of scaled sums, with the positive mass representing log-sum-exp by $m+\log Z$. Replacing the signed moment by the normalized answer alone would lose the mass needed to merge it.

`formal` checks the coefficient identity over the rationals before evaluating a single exponential. It does not approximate $e$ by a rational base. Associativity holds in exact arithmetic. Roundoff can make finite-precision traversals differ, and interval endpoints can depend on the tree.

### Why trust the bounds?

For rational $x\le0$, the online path uses a grid with $D=2^{256}$. At zero the answer is one. For $x\le-256$, $e>2$ gives the enclosure $[0,1/D]$. Otherwise halve until $y=x/2^k\in[-1/2,0]$. With $P_n(y)=\sum_{j=0}^n y^j/j!$, decreasing alternating terms give

$$
P_{55}(y)\le e^y\le P_{56}(y).
$$

Both endpoints are positive. Round the lower endpoint down and the upper up to the grid, then square $k$ times, rounding outward at each step. Multiplication of a signed interval by a positive one must use the larger scale for a negative lower endpoint and the smaller scale for a negative upper endpoint. The final quotient takes the appropriate corners of the numerator and positive denominator intervals.

A second construction in [oracle.py](flashkv/oracle.py) uses integer gaps $g=\max s-s_i$. Sum the **positive** series for $e^g$ through degree $n=8g+111$. Every ratio after the first omitted term is at most $g/(n+2)<1$. Therefore

$$
P_n(g)\le e^g\le P_n(g)+
\frac{g^{n+1}}{(n+1)!}\frac{n+2}{n+2-g}.
$$

Reciprocate, round outward on a $2^{-224}$ grid, and evaluate once per distinct score. Gaps at least 224 use $[0,2^{-224}]$. The short rational-input tests independently use a finer reciprocal sum. None of these bounds depends on a library exponential's rounding quality.

For every observed binary32 output $z$, decode its bits as an exact rational. If the reference is $[L,H]$, then $|z-y|\le\max(|z-L|,|z-H|)$. This is an a posteriori certificate for that execution and input. It includes the effects of the system exponential, rounding, and underflow. It does not guarantee those error magnitudes for unseen rows or other math libraries.

### Why can a stable denominator still give a bad answer?

If the mass and moment errors have absolute bounds $\epsilon_Z,\epsilon_U$ with $Z\ge z_0>\epsilon_Z$ and $|y|\le V$, subtraction of the fractions gives

$$
\widehat y-y=\frac{\delta_U-y\,\delta_Z}{Z+\delta_Z},
\qquad
|\widehat y-y|\le
\frac{\epsilon_U+V\epsilon_Z}{z_0-\epsilon_Z}.
$$

Absolute error stays meaningful at cancellation. Relative error in the signed sum can be amplified by $\sum_i w_i |v_i|/|\sum_i w_i v_i|$. On the cancellation row the numerator is $e^{-40}-e^{-128}$ after 8,190 unit-weight terms cancel. The condition number exceeds $1.92\cdot10^{21}$. A rounded serial binary32 calculation returns zero. The exact answer is positive, approximately $5.187\cdot10^{-22}$.

Half precision also loses increments. Beyond 2,048, adding one to 2,048 with nearest-even rounding returns 2,048. In the plateau row, 2,048 positive entries and 4,096 negative entries have the same leading weight. Another 2,048 negative entries have weight $e^{-128}$. The serial shifted half-precision mass stalls and the result is $-1$. The exact answer is $-(1+e^{-128})/(3+e^{-128})$, giving absolute drift greater than $3/5$. Max shifting controls range. It cannot supply missing significand bits.

## Why do position differences and key bias survive rotation?

Start with a nonzero rational pair $(a,b)$ and the unit complex number

$$
r=\frac{a^2-b^2+2abi}{a^2+b^2}.
$$

Its squared norm is one by expansion. Multiplication by $r^t$ gives a real rational rotation $R_t$ for any integer $t$, including negative positions by conjugation. For a fixed frequency in each plane, the map from addition of integers to composition in $SO(2)$ is a homomorphism. Thus $R_m^\top R_n=R_{n-m}$ block by block. A common offset disappears from the score. Changing the frequency between the two operands generally destroys that identity.

Linearity gives $R_t(W_kh_t+b_k)=R_t(W_kh_t)+R_t b_k$. A shared bias can be rotated from its common copy, costing zero **additional cache bits per coordinate**. This still needs a shared parameter, a position, and computation. Adding the unrotated bias after rotation works only when the bias is fixed by that rotation. The identity also gives no license to move a nonlinear quantizer through the sum.

### Why does the quantization order matter?

Within a group of up to 32 coordinates, let $p=\max |x_i|$, $L=2^{b-1}-1$, and $s=p/L$. Round $x_i/s$ to a nearest integer with ties away from zero, and multiply by $s$. A zero group decodes to zero. A valid radius $r_i$ for the coordinate error is zero at zeros and group peaks and $s/2$ elsewhere. Then

$$
\|\widehat x-x\|_2^2\le\sum_i r_i^2,\qquad
|q^\top(\widehat x-x)|\le\sum_i |q_i|r_i,\qquad
\big|\|\widehat x\|_2^2-\|x\|_2^2\big|
\le 2\sum_i |x_i|r_i+\sum_i r_i^2.
$$

The reverse triangle inequality bounds the squared change in norm by the first quantity. For pre-rotation storage apply these bounds to $x$ and $R^\top q$. For post-rotation storage use $Rx$ and $q$. Rotation preserves Euclidean lengths but changes coordinate peaks, group scales and rounding cells.

Take $r=(3+4i)/5$, $q=(1,0)$, and $x=(35,0)$. Pre-rotation storage is exact. The rotated vector $(21,28)$ becomes $(28,28)$ at two bits and $(20,28)$ at four. These give signed dot errors $+7,-1$ and squared key errors $49,1$. Start instead with $(21,-28)$, which rotates onto the first axis. Now post-rotation storage is exact and the pre-rotation dot errors are $21/5,-3/5$. Neither order dominates.

With separate scales for each channel across time, two copies of $(35,0)$ at positions zero and one give a first channel $(35,21)$ after rotation. Its shared peak is 35. The second token's first coordinate rounds to 35 or 20, changing the score by $+14$ or $-1$. This is a different grouping from the packed kernel.

## Why does signed Walsh spreading help, and when does it fail?

For a power-of-two dimension $d$, write $H_{ij}=(-1)^{\operatorname{popcount}(i\ \mathrm{AND}\ j)}$, $D$ diagonal with entries $\pm1$, and $T=HD/\sqrt d$. Distinct rows cancel in pairs under a flip of one differing bit. Hence $H^\top H=dI$ and $T$ is orthogonal. The implementation keeps $HDx$ unnormalized. With both operands transformed, divide inner products and squared-error bounds by $d$. This also works at $d=128$, where the normalization itself is irrational.

Every vector satisfies

$$
\frac{\|x\|_2}{\sqrt d}\le\|x\|_\infty\le\|x\|_2.
$$

The lower bound follows by summing $d$ squared peak bounds, and equality requires equal magnitudes. For a single nonzero coordinate, every output has magnitude $\|x\|_2/\sqrt d$ for every sign choice. This is optimal peak reduction, giving squared ratios $1/64$ and $1/128$. More generally $\|Tx\|_\infty\le\|x\|_1/\sqrt d$. Reducing the peak reduces a uniform upper bound on the rounding radius. The actual error also depends on grid alignment. A single outlier at a group peak was already exactly representable.

### Why randomize?

For any fixed signs take $x=DH e_j$. Then $Tx=\sqrt d\, e_j$. A flat Walsh input can become maximally concentrated. Even an unchanged high peak is possible. At $d=64$ the vector $(9,1,\ldots,1)$ is fixed by $H/8$ with coherence 36. A deterministic basis change has an inverse, so the worst case over all directions remains.

For a fixed nonzero input chosen before independent unbiased signs, define $C(x)=d\|x\|_\infty^2/\|x\|_2^2$. In the $2r$-th power of any unnormalized signed row sum, only even multiplicities survive expectation. Every surviving monomial is nonnegative and is counted at least once by the $(2r-1)!!$ pairings. Each pairing sums to $\|x\|_2^{2r}$. Markov's inequality and a union bound over rows give

$$
\Pr[C(Tx)\ge\tau]\le\min\left(1,\frac{d(2r-1)!!}{\tau^r}\right).
$$

With $r=12$, $d=128$ and $\tau=24$ the bound is $1301375075/1174136684544$. For a finite set of $N$ fixed keys the union bound costs another factor $N$. This is a fixed-input incoherence guarantee. Stronger uniform claims about subspaces or redundant Kashin representations require additional hypotheses.

### Why can a two-bit example reconstruct exactly?

Set $x_0=x_{32}=35$, $x_1=x_{33}=2$, with other coordinates zero. Flip the sign at coordinate 33. In $HDx$ the two 35 terms sum to 70 or cancel according to bit 5 of the row index. The two smaller terms cancel or give $\pm4$ on the complementary rows. Each aligned 32-entry group has constant magnitude, so every coordinate is a reconstruction point. The exact squared error drops from 8 to zero at both precisions. Plain $H$ gives 16 and $81/49$. The sign choice here is constructive. One favorable realization cannot establish an average gain.

The finite alphabet also sets a limit. With fixed scales, $32$ coordinates have only $(2L+1)^{32}$ codewords. A continuum of possible keys cannot be represented exactly. Sign sharing and orthogonality can redistribute distortion, while the scales, the code budget and the input class determine which losses are unavoidable.

## Scope and novelty

**N0** covers the scaled-sum algebra, Taylor bounds, rotation identities, scalar grids, Walsh identities, moment argument and kernel techniques. **N1** describes the local engineering evidence only, including these reproducible failure cases, the reversal of quantization order, and the measured implementation checks. No priority claim is made. The examples use constructed inputs. They do not establish end-to-end quality, average compression error on a deployment, or performance beyond the reported host.
