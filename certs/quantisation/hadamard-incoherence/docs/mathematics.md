# What the certificates prove

## Matrices and normalization

All transforms use integer entries. For a sign matrix $H$ of order $n$, the verifier checks every entry of $H^\top H=nI$. The Python implementation counts disagreeing signs in packed columns. The C implementation sums products. For any two integer vectors and any diagonal sign matrix $D$,

$$
(HDx)^\top(HDy)=x^\top D H^\top H D y=n x^\top y.
$$

This follows from the matrix equality for every pair, including untested inputs. The serialized pairs also exercise the implementations. A normalized rotation is $HD/\sqrt n$. The code eliminates square roots by working with energies, fourth powers and inner products.

### Sylvester

In natural binary order $H_{ij}=(-1)^{\operatorname{popcount}(i\mathbin{\&}j)}$. Adding a high bit gives the block recurrence

$$
H_{2m}=\begin{pmatrix}H_m&H_m\\H_m&-H_m\end{pmatrix}.
$$

Thus a stage on disjoint index pairs differing in bit $r$ applies $(a,b)\mapsto(a+b,a-b)$. Each bit contributes its sign to the final entry independently. Applying every bit once realizes the matrix in $n\log_2 n$ additions and subtractions. Both checkers transform every coordinate vector through order 256. These columns identify the whole linear map. Pre-multiplying the input by $D$ negates exactly the selected columns.

### Symmetric Paley convention

Use $q=11,19,27$ and $n=q+1$. Row and column zero are all positive. Label the remaining indices by the field. For the quadratic character $\chi$ extended by $\chi(0)=0$, set

$$
H_{a+1,b+1}=\chi(a+b)-[a+b=0].
$$

Here $a+1,b+1$ denote offsets into the array. The field addition inside the formula uses polynomial coordinates for $q=27$. Encode $x+yt+zt^2$ by $x+3y+9z$ over $\mathbb F_3$. The cubic $t^3-t-1$ has no root in $\mathbb F_3$, hence is irreducible. Reduce products using $t^3=t+1$.

Every core row sums to $-1$. For distinct $a,c$, the sum of $\chi(a+b)\chi(c+b)$ over $b$ is $-1$. Indeed, dropping $b=-c$, the ratio $(a+b)/(c+b)$ visits every field element except 1 once, and multiplying by the nonzero square $(c+b)^2$ preserves the character. The corrections at the two zeros cancel because $\chi(-1)=-1$ for these fields. The border contributes 1, giving inner product zero. Every row has squared norm $n$. The use of the sum makes the matrix symmetric, so $H^2=nI$ holds for all base matrices here.

### Tensor products

In row-major order, $(A\otimes B)_{ik+r,jk+s}=A_{ij}B_{rs}$ for $A$ of order $p$ and $B$ of order $k$. Each column inner product factors into two sums,

$$
[(A\otimes B)^\top(A\otimes B)]_{ik+r,jk+s}
=(A^\top A)_{ij}(B^\top B)_{rs}
=pk[i=j][r=s].
$$

Checking both factor Grams therefore certifies every entry of the larger Gram. The action is tested separately against the opposite order of dense summation in Python and explicit tensor entries in C. The 1536 kernel applies twelve 128-point transforms and mixes each of the 128 columns with $H_{12}$.

## Concentration and its reversal

Write $S=\sum_i x_i^2$, $T=\sum_i x_i^4$ and $M=\max_i |x_i|$. For $S>0$ define

$$
\mu=\frac{nM^2}{S},\qquad \kappa=\frac{nT}{S^2}.
$$

Cauchy–Schwarz gives $S^2\le nT$. Also $T\le M^2 S$ and $M^2\le S$, so $1\le\kappa\le\mu\le n$. These are uncentered shape measures. Both are invariant under any nonzero common scale. A single spike has both measures equal to $n$ and transforms to a flat sign column with both equal to 1. Conversely $h_j=He_j$ is flat and $Hh_j=n e_j$ by symmetry. This is constructive interference at one output. At order 256, column 129 goes from $\kappa=1$ to 256. With the seed-42 signs its output has $\mu=529/64$ and $\kappa=11407/4096$.

## Full sign average

Fix any nonzero $x\in\mathbb Q^n$ and any real Hadamard sign matrix. Independent uniform signs $d_i$ make a monomial vanish in expectation whenever it has an odd exponent of some $d_i$. In a given row the only surviving terms are four equal indices and two equal pairs. There are six orders of a pair of pairs. The matrix signs disappear at even powers. Consequently

$$
\mathbb E\left[\left(\sum_i H_{ri}d_i x_i\right)^4\right]
=T+6\sum_{i<j}x_i^2x_j^2=3S^2-2T.
$$

Sum over rows. The output energy is exactly $nS$ for every sign pattern, so the denominator can be taken outside the expectation,

$$
\mathbb E\|HDx\|_4^4=n(3S^2-2T),\qquad
\mathbb E\,\kappa(HDx)=3-\frac{2\kappa(x)}{n}\in[1,3-2/n].
$$

A spike attains the lower endpoint. Any constant-magnitude input attains the upper endpoint. Thus some pattern always yields kurtosis below 3. Individual patterns can do much worse. The deterministic seeds in the corpus illustrate particular outcomes. The proof uses the uniform distribution over the whole cube.

For each tested order 4, 8, 12 and 16, a Walsh transform of the sign histogram counts $\sum_D\prod_{i\in U}d_i$ for every subset $U$. The verifiers check cancellation for all nonempty subsets and the coefficients of the surviving polynomial. C also counts the ordered quartic tuples for each row. This tests the identity as a polynomial in the inputs. Separately, Python enumerates masks in Gray order and C forms fresh dense products in binary order for three vectors per size. This gives 69,904 masks and 209,712 vector–mask evaluations per implementation.

## Round-to-nearest error

Use $L=2^{b-1}-1$ for $b\ge2$. The symmetric grid has $2L+1$ levels including zero, leaving one bit pattern unused. For $M>0$ round $L v_i/M$ to the nearest integer $c_i$ with half steps away from zero. Reconstruct $Q(v)_i=M c_i/L$. Zero rows reconstruct as zero. Each error has magnitude at most $M/(2L)$. Summing and averaging give separate ceilings,

$$
\mathrm{SSE}(v)\le\frac{nM^2}{4L^2},\qquad
\mathrm{MSE}(v)\le\frac{M^2}{4L^2}=\frac{\mu(v)\|v\|_2^2}{4nL^2}.
$$

With $y=HDw$, homogeneity of the grid gives the normalized post-rotation MSE as $\|Q(y)-y\|^2_2/n^2$. This is also the per-coordinate error after applying the inverse to the quantized vector. Using $\|Q(y)-y\|_2^2/n$ would compare different units. The ratio of the two MSE **ceilings** equals the coherence ratio. Actual MSE depends on the grid. A spike can have zero quantization error on both sides of its rotation.

For $z=HDx$ the signed dot error is

$$
E=\frac{Q(y)^\top z}{n}-w^\top x=\frac{(Q(y)-y)^\top z}{n},\qquad
E^2\le n\,\mathrm{MSE}_{\rm post}\|x\|_2^2 .
$$

The direct dot is recovered exactly before quantization. The records give the original dot and the signed error for every quantized row. The quantizer acts on the weights only.

## Why the examples work

The product proxy multiplies integer factors coordinatewise, giving $(240,16,\ldots,16,10,0,\ldots,0)$ with fifteen 16s. At seed 3513 the first sign is negative and signs 1 through 15 are the Walsh character indexed by 13. Up to signs and a frequency shift, this yields the same three output magnitudes as the subgroup construction below. The example models the concentration of a gated product. It does not evaluate the SiLU nonlinearity.

For a matrix row, after applying its designated diagonal and undoing an index XOR, the input is $mA e_0-A\mathbf 1_{[0,m)}+B e_m$, with $m$ a power of two. The indicator transforms to $m$ on the $n/m$ frequencies whose low bits vanish and zero elsewhere. The $e_m$ term adds or subtracts $B$ equally often on the remaining frequencies. The output magnitudes are $B$ on $n/m$ entries, and $mA\pm B$ on $(n-n/m)/2$ entries each. Translation by XOR changes only signs. C checks the resulting error counts against its integer quantizer. This construction deliberately aligns the examples with selected signs. No distributional guarantee for MSE follows from the fourth-moment theorem.
