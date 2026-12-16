# What centring removes

## One block

Write $u$ for the all-ones vector in dimension $n\ge 2$ and let
$P=I-uu^\top/n$. The identities $P^2=P=P^\top$ and $Pu=0$ make $P$ the
orthogonal projection onto the zero-mean hyperplane. For each non-zero
denominator define

$$
L(x)=\frac{\sqrt n\,Px}{\lVert Px\rVert},\qquad
R(x)=\frac{\sqrt n\,x}{\lVert x\rVert}.
$$

The first expression covers LayerNorm and each centred block in GroupNorm
or training BatchNorm. The second is RMSNorm. If $a>0$, then
$P(ax+bu)=aPx$. The same positive factor cancels in the denominator, so
$L(ax+bu)=L(x)$ and $R(ax)=R(x)$. A negative scale reverses the output.
Further, $u^\top L(x)=0$ and $\lVert L(x)\rVert^2=n$, hence the population
variance is one and $L(L(x))=L(x)$. Both maps have squared output norm $n$.

Put $S=\sum_i x_i$, $E=\sum_i x_i^2$, $r_i=nx_i-S$ and $D=nE-S^2$.
Expansion gives

$$
D=\sum_{i<j}(x_i-x_j)^2=n\sum_i(x_i-\bar x)^2,\qquad
\sum_i r_i^2=nD.
$$

Thus $L_i(x)^2=r_i^2/D$ with the sign of $r_i$, and
$R_i(x)^2=nx_i^2/E$ with the sign of $x_i$. These pairs of signs and
rational squares determine the vectors even where the roots are
irrational. For the explicit vector identities the generator chooses
positive rational square variances or mean squares and checks each root
by squaring it. The verifier checks the signs and cross products.

## Which orthogonal maps commute?

For any orthogonal $Q$, $Q^\top Q=I$ preserves $x^\top x$, so
$R(Qx)=QR(x)$. In particular every rational orthogonal change of basis
can pass through the statistical part of RMSNorm. A subsequent linear
map $W$ can absorb the change since $(WQ^\top)R(Qx)=WR(x)$.

For LayerNorm the corresponding identity holds for every input on which
both sides exist **if and only if** $Qu=\pm u$. Either sign gives
$QPQ^\top=P$, hence $PQ=QP$. Orthogonality then preserves the length of
the projected vector.

Conversely, suppose the identity holds throughout that common domain.
For each standard basis vector $e_j$, take $x=e_j$ or $x=e_j+u$ so that
$Qx$ is non-constant. Such a choice exists because the two candidates
are linearly independent and $Q$ is invertible. Both choices satisfy
$Px=Pe_j$. Since $L(Qx)$ is centred, $u^\top QPe_j=0$ for every $j$.
Consequently $PQ^\top u=0$, forcing $Q^\top u$ to be parallel to $u$.
Preservation of length leaves just the two signs. This argument uses
rational test inputs and allows individual vectors to commute by accident.

### A rotation that separates the maps

In four dimensions take $v=(7,1,-7,-1)^\top/5$ and $x=3u+4v$. Here
$u^\top v=0$ and both squared lengths are four. The rational matrix

$$
Q=\frac1{125}
\begin{pmatrix}
88&14&82&31\\
-46&112&31&-2\\
-58&-49&88&-46\\
-49&-22&14&112
\end{pmatrix}
$$

sends $u$ to $(3u+4v)/5$ and $v$ to $(-4u+3v)/5$, fixing the orthogonal
complement of their plane. Its determinant is one. The verifier also
computes the determinant and row inner products from the entries.
Now $Qx=(-7u+24v)/5$, so

$$
L(Qx)=v,\qquad QL(x)=(-4u+3v)/5.
$$

The right side has mean $-4/5$. In contrast, $R(x)=x/5$ and
$R(Qx)=Qx/5$. Adding $9u/2$ changes the root mean square from $5$ to
$17/2$ and changes the coefficient of $v$ in the output from $4/5$ to
$8/17$. RMSNorm therefore lacks constant-shift invariance.

## Partitions of a tensor

Take an array of $B$ samples, $C$ channels and $S_p$ sites per channel.
LayerNorm here reduces all channels and sites of one sample. GroupNorm
partitions the channels into $G$ equal contiguous sets, where $G$ divides
$C$, and centres the sites in each set together. Each group can have
its own positive scale and constant shift by the one-block argument.
No statistic of a group uses another sample. Arbitrary changes to those
samples therefore leave every defined output of the fixed sample intact.

One group gives exactly LayerNorm. One group per channel gives exactly
InstanceNorm. For necessity as identities of maps, start each channel
with the same non-constant zero-mean site vector. For $G>1$, shifting a
single group leaves GroupNorm unchanged but gives different group means
after LayerNorm. For $G<C$, shifting a single channel leaves InstanceNorm
unchanged but gives different channel means within its group after
GroupNorm. The latter comparison requires at least two sites for
InstanceNorm to be defined. Particular inputs can coincide across
partitions. With just one site the first separation still follows by
using a non-constant vector within each group whenever its width permits.

The sample $(19,11,13,5,-5,-13,-11,-19)$ has four channels with two
sites each. The standard deviations are $13,5,4$ for $G=1,2,4$
respectively. Exchanging the second and sixth entries and the third and
seventh entries is an orthogonal permutation. For $G=2$ it changes both
group means from $12,-12$ to zero. The first coordinate stays in place
but its output changes from $7/5$ to $19/13$, so this permutation cannot
commute with GroupNorm.

## Batch statistics

Training BatchNorm reduces each channel over samples and sites. The
one-block formula gives invariance to a positive scale and a translation
shared by that channel. It also explains the special case of **two
scalar observations**. Write the pair as $(m+t,m-t)$, where
$t=(x_1-x_2)/2>0$. Its population variance is $t^2$. Division by $t$
leaves $(1,-1)$ for every positive gap. Reversing the order reverses the
signs. This conclusion requires two values in the reduction, so a spatial
channel with several sites per sample need not collapse at batch size two.

* In $(3,1)$ and $(3,5)$ the same first observation yields $+1$ and $-1$.
* The rotation with rows $(3,-4)/5$ and $(4,3)/5$ sends $(7,3)$ to
  $(9,37)/5$. Normalising after rotation gives $(-1,1)$, whereas rotating
  the normalised pair gives $(7,1)/5$.
* The historical batch $(15,7,13,9,11)$ has mean $11$ and sample variance
  $10$. Initialise the running statistics with these values. The current
  pair $(7,3)$ has mean $5$, population variance $4$ and sample variance
  $8$. An exponential moving average with equal weights on the old and
  current means and sample variances gives running mean $8$ and variance
  $9$. Using these updated values for evaluation yields $(-1/3,-5/3)$.
  The first pre-activation was $+1$ in training. This example specifies one
  update convention and uses identity gain and zero bias.

### The denominator in expectation

Let $X_1,\ldots,X_B$ be independent draws with replacement from a finite
uniform population of variance $\sigma^2$, with $B\ge2$. Each of the
$B(B-1)/2$ unordered pairs has expected squared difference $2\sigma^2$ by
independence. Applying the pairwise identity to this batch gives

$$
\mathbb E\left[\sum_i(X_i-\bar X)^2\right]=(B-1)\sigma^2.
$$

Division by $B-1$ recovers $\sigma^2$ in expectation. Division by $B$
gives $(B-1)\sigma^2/B$, a 50% underestimate for $B=2$ when the variance
is positive. The generator evaluates all 145 ordered batches of sizes
two, three and four from the populations $\{-2,1,4\}$ and
$\{1/2,3/2\}$. The expectation includes constant draws, whose variance
is zero even though zero-stabiliser normalisation is undefined.

## Cancellation and Welford’s recurrence

When observation $x$ arrives at step $k$, let $\delta=x-m$ for the
previous mean $m$. The next mean is $m'=m+\delta/k$. The old centred
residuals sum to zero, so recentering them adds $(k-1)(\delta/k)^2$
to their squared sum. The new observation contributes
$(\delta-\delta/k)^2$. Together these add $\delta(x-m')$. Starting with
zero mean and zero squared sum, Welford’s recurrence therefore recovers
the centred sum of squares at every prefix in exact arithmetic.

For $x=c+(1,3,2,3)$ the scaled residuals are $(-5,3,-1,3)$, giving
$44/4^3=11/16$. The successive centred sums of squares are
$0,2,2,11/4$. All intermediate values of the centred two-pass and Welford
calculations in these two examples are exactly representable in the
respective formats. The verifier checks this by factoring out powers of
two and counting significant bits. The recurrence alone gives no such
guarantee for arbitrary rounded data.

The naïve calculation instead sums the inputs and their separately
rounded squares from left to right. Each division, multiplication,
addition and final subtraction rounds to nearest with ties to even.
The encoder divides by the spacing of representable numbers in each
exponent interval, using exact quotients and remainders. The checker
independently decodes the two adjacent words. The exact operand result
must lie between their midpoints with the proposed value, with endpoints
included only for an even low bit. All words and neighbours in these
traces are finite and normal. For $c=100$ in binary16 and $c=10000$ in
binary32 the rounded square of the mean exceeds the rounded mean of
squares by eight. Neither negative result relies on overflow.

## Integer verification bounds

The native evidence stores $S$, $E$, $(n-1)D$ and $\sum_i r_i^2=nD$.
The last two have the common denominator $n^2(n-1)$ for population and
corrected variance. Comparing their difference with $D$ checks the
Bessel ratio without a large cross product. Equality of aggregate
statistics cannot distinguish permutations. The kernels also check the
transformed sum and the signed direction coordinate by coordinate,
using raw coordinates for RMSNorm.

For $n\le 2^{10}$ and $|x_i|<2^{15}$, $|S|<2^{25}$ and
$|r_i|<2^{26}$. Multiplying a direction by a gain at most four fits a
signed 32-bit lane. Widening before squaring gives $E<2^{40}$,
$0\le D\le nE<2^{50}$ and $nD<2^{60}$. The kernels verify the direction
before multiplying the centred sum by the squared gain. At that point
the product equals the bounded image sum. Both vector widths widen
even and odd lanes separately and process any remaining coordinates
with scalar arithmetic.
