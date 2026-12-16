# Seven results for an asymmetric two-bit cache

Each row is one token and each column is one channel. All matrix entries,
queries and attention weights in these arguments are rational. We hold the
attention weights fixed when measuring the effect of Value errors. A change
to the Keys can change the weights as well.

The proofs below apply to the stated domains. The [cache certificate](../data/cache.json)
records finite instances, including eight strict reversals. The
[metadata certificate](../data/metadata.json) supplies four more counterexamples
to exactness after rounding. The [reproduction notes](reproducing.md) describe
how each record is checked.

## 1. The sharp pointwise bound

In a non-empty group let $z$ be the minimum, $h$ the maximum and $s=(h-z)/3$.
When $s=0$, use code zero and reconstruct $z$. Otherwise use

$$
c(x)=\min\left(3,\max\left(0,\left\lfloor\frac{x-z}{s}+\frac12\right\rfloor\right)\right),
\qquad Q(x)=z+s\,c(x).
$$

For $x$ in the group interval the normalised coordinate lies in $[0,3]$.
The three decision cuts are $1/2,3/2,5/2$. Each cut belongs to the cell
on its right. Within every cell the distance to its code is at most $1/2$.
Rescaling gives

$$
|Q(x)-x|\le s/2=(h-z)/6.
$$

Both endpoints have integer coordinates, so both are exact. At each
$x=z+(k+1/2)s$ for $k=0,1,2$ the signed error is $+s/2$. A group containing
the two endpoints and that midpoint attains the bound. For exterior inputs
the clamp saturates at the nearer endpoint. The radius guarantee applies
only inside the interval.

## 2. Persistent Key outliers separate the two axes

The construction isolates the persistent large channels observed in
[the empirical cache study, section 3.2](https://arxiv.org/html/2402.02750v1#S3.SS2).
It models one feature of Keys after rotary position encoding. The entries
are synthetic and make no distributional assumption.

For every rational $M\ge12$ take

$$
K(M)=\begin{pmatrix}
M&-M&4&-1\\
M&-M&1&1\\
M&-M&2&-1\\
M&-M&3&-1
\end{pmatrix}.
$$

Down the columns, the first two groups are constant, the third uses the
four points $1,2,3,4$ and the last uses only its endpoints. Hence
$\widehat K_{\rm channel}=K$ exactly.

Each row instead spans $[-M,M]$. Its interior grid points are $\pm M/3$.
Every ordinary entry $x$ has $1\le |x|\le4\le M/3$ and is reconstructed as
$\operatorname{sgn}(x)M/3$. Its error is $M/3-|x|$. The largest error over
the two ordinary channels is $M/3-1$, between $M/4$ and $M/3$. Thus even
with bounded ordinary entries the error grows as $\Theta(M)$. Repeating
the rows preserves the reconstruction statements.

### A strict reversal

For $q=(1,1,1,1)$ the two outliers cancel. The exact and per-channel logits
are $(3,2,1,2)$. The per-token logits are $(0,2M/3,0,0)$. The unique winner
moves from the first token to the second. A common positive scaling of all
logits preserves both rankings.

## 3. A sharp bound for Key logits

For a fixed token $t$, let $s_{K,j}$ be the step of the Key group that
contains entry $(t,j)$. The triangle inequality and result 1 give

$$
|\langle q,\widehat k_t-k_t\rangle|
\le\sum_j |q_j|\,|\widehat k_{tj}-k_{tj}|
\le\frac12\sum_j |q_j|s_{K,j}.
$$

To see equality, choose any $a>0$, set $z=(-a,2,-3/2)$ and $s=(a,2a,5a)$,
and use three tokens with rows $z$, $z+s/2$ and $z+3s$. The middle token
has error $s/2$ in every channel. For $q=(2,1/3,5/7)$ its logit increases
by exactly $131a/42$. Both other logits remain exact.

## 4. A sharp attention bound for per-token Values

For $\alpha_t\ge0$ with $\sum_t\alpha_t=1$, define
$y=\sum_t\alpha_t V_t$. A row grid uses only the entries of the incoming
token. Splitting a row into smaller groups can only decrease the maximum
span used for that row. Result 1 and the triangle inequality yield

$$
\left\|\sum_t\alpha_t(\widehat V_t-V_t)\right\|_\infty
\le \sum_t\alpha_t\|\widehat V_t-V_t\|_\infty
\le \frac16\sum_t\alpha_t\operatorname{span}(V_t).
$$

Transpose the three-token Key example in result 3 to obtain $V$.
Each row has error concentrated at its middle coordinate, always positive.
With $\alpha=(1/6,1/3,1/2)$ the output error is exactly $5a/3$, the
right-hand side. The construction needs no cross-token buffering of Values.

## 5. The row-span guarantee can fail for per-channel Values

Use $V=K(M)^\top$ from result 2. Per-token reconstruction is exact.
The four row spans are $0,0,3,2$. For $\alpha=(1,1,2,1)/5$ the row-span
bound is $4/15$, independent of $M$.

With per-channel Value grids the error matrix is the transpose of the
per-token Key error matrix. Only the last two Value rows contribute.
Each component of the weighted error is bounded by
$(2/5+1/5)(M/3-1)$. At the second coordinate both rows contain $1$ and
both round up to $M/3$, attaining the bound. Hence

$$
\|\widehat y_{\rm channel}-y\|_\infty=(M-3)/5>4/15.
$$

This proves a worst-case separation with strictly positive weights.
Individual inputs can favour either axis or be exact on both.

## 6. Exactness of the residual window

Write $N=T-R$ for the quantised prefix length, where $0\le R\le T$.
Partition the prefix of each Key column into successive groups of at
most $G$ entries. Partition each prefix Value row across channels in
the same way. Copy the last $R$ rows of both arrays unchanged. The
original entries must be representable in the residual format.

For $t\ge N$ with zero-based indexing, both error rows are identically
zero. So is each residual logit error for any query. The Value error sum
in result 4 reduces to $t<N$. A distribution supported on the suffix
gives exact output. A general distribution still includes the prefix
contribution. In particular, copying Keys does not fix a change in the
normalisation of attention caused by other tokens.

The check uses eight tokens and seven channels of small dyadic rationals,
which fit exactly in binary16. It checks all nine suffix lengths with
seven group sizes. The recorded bounds use the actual Key group for
each entry and the largest Value group radius within each token.

## 7. Storage and the compression crossover

Use two binary16 fields per group, one for $z$ and one for $s$, and a
binary16 residual. Count the two arrays, their metadata and any unused
bits in the final byte of a row. Exclude allocation headers and scratch
space. A row of width $d$ uses $P=\lceil d/4\rceil$ packed bytes. Groups
may cross byte boundaries. For $T,d,G\ge1$, the exact byte counts are

$$
B_K=NP+4d\lceil N/G\rceil+2Rd,\qquad
B_V=NP+4N\lceil d/G\rceil+2Rd.
$$

Mean bytes per element across both arrays are $(B_K+B_V)/(2Td)$.
Compression relative to two binary16 arrays is $4Td/(B_K+B_V)$.
If $d$ is a multiple of four and of $G$, even a partial final Key group
is covered by the three-parameter expression

$$
\mathrm{bpe}(G,R,T)
=\frac{N/4+2R+2\lceil N/G\rceil+2N/G}{T}.
$$

If $G$ also divides $N$, put $r=R/T$ and $b_0=2+32/G$. The aligned cost
in bits is

$$
8\,\mathrm{bpe}=(1-r)b_0+16r,\qquad
C=\frac{16}{b_0+(16-b_0)r}.
$$

For $G\ge3$, $b_0$ is the lowest aligned bit cost and $16/b_0$ the
compression ceiling. A non-empty residual strictly reduces compression.
At $G=1,2$ the metadata alone costs at least 16 bits per quantised
element. In the aligned layout compression exceeds unity exactly when
$G\ge3$ and $R<T$. A short final group or a partly used byte can only
increase the cost.

Fourfold compression requires $(14G-32)R\le(2G-32)T$ in the aligned
case. Below $G=16$ it is impossible. At $G=16$ it requires an empty
residual. At $G=32$ the crossover is $r=1/13$. For $T=1664$ and $d=512$,
the exact costs at $R=0,128,256$ are $3,4,5$ bits. The 95 storage records
include these cases and all 63 window layouts.

The byte budget assumes rounded metadata. Results 1–6 use the exact grid.
[Storage drift](metadata.md) shows why an implementation using binary16
or binary32 metadata needs a separate error analysis.
