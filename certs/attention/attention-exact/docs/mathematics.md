# Identities and scope

## What is exact in the online calculation?

Suppose each token has score $s_i$, positive weight $w_i$ and value vector $v_i$.
Use a consistent weight at equal scores and a nondecreasing score-to-weight table.
Write $a(m)$ for the weight of a token at a block's maximum score $m$.
For nonempty block $A$ define the state

$$
m_A=\max_{i\in A}s_i,\qquad
\ell_A=\sum_{i\in A}w_i/a(m_A),\qquad
u_A=\sum_{i\in A} w_i v_i/a(m_A).
$$

The third entry is a numerator. The normalized output is $u_A/\ell_A$.
Implement the empty state as a separate identity, skipping a merge operand
when its block is empty. Wire records and explicit partition parts are nonempty.

To merge $A,B$, take $m=\max(m_A,m_B)$ and scale each pair $(\ell,u)$
by $a(m_A)/a(m)$ or $a(m_B)/a(m)$ before adding. The factors belong to
$(0,1]$. Multiplication by the new $a(m)$ recovers the two ordinary sums
$\sum w_i$ and $\sum w_i v_i$. Therefore the merged state is exactly the
state of the union, with token multiplicities preserved. This proves the
Milakov–Gimelshein / FlashAttention reduction is associative for any binary
tree on any partition. The finite tests compare complete states, including
the maximum and mass. Equality of outputs alone could hide a common scale error.

The verifiers distinguish three interpretations.

* **Rational weights.** An A record supplies $w_i=2^{k_i}r_i$. The theorem
  applies directly. Translating a table's score labels and scaling all
  weights by a common positive factor preserves every ratio. The test uses
  $7/3$ as a nontrivial scale. An arbitrary rational table carries no claim
  that $w_i=e^{s_i}$.
* **True exponentials.** Here $a(m)=e^m$. A rescale is multiplication by
  $e^{-(m-m_A)}$. The Python verifier groups equal gaps $g$ as formal terms
  $e^{-g}(c_g,z_g)$, where $c_g$ counts tokens and $z_g$ sums their values.
  A merge adds $m-m_A$ to each gap. C checks the same equality per token
  before grouping. This proof uses the addition law of exponentials. It
  requires neither evaluation of $e$ nor an assumption about independence
  of the terms. In particular $(m+c)-(s_i+c)=m-s_i$ proves shift invariance.
* **Rational enclosures.** T records bound each true exponential after the
  common max shift. The two vectors of endpoint weights each define their
  own exact rational table. Compute the endpoints once per visible row.
  Re-evaluating a truncated polynomial after every merge would generally
  destroy the multiplication law. The formal proof justifies the true
  exponential identity independently of the endpoint calculations.

Each A and T row includes a causal cutoff $i$. Both the reference and the
tiled calculation take their maxima over $j\le i$. Future tokens have
coefficient zero in both sums. Altering any or all such keys, logits and
values therefore has zero residual for a fixed query and fixed visible
tokens. Both implementations explicitly change the entire future suffix.

### Enclosing the output

For $0\le g\le1$ the alternating series terms decrease in magnitude to zero.
For $S_k(g)=\sum_{j=0}^k(-g)^j/j!$ this gives

$$
0<S_7(g)\le e^{-g}\le S_8(g)\le1.
$$

Both bounds decrease with $g$ since $S_k'=-S_{k-1}$ and the relevant lower
orders are positive. Python sums terms and C uses Horner evaluation. For
larger rational gaps the Python API writes $g=k+r$ with integer $k$ and
$0\le r<1$, then multiplies bounds for $e^{-1}$ raised to $k$ by bounds for
$e^{-r}$. Rational bit lengths can grow linearly with $k$.

Let the resulting weight intervals be $[L_i,H_i]$. The mass lies in
$[\sum L_i,\sum H_i]$, strictly above zero. For coordinate $j$, sum the
smaller and the larger of $L_i v_{ij},H_i v_{ij}$ separately. Divide the
resulting numerator interval by the mass interval using the extreme
corners. This includes signed values. It can overestimate the range because
the numerator and denominator use the same weights.

### Extreme logits

Since $1/4<S_7(1)\le e^{-1}\le S_8(1)<1/2$, an integer gap $g\ge0$
has a compact enclosure $[2^{-2g},2^{-g}]$. X records store the binary
exponents and the exact formal terms. In particular the weight at gap
20,000 is positive. The maximum contributes exactly one, so the shifted
mass lies in $[1,N]$. By comparison $e^{10000}>2^{10000}$ exceeds every
finite binary64 number, which is below $2^{1024}$. A binary64 evaluation
of the shifted tail can still round to zero since $2^{-20000}<2^{-1075}$.
The no-underflow claim concerns the exact representations here.

## Rotary blocks and attention heads

For $t=a/b$ set $D=a^2+b^2$, $x=b^2-a^2$, $y=2ab$ and $z=(x+iy)/D$.
The equality $x^2+y^2=D^2$ implies $|z|=1$. Multiplication by $z^n$
corresponds to the matrix with first column $(c_n,s_n)$ and second
column $(-s_n,c_n)$. Thus its determinant is one and its transpose
represents the inverse. Both components after clearing $D^n$ obey

$$
f_{j+2}=2x f_{j+1}-D^2 f_j.
$$

The initial pairs are $(1,x)$ and $(0,y)$. This gives $T_n(x/D)$
and $(y/D) U_{n-1}(x/D)$ after division by $D^n$, with sine zero at
$n=0$. The quarter-turn $t=1$ is cyclotomic. General rational circle
points need not be roots of unity.

Python checks the recurrence against complex multiplication at each step.
C powers both a rotation matrix and the companion matrix by squaring.
For the longer rotations, C proves that integer residuals vanish via
the Chinese remainder theorem. For $M=\max(m,n)$ and $D\le25$, cleared
matrix entries are bounded by $(2D)^j$ and the cleared Chebyshev
components by $(3D)^j$. Residuals in the recurrence comparison are linear
in the latter. Matrix and vector identities use products of total degree
at most $2M$, including the scale $D^{m+n-|n-m|}$ on the relative side.
The fixed vectors, sums and differences cost less than $2^{64}$.
Every residual has magnitude below $2^{12M+64}$.
C tests distinct odd primes above $2^{30}$, verifying primality by trial
division. At $M=8192$ it uses 3,279 primes. Their product exceeds the
bound, so divisibility forces equality over the integers. The smaller
serialized residues serve as check values only.

Now $R_m^\top R_n=R_{n-m}$ implies
$\langle R_mq,R_nk\rangle=\langle q,R_{n-m}k\rangle$.
Linearity gives $R_t(Wh+b)=R_tWh+R_tb$. Adding the bias after rotation
without rotating it leaves a discrepancy $R_tb-b$. An additive error
$\delta$ in $b$ produces $R_t\delta$ with exactly the same squared norm.
Keeping the bias exact separately removes this source of error. It can add
zero bits per cached weight when the bias is shared across positions. The
shared bias still needs storage and rotation. These identities say nothing
about model quality or other quantization errors.

A grouped-query head and its expanded copy use the same key and value rows,
so they agree on scores, mass and output. For any rational orthogonal $U$,
$(QU)(KU)^\top=QK^\top$. Transforming values too yields $P(VU)=(PV)U$,
and multiplication by $U^\top$ recovers the original result. The corpus
uses rotations and reflections. The Python API also accepts general square
orthogonal matrices.

## Eviction and sinks

Let $o=\sum_i p_i v_i$ and let $E$ have mass $\epsilon<1$. Subtract $o$
from the retained weighted sum divided by $1-\epsilon$ to obtain

$$
o_S-o=\frac{1}{1-\epsilon}\sum_{i\in E}p_i(o-v_i).
$$

For either the infinity norm or the Euclidean norm, write $D_V$ for the
diameter and $r_E=\max_{i\in E}\|o-v_i\|$, taking the empty radius as zero.
The triangle inequality and convexity yield

$$
\|o_S-o\|\le \frac{\epsilon}{1-\epsilon}r_E
\le \frac{\epsilon}{1-\epsilon}D_V.
$$

A sharper diameter bound follows by writing $o=(1-\epsilon)o_S+\epsilon o_E$
when $\epsilon>0$. The distance between the two conditional means is
at most $D_V$, since their difference is a convex combination of pairwise
differences. Consequently $\|o_S-o\|\le\epsilon D_V$. At zero evicted mass
the output is unchanged. All Euclidean comparisons use squared norms and
squared scale factors.

The sharp witness retains the cluster $(4,-5)/7$ with mass $4/11$ and
evicts $(-2,3)/7$ with mass $7/11$. The radius bound and the sharper
diameter bound both attain equality, with infinity error $8/11$ and
squared Euclidean error $100/121$. The looser diameter expression exceeds
the actual error whenever $\epsilon D_V>0$, by the sharper bound.

A zero-valued sink with weight $w_0$ and semantic mass $Z>0$ changes
the output to $Z/(Z+w_0)$ times the semantic mean. With sink weight one
and four semantic weights $2^{-6}$, the denominator rises from $1/16$
to $17/16$. Each semantic key still receives conditional probability $1/4$.
Repeating this row gives a rank-one attention matrix even with the sink.
The sink attenuates the common mean and provides a denominator floor in
this scale. It cannot guarantee higher rank.

For $p_0=19/20$ and sole semantic value $(3,-4)$, the full output is
$(3/20,-1/5)$. Evicting the sink multiplies the output by 20. The
**difference** equals 19 times the original output, with infinity norm
$19/5$ and squared Euclidean norm $361/16$.
