# Certificate equations

Each line of [the corpus](data/certificates.jsonl) is one JSON object. The
`kind` selects a verifier in [src/corpus.py](src/corpus.py). Rationals are
canonical strings such as `"-1/3"` or `"0"`, at most 1,024 characters each.
Indices, integer codes and dimensions use JSON integers. The reader rejects
duplicate keys, unknown fields, decimal numbers and nonfinite tokens.
Each verifier checks the supplied design and answers. Use the manifest to
identify the specific examples in this release.

## Ordered Hessian updates

Here the samples are **rows** of $X$. For one weight vector $w$, form
$H=X^T X+\lambda I$ with $\lambda\geq0$. The `order` permutation $P$
puts the first pivot first. A positive record supplies

$$
PHP^T = L\operatorname{diag}(d)L^T = B D B^T, \qquad H H^{-1} = I .
$$

$L$ is unit lower triangular, $d_i>0$, and `blocks` partitions the ordered
coordinates into contiguous groups. $B$ is lower triangular with identity
diagonal blocks and $D$ is block diagonal. If $T$ keeps just the diagonal
blocks of $L$, the producer solves $BT=L$ and sets
$D=T\operatorname{diag}(d)T^T$. The Cholesky factor is represented exactly
by $L\operatorname{diag}(\sqrt d)$, so irrational square roots never enter
the rational calculations. The verifier multiplies both factorizations out.

At step $q$, let $A$ contain the remaining columns in pivot order,
$G=(H_{A,A})^{-1}$, $u=G e_1$ and $a=w_q-Q(w_q)$ **after** previous
feedback. The nearest grid index breaks ties toward even. The producer uses

$$
\delta_A=-a u/u_1, \qquad
G_{\mathrm{next}}=G_{2:,2:}-u_{2:}u_{2:}^T/u_1 .
$$

Earlier coordinates stay fixed. The second expression follows from block
inversion. Keeping the original inverse throughout would give the wrong
denominators. The verifier instead checks $H_{A,A}u=e_1$,
$\delta_q=-a$ and $H_{A,A}\delta_A=-a e_1/u_1$. These imply that each
future update is $H$-orthogonal to this one, since it vanishes at all pivots
so far. Thus, with $\Delta w=\sum_q\delta^{(q)}$,

$$
\Delta w^T H\Delta w=\sum_q a_q^2 / u^{(q)}_1 .
$$

The verifier evaluates both sides. Losses add across output rows. The
undamped obstruction consists of a nonzero vector in the kernel of $H$.
Every exact Gram is positive semidefinite, since $v^T X^T Xv=\|Xv\|^2$.

### Binary64 contrasts

The optional trace accumulates the Gram one sample at a time, adds damping
and factors each active principal submatrix using unpivoted Cholesky. It
records the residuals before square roots and converts finite outputs to
rational strings. This diagnostic replays the same operation order. The
rational proof uses no trace values.

Let $M=2^{27}$. All three examples start from $(1/4,5/4)$ in natural
column order with unit spacing.

| Rows of X | Damping | Exact result | Binary64 result |
|---|---:|---|---|
| (2M, 2M), (1, −1), 14 zero rows | 1 | Second pivot 144115188075855873/24019198012642646 | Second pivot 0 |
| (M, M), (0, 2) | 1 | Output (0, 1) | Positive pivots, output (0, 2) |
| (M, M+1), (1, 1) | 0 | Determinant 1 | Rounded determinant −18014398509481984 |

In the second example the exact second input is $3/2-5/(4(M^2+5))$.
Binary64 reaches the tie. In the third example $(M+1,-M)$ has strictly
negative energy under the rounded Gram. Finite precision also affects the
Cholesky arithmetic, which reports a zero residual in this example.

## Diagonal calibration

Here the activation directions are **columns** of $X$. For $S=\operatorname{diag}(s)$
with $s_j>0$, each term $W_{ij} s_j X_{jt}/s_j$ equals $W_{ij}X_{jt}$.
The verifier evaluates both products. The default scales divide each
channel's absolute sum by the smallest positive sum, assigning 1 to empty
channels. A fixed rational vector is also supported.

For grid step $h$ and integer limit $K$, clamp $s_j W_{ij}$ to
$[-Kh,Kh]$ to obtain $b$, then round $b/h$ to the nearest index $z$
with ties to even. In original weight units the signed errors are
$b/s_j-W_{ij}$ and $(hz-b)/s_j$. The verifier checks the clipping face,
grid membership and half-step inequalities independently. It evaluates the
squared error for every output and direction, including cross terms.

Choose a column uniformly and multiply it independently by $R=2^k$ with
probability $7/8^{k+1}$ for $k\geq0$. This has $E[R^2]=7/4$ and infinite
fourth moment. All squared errors scale by $R^2$, so componentwise dominance
with one strict improvement extends to the entire support. Expected total
squared error is $7\,\mathrm{SSE}/(4t)$ for $t$ directions.

| Record | Scales | Uniform SSE | Scaled SSE | Componentwise result |
|---|---|---:|---:|---|
| 1 | 5/2, 1 | 5657/100 | 1/4 | Scaled wins |
| 2 | 4/3, 1 | 6016/5 | 128/5 | Scaled wins at the lower bound |
| 3 | 5/2, 1 | 0 | 1584/25 | Uniform wins |
| 4 | 5/2, 1 | 160/49 | 160/49 | Equal |
| 5 | 5/2, 1 | 128/5 | 32/25 | Tradeoff |
| 6 | 2, 2/3 | 1/8 | 29/8 | Uniform wins |

In record 2 the activation rows $u=(16,16)$ and $v=(16,8)$ have squared
cosine $9/10$, invariant under positive rescaling. Write the two weight
error columns as $a,b$. Even optimizing $b$ freely leaves

$$
\|a u + b v\|_F^2 \geq
\|a\|^2\left(\|u\|^2-(u v^T)^2/\|v\|^2\right).
$$

The first weight column $(1,2)^T$ must be represented by one shared
amplitude times a ternary vector. Minimizing over the nine possible
directions and all real amplitudes gives squared error at least $1/2$.
The residual activation energy is $256/5$. Their product $128/5$ is
attained, proving a positive floor for **every** positive diagonal gauge
under this grid. The bound depends on the shared amplitude constraint.

## Lattice and spherical projection

$D_4$ consists of integer vectors with even sum. $E_8$ is the union of
$D_8$ and its translate by $(1/2,\ldots,1/2)$. For integer scale $k>0$ the
producer rounds $x/k$ in each allowed coset and repairs odd parity on a
coordinate with largest absolute rounding residual. It stores `code2` $=2c$.

The verifier tests membership and computes, for every root $r$,

$$
\|x-k(c+r)\|^2-\|x-kc\|^2=2k^2-2k(x-kc)\cdot r .
$$

Roots are the signed pairs $\pm e_i\pm e_j$ and, in eight dimensions,
the 128 half-sign vectors with an even number of minus signs. The minimum
gap must be nonnegative. `ties` counts adjacent roots with zero gap.

These inequalities suffice globally. Write $e=x/k-c$. For roots,
$2e\cdot r\leq\|r\|^2=2$. In any nonzero nonroot displacement $v$, the
two largest coordinate magnitudes sum to at least 2. For integers this
follows from parity, and a nonminimal half-vector has a magnitude at least
$3/2$. Choose a signed pair $r$ with $v\cdot r\geq2$. Then
$\|v-r\|^2\leq\|v\|^2-2$. Induction on squared norm gives
$2e\cdot v\leq2+\|v-r\|^2\leq\|v\|^2$.

The independent C verifier optimizes over each coordinate's residue modulo
four in doubled units. Two prefix costs track even and odd parity. Only the
final even state is feasible. The native bounds are 10,000 in magnitude for
the common-denominator numerators, denominator, scale and doubled code.
The Python proof works outside these bounds too.

The scaled code has squared norm $k^2\|2c\|^2/4$. Its radial projection
$y=\rho kc$ onto the input sphere uses the positive multiplier with
$\rho^2=\|x\|^2/\|kc\|^2$. The verifier checks every $y_i^2$ and their
sum $\|x\|^2$. It checks signed coordinates when the multiplier is rational,
using integer square roots. Otherwise `point` is null and the squares are
exact. A zero code for a nonzero input has no direction, so `shadow` is
null. At the origin the multiplier is 1. The projected point can leave
the lattice. Nearest rounding alone need not preserve the input norm.
