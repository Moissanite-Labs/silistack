# Projection identities and limits

Let $G$ have shape $m\times n$ with $1\le r\le m\le n$ unless the projection
is on the right. Write $E(X)=\|X\|_F^2$. All identities use rational
arithmetic except for the explicitly rounded operations in the last section.

## Energy for any gradient

Take $U=[P\ C]$ orthogonal. The corpus uses normalized Hadamard columns and
reflections $I-2vv^\top/(v^\top v)$ for nonzero integer $v$.
The checker verifies the Gram matrix, $P^\top C=0$ and
$PP^\top+CC^\top=I$. Put $R=P^\top G$ and $H=PP^\top$.
The two terms of $G=PR+CC^\top G$ are orthogonal column by column.
Since both frames preserve the norms of their coordinates,

$$
E(G)=E(R)+E(C^\top G)=E(HG)+E(G-HG).
$$

For $r=m$ the complement has zero columns and contributes zero energy.

## Eckart–Young–Mirsky in Frobenius norm

The checker reconstructs $G=U\Sigma V^\top$ with orthogonal square factors,
sorted nonnegative singular values and zeros included. Write
$\lambda_i=\sigma_i^2$ and $\tau=\lambda_r$. The first $r$ columns of $U$
capture $\sum_{i\le r}\lambda_i$. For any orthonormal competitor $Q$, let
$a_i=\|Q^\top u_i\|_2^2$. Each $a_i$ lies in $[0,1]$ and their sum is $r$.
Orthogonality of $V$ gives $E(Q^\top G)=\sum_i a_i\lambda_i$. Subtracting
the optimal tail and using $\sum_{i\le r}(1-a_i)=\sum_{i>r}a_i$ gives

$$
E(G-QQ^\top G)-\sum_{i>r}\lambda_i
=\sum_{i\le r}(1-a_i)(\lambda_i-\tau)
 +\sum_{i>r}a_i(\tau-\lambda_i)\ge 0.
$$

This covers every matrix $A$ of rank at most $r$. Choose an orthonormal
$r$-frame $Q$ containing its column space, allowing real coordinates.
Then $E(G-A)=E(G-QQ^\top G)+E(QQ^\top G-A)$.

The excess is positive exactly when some direction above the cutoff is
partly missed or some direction below it is used. If
$\lambda_r>\lambda_{r+1}$, every different span costs more. Replacing
$u_r$ by $(3u_r+4u_{r+1})/5$ costs
$16(\lambda_r-\lambda_{r+1})/25$. This vanishes at a tie.
A rotation within the selected span always costs zero.

## Switching and reversing updates

With a fixed left frame $P$, all sums $\sum_t P R_t$ have rank at most
$r$. A single LoRA displacement $BA$ has the same rank bound even when
both factors train. Full SGD can take any prescribed matrix step.
For $K$ projected steps, rank subadditivity gives the necessary bound
$Kr\ge m$ for a full-row-rank sum.

Take orthonormal directions $u_i,v_i$ for $1\le i\le m$. Cycle through them
in blocks of $r$, wrapping at the end. In each window assign strictly
decreasing positive singular values in that cyclic order and keep the first
$r$. With positive step sizes the cumulative change is

$$
\Delta W=-\sum_t\eta_t P_t P_t^\top G_t
        =-\sum_{i=1}^m c_i u_i v_i^\top.
$$

Every direction is covered within $\lceil m/r\rceil$ windows, so every
$c_i>0$ and the rank is $m$. The examples add a window to exercise repeated
directions. The checker verifies that each column of $P_t$ is an eigenvector
of $S=G_tG_t^\top$. For the smallest selected eigenvalue $b$, positive
elimination pivots certify $bI-S+SP_tP_t^\top$ positive definite. This
places every unselected eigenvalue below $b$. Exact elimination also checks
the step and final ranks. Adding back $\eta_t P_t(P_t^\top G_t)$ in reverse
order restores every displacement from the starting weight. This inverse
uses the saved gradients and frames.

## Persistent Adam state

Count equally sized scalar slots for two moment arrays and one cached basis.
Weights, gradients, temporary decomposition workspace and scalar counters
are outside this count. Full Adam uses $2mn$ slots. Set $s=\min(m,n)$ and
$\ell=\max(m,n)$.

| Orientation | Basis and moments | Ratio to full Adam |
|---|---|---|
| Left, $m\le n$ | $mr+2rn$ | $r/m+r/(2n)$ |
| Right, $m>n$ | $nr+2mr$ | $r/n+r/(2m)$ |

The total $r(s+2\ell)$ saves slots exactly for
$r<2mn/(s+2\ell)$. At equality the counts match and above it the basis
outweighs the savings. Both $5\times10$ and $10\times5$ give 75, 100 and
125 slots at ranks 3, 4 and 5, against 100 full slots.

## First and second moments

For constant $P$ and consistent initial states $B_0=P^\top M_0$, linearity
gives

$$
B_t=\beta B_{t-1}+(1-\beta)P^\top G_t
   =P^\top[\beta M_{t-1}+(1-\beta)G_t]=P^\top M_t.
$$

Thus $PB_t=HM_t$. Starting at zero, the generator evaluates the geometric
sum at each prefix. The checker iterates the recurrences. For each final
gradient $G=PR$ it also checks the full matrix

$$
D=P(R^{\odot 2})-(HG)^{\odot 2}\ne 0.
$$

For example, $P=(3,4)^\top/5$ and a unit coordinate give a defect column
$(6,4)^\top/25$. Zero columns can pad the gradient to any required width.
To check an actual optimizer step, treat the last gradient alone as the
first input with zero states, bias correction, unit scale and $\epsilon=1$.
The normalized direction is $f(x)=x/(|x|+1)$ entrywise. Every moment row
satisfies $P f(R)\ne f(G)$, even though $HG=G$.

## Stagnation and momentum

For $L(W)=E(W-W^*)/2$, construct $G_0=W_0-W^*=PA+JB$ where $P,J$ have
orthonormal columns, $P^\top J=0$ and both components are nonzero.
Full SGD with step size one reaches the target immediately. A unit step
with $P$ leaves $G_1=JB$. Since $P^\top G_1=0$, every further frozen
projected gradient step leaves the same state by induction. Its loss is
$E(C^\top G_0)/2=E(B)/2>0$. A unit step with $J$ removes all of it.
This requires the remaining columns to fit in the refreshed span. The
fixed-point argument uses projected gradient descent without momentum.

In a separate EMA experiment, a prior input $2G_0$ from zero with
$\beta=1/2$ yields the saved coordinates $A$. To express their stored
contribution in the new frame, use $J^\top PA=0$. Blind reuse contributes
an erroneous $JA$ of energy $E(A)>0$ before decay. After one EMA step the
two current-gradient terms cancel in the difference and the lifted error
is $JA/2$. Reset agrees with transport for the orthogonal switch. For the
partial switch $Q=(3P+4J)/5$, reset discards $Q^\top PA=3A/5$ with energy
$9E(A)/25$. Transport can only recover what was stored.

## Integer kernel contract

The native basis $B$ has integer columns with $B^\top B=dI$, where $d=h^2$.
Set $P=B/h$, $Z=B^\top G$ and $Y=BZ$. The integer kernel checks

$$
d^2 E(G)=d E(Z)+E(dG-Y).
$$

For three gradients and decay $2/3$, the full EMA numerator over 27 is
$4G_1+6G_2+9G_3$. Reduced moments have denominator $27h$. On the last
gradient the defect numerator over $h^4$ is $hB(Z^{\odot 2})-Y^{\odot 2}$.
The reference expands this quadratic form directly. The exact memory ratio
is stored as the projected and full slot counts.

Each lane uses a $4\times7$ gradient and rank two. Bounds $h\le17$,
$|B_{ia}|\le17$ and $|G_{ij}|\le20$ imply $|Z_{aj}|\le1360$,
$|Y_{ij}|\le46240$ and $|(dG-Y)_{ij}|\le52020$. The summed square term
before multiplication by $h$ is bounded by $34\cdot1360^2$.
Separate memory dimensions are at most 32,768. Every multiplication uses
signed 32-bit factors with a signed 64-bit result. Accumulations use 64-bit
lanes. The verifier checks bounds and the Gram matrix before running kernels.

## Binary32 witnesses

Let $u=(10,10,5)^\top$, $v=(2,5,-14)^\top$ and $G=[u,v,u-v]$.
The vectors are orthogonal with length 15. Exact Gram–Schmidt on
$[u,ku+v]$ gives $[u,v]/15$ for every tested $k$. Both input and
reconstruction have energy 900.

| Operation | $k$ | Rounded output energy |
|---|---:|---:|
| Round the exact basis directly | 0 | 900.00006103515625 |
| One Gram–Schmidt pass | 10,001 | 901.4085693359375 |
| One Gram–Schmidt pass | 1,000,001 | 998.019775390625 |

All input integers are exactly representable. Products, additions,
subtractions, square roots and divisions round separately to nearest with
ties to even. Dot products run left to right. Energy sums run in row-major
order. The checker also treats the stored basis as exact dyadic rationals
and verifies a nonzero off-diagonal Gram entry and energy inflation before
any further rounding. The replay covers zero and finite normal values used
in these traces.
