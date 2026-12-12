# Opposite drift on a periodic linear loss

The construction follows [Reddi, Kale and Kumar, ICLR 2018, Appendix A](https://arxiv.org/pdf/1904.09237#page=10).
The period-three case with raw moments and the inverse-square-root schedule
uses their loss pattern and parameters. The certificates also cover bias
correction, a rational schedule, longer periods and a direct comparison to
AMSGrad on the same stream.

## Setup

Take $C$ in $\{16,64,256\}$ and $k$ in $\{3,5,9\}$. At each spike
$s=1+nk$ with $n\ge0$, set $g_s=C$. Set $g_{s+j}=-1$ for $1\le j<k$.
On $[-1,1]$ the convex loss $f_t(x)=g_tx$ has period mean $\mu x$ with
$\mu=(C-k+1)/k>0$. The unique best fixed decision is $-1$ for every
nonempty prefix because each prefix has strictly positive slope sum.

Both optimizers use $\beta_1=0$, $\varepsilon=0$, $b=\beta_2=1/(1+C^2)$,
$v_0=M_0=0$ and

$$
v_t=bv_{t-1}+(1-b)g_t^2,\qquad M_t=\max(M_{t-1},v_t).
$$

Let $d_t=1$ for raw moments and $d_t=1-b^t$ for bias correction. Set
$V_t=v_t$ for Adam and $V_t=M_t$ for AMSGrad. The maximum is taken
**before** bias correction. With $h_t=\eta_t\sqrt{d_t/V_t}$, the update is
$x_{t+1}=\Pi_{[-1,1]}(x_t-h_tg_t)$. Both schedules decrease to zero.

| Schedule | $\eta_t$ | $R_j$ lower bound on $\eta_{s+j}^2/\eta_s^2$ |
| --- | --- | --- |
| harmonic | $1/(t+3)$ | $16/(4+j)^2$ |
| root | $1/(2\sqrt{t})$ | $1/(1+j)$ |

The rate ratios increase with $s$ for each $j>0$, so their minima occur
at $s=1$. All rate squares are rational. Every spike subsequence has
divergent rate sum by comparison with $1/(2(s+3))$.

## Bounds valid in every period

Write $d=d_1$. Convexity of the EMA gives $0\le v_t\le C^2$ by induction.
Consequently $v_s\ge (1-b)C^2$ and the tail recurrence gives
$v_{s+j}=1+b^j(v_s-1)\le 1+b^j(C^2-1)$. For Adam the attempted spike
move has magnitude at most $U\eta_s$, and each attempted tail move is
at least $L_j\eta_s$ to the right, where

$$
U=\frac{1}{\sqrt{1-b}},\qquad
L_j=\sqrt{\frac{dR_j}{1+b^j(C^2-1)}}.
$$

The verifier rounds $U$ up and each $L_j$ down on a grid with denominator
$10^6$, checking each adjacent grid inequality by squaring. In every case
$CL_1>U$, so Adam's effective rate increases immediately after the spike.
The sum of attempted moves is at least $A\eta_s$ with
$A=73164/10^6>0$, the smallest certified lower bound on $\sum_j L_j-U$.

For AMSGrad the effective rate strictly decreases even with bias correction.
Both schedules satisfy $\eta_{t+1}^2/\eta_t^2\le(t+3)/(t+4)$.
At $t=1$ we have $5b<1$ and the ratio of consecutive terms of
$(t+4)b^t$ is at most $6b/5<1$. Hence $(t+3)/(t+4)<1-b^t\le d_t$.
Use $d_{t+1}\le1$ and $M_{t+1}\ge M_t>0$ to obtain $h_{t+1}<h_t$.

Thus AMSGrad's sum of attempted moves is at most
$-(C-k+1)h_s\le-D\eta_s$, with $D=(C-k+1)\sqrt d/C$ because $M_s\le C^2$.
The return to the right during the tail is at most $B\eta_s$, with
$B=(k-1)U/C$ because $M_s\ge(1-b)C^2$. The same grid certifies a lower
bound of at least $499026/10^6$ for $D$ and an upper bound for $B$.

## Projection and regret

The strict signs concern **attempted** moves. Projection can erase a net
move at an endpoint. For any initial $x_1\in[-1,1]$ write $X_n=x_{1+nk}$.
Each period moves left once and then right. Lower clipping at the spike
can only increase Adam's final position. Upper clipping during the tail
leaves the final position at $+1$. Therefore

$$
X_{n+1}^{\rm Adam}\ge \min(1,X_n^{\rm Adam}+A\eta_s).
$$

Adam reaches $+1$ at a period boundary in finite time and returns there
at every subsequent boundary. Its within-period excursion is at most
$U\eta_s$ thereafter. All iterates converge to $+1$.

For AMSGrad, if the spike reaches $-1$, the tail moves right by at most
$B\eta_s$. Otherwise the signed drift bound applies, with any upper clipping
only decreasing the result. Thus

$$
X_{n+1}^{\rm AMSGrad}\le
\max(-1+B\eta_s,X_n^{\rm AMSGrad}-D\eta_s).
$$

For any $\delta>0$, eventually $B\eta_s<\delta$. From then on the interval
$[-1,-1+\delta]$ is invariant at boundaries and is reached in finite time
since $\sum_n D\eta_{1+nk}$ diverges. Within a period the iterates never
exceed the larger of its two boundary values. All iterates converge to
$-1$.

If $x_t\to z$, bounded gradients give
$T^{-1}\sum_{t=1}^T g_t(x_t-z)\to0$ by Cesàro averaging. The average
regret against $-1$ tends to $(z+1)\mu$. Adam attains $2\mu$, the largest
gap among fixed decisions, and AMSGrad attains zero.

## Finite cross-check

Each row also stores 32 periods from $x_1=0$. The producer iterates the EMA.
The verifier independently sums the geometric series. With $q=1/b$ and
$r=1+\lfloor(t-1)/k\rfloor$ spikes up to time $t$, it uses

$$
q^t v_t=q^t-1+(C^2-1)(q-1)\frac{q^{kr}-1}{q^k-1}.
$$

Here $q^t-1$ accounts for the unit squared slopes and the second term adds
each spike's excess. The scaled running maximum updates as
$q^t M_t=\max(q\cdot q^{t-1} M_{t-1},q^t v_t)$.
Each `move_floor` pair gives the two unsigned step magnitudes rounded down
in millionths, Adam first. Squared integer comparisons recover the matching
upper bounds, including equality on the grid. The verifier checks drift
before projection, propagates both bounds through projection and checks
the final intervals in `projected_end`. The all-period bounds above do
not depend on the prefix length.
