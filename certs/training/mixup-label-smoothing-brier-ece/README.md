# What zero calibration error leaves out

A forecaster gets five of eight cases right in one group and seven of eight in another. Reporting those two frequencies gives zero expected calibration error (ECE). Reporting three quarters for everybody also gives zero. The second forecast has thrown away all the information about which group a case came from. The difference shows up in the Brier score.

| Report for the two groups | ECE | Brier | Reliability | Resolution | Sharpness |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3/4, 3/4 | 0 | 3/8 | 0 | 0 | 0 |
| 5/8, 7/8 | 0 | 11/32 | 0 | 1/32 | 1/32 |
| 9/16, 15/16 | 1/16 | 45/128 | 1/128 | 1/32 | 9/128 |

The [exact certificates](certs/proofs.json) follow the same question through label smoothing, temperature scaling and Mixup. Which properties of a forecast survive when we change the probabilities, the targets or the observations we group together?

## Why the Brier score separates the forecasts

Use the full vector score $B(p,y)=\|p-e_y\|_2^2$. Writing $q$ for the law of $Y$ and expanding the square gives

$$
\mathbb E_q B(p,Y)=1-2p^\top q+\|p\|^2
=1-\|q\|^2+\|p-q\|^2.
$$

The excess risk is positive for every $p\ne q$, including on the boundary of the simplex. In the three-class example it is $13/72$.

Log loss is strictly proper too. Its excess risk is $\sum_{q_i>0}q_i\log(q_i/p_i)$. A zero report on positive mass gives infinite loss. Otherwise $-\log x\ge 1-x$ bounds the sum below by $1-\sum_{q_i>0}p_i\ge0$, with equality only at $p=q$. For rational $q$ choose $d$ so that every $dq_i$ is integral. Exponentiating $d$ times the excess risk gives the rational product $\prod_{q_i>0}(q_i/p_i)^{dq_i}$. The example gives $128/27$ at $d=6$. This lets us compare losses exactly even when their logarithms are irrational.

### Murphy decomposition and sharpness

Group identical forecast vectors together. Let $P$ be the reported vector, $Q=\mathbb E[e_Y\mid P]$ the frequency vector in its group and $c=\mathbb E[e_Y]$ the base rate. Expectations here can be empirical averages. The residual $e_Y-Q$ has zero mean within each group, so the cross term vanishes on expanding both $\|P-e_Y\|^2$ and $\|c-e_Y\|^2$. Subtracting gives

$$
\mathbb E B(P,Y)=
\underbrace{\mathbb E\|P-Q\|^2}_{\mathrm{REL}}
-\underbrace{\mathbb E\|Q-c\|^2}_{\mathrm{RES}}
+\underbrace{1-\|c\|^2}_{\mathrm{UNC}}.
$$

Uncertainty is $3/8$ throughout the table. Pooling the two equal forecasts costs exactly $1/32$ in resolution. Binning different forecasts together and replacing them by their mean would score a different forecast.

Measure sharpness by $S=\mathbb E\|P-c\|^2$. Among reports based only on these two groups, resolution cannot exceed the between-group variance $V=1/32$, since pooling averages the frequencies. The reverse triangle inequality in mean square gives $\sqrt{\mathrm{REL}}\ge\sqrt S-\sqrt{\mathrm{RES}}$. For $S\ge V$ this implies $\mathrm{REL}\ge(\sqrt S-\sqrt V)^2$. The last row multiplies each calibrated deviation from the base rate by $3/2$. It attains the bound. Any sharper report using the same information incurs strictly greater reliability error.

## What happens at a bin edge

For top confidence $p_i$ and correctness $a_i$ use four equal bins, indexed by $\min(3,\lfloor4p_i\rfloor)$. Then

$$
\mathrm{ECE}=\frac1n\sum_b\left|\sum_{i\in b}(p_i-a_i)\right|.
$$

The first two rows of the table tie at the minimum, ruling out strict propriety. There is a stronger problem if one treats sample ECE as a loss. With one observation and a true success probability of $3/4$, the honest forecast incurs expected absolute error $3/8$. Claiming certainty reduces it to $1/4$.

Take one wrong prediction at $5/8$ and one correct prediction at $3/4\pm h$, where $h=1/20\,000\,000$. Below the edge the two errors partly cancel. Above it they fall into separate bins. Moving the second forecast by $10^{-7}$ increases ECE by exactly $1/4$ while the mean Brier score falls by $1/20\,000\,000$. As $h$ tends to zero the ECE gap persists and the Brier gap vanishes.

Rounding alone can move a case. At $3/4$ adjacent binary32 values are $2^{-24}$ apart. The rational $3/4-2^{-26}$ rounds to $3/4$ (word `0x3f400000`), moving from bin 2 to bin 3.

## Label smoothing changes the optimum

For $K\ge2$ and $0\le\varepsilon\le1$, the target $t=(1-\varepsilon)e_y+\varepsilon\mathbf1/K$ has non-negative coordinates summing to one. Writing $u=\mathbf1/K$, the optimum moves by $\varepsilon(u-e_y)$. Expanding the soft-target score gives

$$
\|p-t\|^2-B(p,y)=2\varepsilon(p_y-1)+\varepsilon^2(1-1/K).
$$

If a hard label is drawn from $t$, the expected score adds $1-\|t\|^2$ to $\|p-t\|^2$. Both objectives have the same unique optimum. Log loss there equals the entropy $H(t)$, which is positive for positive smoothing.

At $\varepsilon=3/5$ with three classes the target is $(3/5,1/5,1/5)$. At $(1/2,1/4,1/4)$ the squared loss changes by $-9/25$ and the exponentiated fivefold log loss is $128$, above the floor $e^{5H(t)}=3125/27$. For a group with accuracy $4/5$, changing reported confidence from the hard target to the smoothed target takes the signed calibration gap from $1/5$ to $-1/5$. This example concerns the reported targets. Training need not fit them exactly.

## Temperature preserves every rank

For $T>0$, division by $T$ and exponentiation are strictly increasing. Normalisation divides all coordinates by the same positive number. Every strict ordering and every tie survives, hence so do top-one and top-$k$ accuracy under a fixed tie rule.

Writing $m=\max_i z_i$, the largest probability is $1/\sum_i\exp((z_i-m)/T)$. It decreases as $T$ rises unless all logits coincide. **While every occupied bin has mean confidence at least its accuracy**, ECE equals mean confidence minus accuracy. It therefore decreases over that range if at least one logit vector is non-constant. With logits $4\log(3,1,1)$ taken coordinatewise and accuracy $3/5$, temperatures $1,2,4$ give errors $156/415,12/55,0$.

Initial overconfidence alone is insufficient. Start with a correct forecast at $4/5$ and a wrong one at $16/17$. They share an overconfident bin. Doubling the temperature takes their confidences to $2/3$ and $4/5$, separating them. ECE rises from $63/170$ to $17/30$ even though both confidences fall.

## When Mixup lands on a third class

For distinct labels and $0\le\lambda\le1$, the mixed label lies in the simplex and its squared norm is

$$
\lambda^2+(1-\lambda)^2=\tfrac12+2(\lambda-\tfrac12)^2\le1.
$$

The minimum occurs only at the midpoint. Affine scores $f(x)=Ax+b$ satisfy $f(\lambda x+(1-\lambda)x')=\lambda f(x)+(1-\lambda)f(x')$ since the two coefficients of the bias sum to one. This identity concerns scores. Taking the largest score or applying a softmax need not commute with interpolation.

Assign alternating classes to the corners of a square. The top corners $(-1,1)$ and $(1,1)$ belong to the first and second classes. Put a genuine third-class observation at $(0,1)$. Mixing the top corners equally assigns $(1/2,1/2,0)$ to that very observation. The interpolated label gives its true class zero mass.

## Reproduce the results

The `check` target in the [build file](Makefile) runs offline. It requires Python 3.10 or later and a C11 compiler with address and undefined behaviour sanitisers. The [generator](oracle.py) and [independent checker](verify.py) use exact rational arithmetic and share no implementation. The [batch generator](batch.py) supplies 262,383 rows to scalar, AVX2 and AVX-512F implementations, with runtime selection according to processor support.

The [verification notes](TABLE.md) give the command, table format, mutation tests and seven-trial CPU timings. The [manifest](SHA256SUMS) binds both certificates, including the digest of the regenerated batch.

Released under the [Apache Licence 2.0](LICENSE).
