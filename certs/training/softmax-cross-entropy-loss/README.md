# Exact softmax cross-entropy certificates

This repository checks softmax gradients, curvature, chunked vocabulary reduction and masked token averaging. The Python certificates use exact fractions. The native verifier uses bounded 64-bit integers and runs every supported scalar and SIMD implementation.

## Run

```sh
make check
```

Use Python 3.10 or later, GNU Make and a C11 compiler supporting per-function targets with address and undefined-behavior sanitizers. The Python code uses only the standard library. All tests run offline. The makefile sets `OMP_NUM_THREADS=1`.

| Command | Work |
| --- | --- |
| `make python` | Regenerate in memory, compare bytes, verify both JSONL files and run numerical obstruction and mutation tests |
| `make native` | Compare dense and tiled integer results, then inject faults |
| `make sanitize` | Repeat native verification under ASan and UBSan |
| `make bench` | Time both kernels and check the results against independent references |
| `make regenerate` | Rewrite `data/*.jsonl` and `SHA256SUMS` |
| `make clean` | Remove leftover binaries and the build directory |

`make check` runs the first four targets and removes its temporary binaries. Each Python program runs under `-I -B`, `-I -O -B` and `-I -B -W error`. Failed invariants raise exceptions even with optimization enabled.

[Generation](generate.py), [verification](verify.py) and the [native reference](native/verify.c) share no implementation code. The generator materializes distributions and builds Hessians as graph Laplacians. The verifier reconstructs probabilities from ratios, checks every matrix entry and evaluates independent loss and score identities. The native tests generate separate fixtures. The manifest pins both files with SHA-256. Each rational is a reduced string such as `"3/4"` or `"0"`.

## Exact loss and curvature

For rational $b>1$, integer logits $z_i$ and a rational target distribution $y$, set $w_i=b^{z_i}$, $Z=\sum_i w_i$ and $p_i=w_i/Z$. The base-$b$ loss and its gradient are

$$
L=\log_b Z-y^\top z,\qquad g=p-y,\qquad \mathbf{1}^\top g=1-1=0.
$$

The logarithm can be irrational. With $D$ the least common multiple of the denominators of $y_i$, the stored `loss_power` is the exact rational

$$
b^{DL}=\frac{Z^D}{b^{\sum_i (Dy_i)z_i}}=\prod_i p_i^{-Dy_i}.
$$

The map $L\mapsto b^{DL}$ is strictly increasing. Shifting every logit by the same integer $c$ multiplies all weights and $Z$ by $b^c$. The probabilities and gradient stay fixed. Both numerator and denominator of the loss witness acquire the factor $b^{cD}$, giving zero residual.

The Fisher matrix $H=\operatorname{diag}(p)-pp^\top$ is the Hessian of natural log-sum-exp in the scores $s_i=z_i\ln b$. In the original $z$ coordinates the Hessian of $L$ is $(\ln b)H$. The rational matrix is symmetric and $H\mathbf{1}=0$. Writing $\mu=p^\top v$ gives

$$
v^\top Hv=\sum_i p_i v_i^2-\mu^2
=\sum_i p_i(v_i-\mu)^2
=\sum_{i<j}p_ip_j(v_i-v_j)^2.
$$

Every weight is positive. Equality requires a constant vector, so the rank is $V-1$ and log-sum-exp is convex, strictly so on any fixed-sum hyperplane. The verifier also eliminates a principal minor of order $V-1$, checks every pivot is positive and verifies that its determinant equals $\prod_i p_i$. The empty determinant for $V=1$ is one.

For a one-hot outcome $Y$ drawn from $p$, expand the two squared norms and use $\mathbb E Y=p$ to get

$$
\mathbb E\big[\|q-Y\|_2^2-\|p-Y\|_2^2\big]=\|q-p\|_2^2.
$$

The verifier averages over all outcomes. The expected Brier score is uniquely minimized by $q=p$.

### Label smoothing

Let $y=(1-\epsilon)e_t+\epsilon\mathbf{1}/V$, $0\le\epsilon\le1$, and $\alpha=1-y_t$. Weighted AM–GM gives $\prod_{i:y_i>0}(p_i/y_i)^{y_i}\le\sum_{i:y_i>0}p_i\le1$. Thus $L\ge H_b(y)=-\sum_{i:y_i>0}y_i\log_b y_i$, with equality exactly at $p=y$. The floor is positive when $\alpha>0$. At fixed $p_t$ and $V>1$, AM–GM on the other classes sharpens the bound to

$$
L\ge -y_t\log_b p_t-\alpha\log_b\frac{1-p_t}{V-1}.
$$

Smoothing changes the hard-label gradient by exactly $2\alpha$ in $\ell_1$. Since $\sum_{i\ne t}g_i=-g_t$, the triangle and Cauchy–Schwarz inequalities give

$$
\|g\|_1\ge 2|p_t-y_t|,\qquad
\|g\|_2^2\ge\frac{V}{V-1}(p_t-y_t)^2\quad(V>1).
$$

As $p_t\to1$ the smoothed gradient norm $\|g\|_1$ tends to $2\alpha$ and the loss diverges for $\alpha>0$. There is no universal positive gradient floor. In [row 2](data/rows.jsonl#L2), $b=2$, $z=(1,0,0)$ and $\epsilon=3/4$ give $p=y=(1/2,1/4,1/4)$, zero gradient and loss $3/2$.

## Two-pass vocabulary reduction

For each nonempty chunk $C$ keep $m_C=\max_{i\in C}z_i$ and $S_C=\sum_{i\in C}b^{z_i-m_C}$. Merge disjoint summaries using

$$
m=\max(m_A,m_B),\qquad S=S_A b^{m_A-m}+S_B b^{m_B-m}.
$$

Expanding $S$ recovers the sum over the union relative to its maximum. Induction proves equality for every order and binary merge tree. The first pass also sums $y_i z_i$, giving $L=m+\log_b S-y^\top z$. The second pass emits $p_i=b^{z_i-m}/S$ and $p_i-y_i$ one class at a time. Neither pass needs a batch-by-vocabulary probability matrix. The dense oracle is separate.

The 64 witnesses include noncontiguous chunks of lengths 2, 3, 5 and 7. The verifier checks all 1,668 ordered merge trees and the count $k!\,\mathrm{Catalan}_{k-1}$ for each $k$-chunk partition. A separate 65,537-class row checks 257 strided chunks against a closed-form partition and visits them in reverse order for the gradient pass. Rounding can change finite-precision reduction results.

## Masked token averaging

Use the gradient of a shared class bias so token gradients have common coordinates. For $K$ microbatches, let $n_k$ count targets other than `-100`, $G_k$ sum their gradients and $N=\sum_k n_k$. When all counts are positive, the naive mean minus the global mean is

$$
\sum_k\left(\frac{1}{K n_k}-\frac{1}{N}\right)G_k.
$$

The [first batch](data/batches.jsonl#L1) uses logits $(0,0)$ throughout. Each microbatch also has one ignored token.

| Live labels | $n_k$ | $G_k$ |
| --- | --- | --- |
| 0 | 1 | $(-1/2,1/2)$ |
| 1, 1, 1 | 3 | $(3/2,-3/2)$ |

Averaging local means gives $(0,0)$. Dividing the summed gradient by four gives $(1/4,-1/4)$, so the bias is $(-1/4,1/4)$. Unequal counts can also give zero bias when local means agree. For $N>0$, summing $G_k/N$ exactly matches a separate calculation over flattened tokens, including empty contributions. Of 18 cases, 14 have nonzero bias, two have zero bias and two have undefined local means. A local mean with $n_k=0$ evaluates to $0/0$. If $N=0$, skip the update. JSON `null` marks undefined quantities.

## Low-precision obstructions

[formats.py](formats.py) assumes correctly rounded exponentials, round-to-nearest-even and gradual underflow. Each pair targets the second class.

| Format | Logits | Overflow midpoint | Half the smallest subnormal | Rounded fused loss |
| --- | --- | --- | --- | --- |
| binary16 | $(12,-6)$ | $65520$ | $2^{-25}$ | 18 |
| bfloat16 | $(89,-4)$ | $511\cdot2^{119}$ | $2^{-134}$ | 93 |

The degree-six series for $e$ and a geometric bound on its tail bracket both threshold crossings, including the adjacent integers. The peak exponential overflows, making the naive peak probability `inf/inf`. After shifting, the target exponential rounds to zero, giving `log(0) = -inf`. With gap $d$, the exact natural-log loss is $d+\ln(1+e^{-d})$. The correction is below half an ulp, so $m+\ln S-z_t$ returns the correctly rounded $d$ even with the tiny term lost. The script models exceptional operations separately, including `0/0` for an all-ignored mean.

## Integer kernels and timing

[The kernels](native/kernels.c) use runtime CPU feature checks and per-function targets for AVX2 and AVX-512F on x86-64. Scalar code handles tails and runs on its own when vector paths are unavailable. The optimized build disables automatic vectorization for the scalar baseline.

* For $|z_i|\le12$ and $V\le65536$, set $a_i=2^{24+z_i-m}$ and $S=\sum_i a_i\le2^{40}$. Every tile rescaling is an exact right shift because $24+z_i-m\ge0$. Accumulate $a_i-S[i=t]$ for live targets. The dense reference sums $2^{12+z_i}$ first and scales by $2^{12-m}$.
* The masked fixtures permute and translate logits to preserve a common $S$ across up to 4,096 tokens. Each token's partition is checked. Compare the integer gradient sums and counts for full and split batches, representing the mean with denominator $SN\le2^{52}$. The rational cases also cover tokens with different partitions.

Each available implementation checks 5,456 tiled rows and 5,016 masked reductions against independent arithmetic. Faults include wrong maxima, dropped tails, changed targets, mask errors and paired corruptions that preserve the gradient sum. The benchmark reports median process CPU time over nine trials after warmup, rotating engine order. One vocabulary trial accumulates the same 8,191-class gradient 512 times. One mask trial makes 64 reductions of 4,093 tokens with 17 components. Both use tiles of 257. Speedups are relative to scalar on the same run.

## License

[Apache-2.0](LICENSE)
