# GRPO and DPO preference certificates

Exact certificates for DPO margins, group advantages, PPO clipping and sample KL penalties. The checks use rational scores, rewards and ratios. All inputs are synthetic. No training run, network access or model weights are required.

## Run

On Linux, use Python 3.10+, Make, a C11 compiler with address and undefined-behavior sanitizers, `sha256sum`, `cmp` and `diff`. The tested compiler is GCC. Run from the repository root.

```sh
make check
```

This sets `OMP_NUM_THREADS=1`, checks [SHA256SUMS](data/SHA256SUMS), regenerates the data in a separate directory and compares bytes. It runs the independent verifier under `-I -B`, `-I -O -B` and `-I -B -W error`, compares the resulting integer fixtures, tests the native paths with and without sanitizers, injects faults and benchmarks the available kernels.

| File | Rows | Main obligations |
|---|---:|---|
| [dpo.jsonl](data/dpo.jsonl) | 384 | Shared shifts, swaps, tie weights, log-score derivatives |
| [groups.jsonl](data/groups.jsonl) | 171 | Conservation, energy, singular groups, jitter, length |
| [ppo.jsonl](data/ppo.jsonl) | 470 | Objective, strict mask, left and right slopes |
| [kl.jsonl](data/kl.jsonl) | 103 | Rational enclosures for natural log, $k_1$ and $k_3$ |
| [precision.jsonl](data/precision.jsonl) | 24 | Overflow, lost jitter, stabilizer rounding |

[generate.py](generate.py) writes canonical JSON Lines with reduced rational strings. [verify.py](verify.py) shares no implementation with the generator. It checks record shape, exact arithmetic, coverage and cross-record identities. `make regenerate` deliberately rewrites the data. `make bench` reruns timing alone. `make clean` removes build products.

## DPO

For one prompt let $p_i$ and $q_i$ be policy and reference log scores. Take $\beta>0$ and any common shift $c$ in reward units, including the [DPO partition term](https://arxiv.org/abs/2305.18290). Write $R_i=\beta(p_i-q_i)+c$. Then

$$
m=R_w-R_l=\beta[(p_w-p_l)-(q_w-q_l)].
$$

The coefficient of $c$ is zero. Swapping the responses sends $m$ to $-m$. The differential is $\beta(dp_w-dp_l)$ for fixed reference and temperature, even if the common shift changes. The loss $-\log\sigma(m)$ multiplies this differential by $-1/(1+\exp m)$. Thus the full loss gradient is shift invariant. At policy equality $m=0$, the weight is exactly $1/2$ and the log-score gradient is $(-\beta/2,\beta/2)$. Away from ties, `weight` is `null` and the verifier checks the argument of the exponential exactly.

## GRPO and Dr.GRPO

For $G\ge2$, write $\mu=\sum_i r_i/G$, $a_i=r_i-\mu$ and $s^2=\sum_i a_i^2/G$ (population variance). Substitution gives $\sum_i a_i=0$. Expanding the squares gives

$$
\sum_i a_i^2=\sum_i r_i^2-G\mu^2\ge0.
$$

Equality requires every $a_i=0$, exactly the unanimous case. With unregularized GRPO this is $0/0$ for each completion, an invalid operation yielding NaN under non-trapping floating-point division. The certificate uses `null` for this singularity. [Dr.GRPO](https://arxiv.org/abs/2503.20783) uses $a_i/C$ for a fixed positive token budget $C\ge\max_i L_i$, giving zero on unanimous groups. These are policy-surrogate coefficients with a common group factor omitted. Auxiliary losses can have their own gradients.

For rewards $(b,b+\delta)$ with $\delta>0$, the centered pair is $(-\delta/2,\delta/2)$ and $s=\delta/2$. Normalization maps it to $(-1,1)$ even at $\delta=2^{-100}$. The verifier uses squared coefficients to avoid approximating irrational standard deviations.

For rewards $(1,-1)$, lengths $(2,8)$ and $C=8$, the exact signed coefficients at unit importance ratio follow.

| Quantity | Short | Long |
|---|---:|---:|
| GRPO per token $a_i/(sL_i)$ | $1/2$ | $-1/8$ |
| Dr.GRPO per token $a_i/C$ | $1/8$ | $-1/8$ |
| GRPO sum of absolute coefficients | $1$ | $1$ |
| GRPO squared response gradient norm for orthonormal token scores | $1/2$ | $1/8$ |

Reversing rewards preserves the fourfold per-token magnitude ratio. For orthonormal token score gradients, squared norms add and the short response has twice the gradient norm. A universal inequality for total gradient magnitudes would be false. Aligned identical token gradients give equal magnitudes here. The fixed budget removes the length factor per token. Different absolute advantages can still produce different coefficients.

## PPO clipping

For $r>0$, $0<\varepsilon<1$ and advantage $A$, the [clipped surrogate](https://arxiv.org/abs/1707.06347) has an equivalent hinge form.

$$
\min(rA,\operatorname{clip}(r,1-\varepsilon,1+\varepsilon)A)
=rA-\max(0,(r-1)A-\varepsilon|A|)\le rA.
$$

The strict mask is one for $A>0$ above the upper endpoint or $A<0$ below the lower endpoint. These regions have slope zero. For $A>0$ below the lower endpoint and $A<0$ above the upper endpoint, the slope remains $A$. At the positive-advantage kink the left and right slopes are $(A,0)$, and at the negative-advantage kink they are $(0,A)$. The mask is zero at equality. For $A=0$ the objective and both slopes vanish.

## Sample KL penalties

For $r=p/q$ sampled under $q$ on a common positive support, [Schulman's estimators](http://joschu.net/blog/kl-approx.html) are $k_1=-\log r$ and $k_3=r-1-\log r$. The added term has mean zero because $\sum q(r-1)=\sum(p-q)=0$, so both estimate $\mathrm{KL}(q\Vert p)$.

The derivative of $k_3$ is $(r-1)/r$. Its unique minimum is zero at one. Each record also proves its own sign with rational bounds. For $t\ge1$,

$$
\frac{2(t-1)}{t+1}\le\log t\le\frac{t-1/t}{2}.
$$

Both gaps vanish at one. Their derivatives are $(t-1)^2/[t(t+1)^2]$ and $(t-1)^2/(2t^2)$ respectively. Reciprocals handle $t<1$. For example, $2/3\le\log 2\le3/4$ gives $k_1(2)\le-2/3$ and $k_3(2)\ge1/4$.

The generator brackets the integral of $1/x$ on 16 equal subintervals by midpoint and trapezoid sums. The checker factors $r$ into 16 successive endpoint ratios and adds rational bounds. It checks strict positivity even at $1\pm2^{-128}$.

## Finite precision

The bit witnesses assume eight exponent bits, gradual underflow and round-to-nearest with ties to even. Precision $p$ includes the leading bit, so $p=24$ for binary32 and $p=8$ for bfloat16. The generator rounds rational inputs to integer encodings. The verifier checks exact midpoints between adjacent representable numbers.

- Logs $-1$ and $-90$ give an exactly representable gap of 89. Since $128\log 2<89$, exponentiating the gap overflows both formats. A separate input $-2^{128}$ overflows when storing the log itself.
- Rewards $1$ and $1+2^{-p}$ both round to one. A positive stabilizer $2^{-126-p}$ rounds to zero, recreating the singularity.
- For rewards $(-1,1)$, $s=1$. With $\epsilon=2^{-p}$, the sum $s+\epsilon$ rounds back to one. Staged division gives one, while rounding the exact quotient once gives $1-2^{-p}$. The suite also covers $\epsilon=10^{-8}$.

## Native verification and timing

[native/kernels.h](native/kernels.h) exposes preflight checks and disjoint-buffer kernels. Runtime CPU and OS feature checks select the available scalar, AVX2 and AVX-512F paths. The driver tests every available implementation. Tail loads and stores are masked. Widening multiplies need no AVX-512DQ instructions.

Inputs occupy `int64_t` lanes. Rewards and advantages must fit signed 32 bits. Groups have 2 to 1,024 members. With integer reward $x_i$ the kernel returns $Gx_i-\sum_j x_j$. Both terms have magnitude at most $2^{41}$. The independent C oracle sums pairwise differences and checks conservation per group.

PPO takes positive ratio numerator $R$, denominator $U$, radius numerator $E$ and signed advantage numerator $B$. Require $0<E<U$, $R<2^{31}$ and $U+E<2^{31}$. The result is the objective scaled by $U$ times the advantage denominator, plus a separate 0/1 mask. Products have magnitude below $2^{62}$. Python clears denominators for 169 groups and 410 PPO rows that fit these bounds. Larger inputs retain full rational verification.

The native suite adds exhaustive small grids, signed extremes and vector tails. It compares every result byte against independent integer oracles, flips every bit of each output in a 19-lane batch and injects a sum-preserving error. Python corrupts each derived field in every row. [faults.py](faults.py) also changes formulas in temporary source copies and requires the intended diagnostic for each fault.

The benchmark reports median CPU time over nine rotated samples of 512 batches of 16,384 lanes, with group size 64. It warms each path, excludes validation from timing and checks results after timing. Automatic vectorization is disabled for the scalar baseline. Speedups depend on the host and workload.

Licensed under [Apache-2.0](LICENSE).
