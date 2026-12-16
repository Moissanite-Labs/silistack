# Exact certificates for PPO clipping and generalised advantage estimation

A policy ratio can cross a clipping boundary and still give the full gradient. With an advantage of $-2$ and a clipping width of $1/5$, increasing the ratio from $3/2$ to $2$ takes the surrogate from $-3$ to $-4$. Both ratios lie above the upper boundary. Changing the sign of the advantage puts the same two observations on a flat part of the objective.

The [certificates](certificates) separate the arithmetic of a policy update from the sampling assumptions behind it. They contain **12 theorems and 8 counterexamples**. Every calculation in the proofs uses integers or reduced fractions, including the comparisons with binary32 rounding thresholds.

## Reproducing the checks

Build the default [`check` target](Makefile) from the repository root. The full run needs Python 3.10 or later, a C11 compiler with x86 intrinsics and address and undefined behaviour sanitisers, and a 64-bit Linux system with AVX2 and AVX-512F enabled. The suite stops if either instruction set is unavailable. The `proofs` target runs independently with the standard library alone. All inputs are local. `WEIGHTS=0`.

| Target | What it checks |
| --- | --- |
| `proofs` | Regeneration and verification in isolated, optimised and warnings-as-errors modes, followed by mutation tests |
| `native` | Scalar and vector results, arithmetic bounds, sanitised builds and recompiled mutants |
| `crosscheck` | Every output from all three implementations against rational trajectories |
| `benchmark` | Seven single-threaded CPU-time trials for each kernel and for the combined update |

The [generator](generate.py) reconstructs the three files and [their SHA-256 manifest](SHA256SUMS) in memory and checks every byte. Only the `regenerate` target replaces them. The [verifier](verify.py) reads the stored evidence and checks its mathematical content before comparing digests. Fractions are written as `"numerator/denominator"`. Polynomial coefficients run from the constant term upwards.

## Which critic values survive?

Write $V_t=V(s_t)$ and $\delta_t=r_t+\gamma V_{t+1}-V_t$. With $\hat A_T=0$, successive substitution gives

$$
\hat A_t=\delta_t+\gamma\lambda\hat A_{t+1}
=\sum_{j=0}^{T-t-1}(\gamma\lambda)^j\delta_{t+j}.
$$

The [trace checker](proofs/advantage.py) evaluates a forward sum for every suffix and compares it with the backward recurrence. At $\lambda=0$ only $\delta_t$ remains. Each interior $V_{t+j}$ occurs in two adjacent residuals, with combined coefficient $\gamma^j\lambda^{j-1}(1-\lambda)$. At $\lambda=1$ they all cancel, leaving

$$
\hat A_t=\sum_{j=0}^{T-t-1}\gamma^j r_{t+j}+\gamma^{T-t}V_T-V_t.
$$

At a true terminal state with $V_T=0$, adding back the baseline recovers the sampled discounted return. A truncated rollout retains the terminal estimate. In the [two-step example](certificates/moments.json), overestimating the continuation by $4/3$ at $\gamma=3/4$ raises the return by $3/4$ even at unit trace parameter.

The same example with a zero terminal value gives conditional bias $3(1-\lambda)/4$ and variance $27\lambda^2/16$. The [moment calculation](proofs/moments.py) recovers the minimum mean squared error at $\lambda=1/4$ for this particular reward law.

Subtracting a fixed state baseline $b$ leaves the expected score gradient unchanged because $\sum_a b\,\nabla\pi(a\mid s)=b\,\nabla 1=0$. The certificate checks a basis of probability changes that preserve total mass. Batch normalisation can still reverse the direction of an individual update. The pair $(1,5)$ has mean $3$ and population standard deviation $2$, so its first advantage becomes $-1$.

## When does clipping stop an update?

For $r=\pi_{\mathrm{new}}/\pi_{\mathrm{old}}\geq 0$, put $l=1-\epsilon$ and $u=1+\epsilon$. The smaller of $rA$ and $\operatorname{clip}(r,l,u)A$ has the following affine pieces.

| Advantage | $r < l$ | $l \leq r \leq u$ | $r > u$ |
| --- | --- | --- | --- |
| $A>0$ | $rA$ | $rA$ | $uA$ |
| $A<0$ | $lA$ | $rA$ | $rA$ |
| $A=0$ | $0$ | $0$ | $0$ |

The pieces meet and the slopes never increase, which proves concavity in the ratio. On either strict plateau the derivative is zero. For negative advantages the right tail falls without bound. Dual clipping replaces that tail by a floor of $cA$ once $r>c$, with $c>1$. Positive advantages are unchanged.

The native outputs distinguish three masks for ordinary PPO. `outside` counts ratios beyond either boundary, `clipped` counts strict reductions from $rA$, and `active` counts non-zero ratio derivatives. At the kink for the relevant sign, both `clipped` and `active` are zero. The driver reports each fraction as a count over the sample total.

## Bounding the KL penalty

For $r>0$, let $P=2(r-1)/(r+1)$ and $H=(r^2-1)/(2r)$. The [logarithm certificates](proofs/ratio.py) clear positive denominators in the derivatives of $\log r-P$ and $H-\log r$. Both derivatives are non-negative and both differences vanish at one. Thus $P\leq\log r\leq H$ above one, with both inequalities reversed below one.

Subtracting the bounds from $r-1$ brackets $k_3=r-1-\log r$ between $(r-1)^2/(r+1)$ and $(r-1)^2/(2r)$. It vanishes only at one. A single observation of $k_1=-\log r$ can be negative, for instance at $r=2$. Under the old policy, with common support, the correction $r-1$ has mean zero. The [three-action example](certificates/ratio.json) gives

$$
\frac{19}{80}\leq\frac{3}{2} D_{\mathrm{KL}}(\pi_{\mathrm{old}}\Vert\pi_{\mathrm{new}})\leq\frac{39}{112}.
$$

## Two rounding errors at the boundary

With $\epsilon=1/4$ all four input probabilities and both boundaries are exactly representable in binary32. The quotients fall just outside the interval.

| Exact quotient | Distance from boundary, with sign | Rounded quotient |
| --- | --- | --- |
| $20971514/16777211$ | $+1/67108844$ | $5/4$ |
| $12582908/16777211$ | $-1/67108844$ | $3/4$ |

Clearing denominators detects each excursion. Both distances are less than half the spacing to the adjacent representable number, so rounding to nearest makes both strict comparisons fail.

Exponentiating a log ratio can also lose the ratio altogether. The positive terms of the exponential series give $e>1957/720$. Raising this bound to the powers $89$ and $-104$ places $\exp(89)$ above the overflow midpoint $2^{128}-2^{103}$ and $\exp(-104)$ below $2^{-150}$. Correct rounding to nearest gives positive infinity and zero respectively.

## Integer kernels and their limits

The [native interface](native/rollout.h) takes a row of independent trajectories at each time step. If $\delta_t=d_t/D$, $\gamma\lambda=p/q$ and $k=T-1-t$, the stored numerator is

$$
B_t=q^k d_t+pB_{t+1}, \qquad \hat A_t=\frac{B_t}{Dq^k}, \qquad B_T=0.
$$

The ratio, clipping width and dual cap share a further denominator $S$, so both objective numerators have denominator $SDq^k$. No step divides or rounds. The [range check](native/domain.c) bounds products and sums before cancellation, including discarded branches. It can reject a batch conservatively. Call it before running the kernels and use disjoint buffers.

The scalar build disables automatic vectorisation. The native comparison covers 65,792 trajectories, all partial vector lengths and six integer outputs. A [separate comparison](crosscheck.py) checks 659,016 integers against exact arithmetic on another 4,212 trajectories. The mutation suites change 20 generator expressions, one conclusion in each of 20 certificates and 18 native expressions. A build failure or a crash cannot count as a detected mutation.

The [timing loop](native/driver.c) rotates the order of the three implementations with `OMP_NUM_THREADS=1`. Each trial repeats a warm batch of 512 eight-step trajectories 2,048 times. The reported speedups divide the scalar median by the corresponding vector median. They measure the kernels alone and depend on the processor and workload.

[Apache-2.0 licence](LICENSE)
