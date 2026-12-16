# Exact DDPM and DDIM schedule certificates

This repository checks Gaussian posterior algebra, deterministic oracle trajectories and the effect of residual terminal signal. The Python proofs use integer polynomials and reduced fractions. The C11 verifier builds a separate integer dataset and compares scalar, AVX2 and AVX-512F results bit for bit.

## Reproduce

Run `make check` on Linux with Python 3.10+, Make, `sha256sum`, `cmp` and a C11 compiler supporting the sanitizer flags in the [Makefile](Makefile). The check is offline and sets `OMP_NUM_THREADS=1`. It verifies the manifest, regenerates every dataset in memory, runs the Python checks in three isolated modes, checks the native code under ASan and UBSan, then verifies and times the optimized kernels.

| Command | Scope |
| --- | --- |
| `make python` | Run `-I -B`, `-I -O -B` and `-I -B -W error` |
| `make sanitize` | Run the instrumented native verifier |
| `make bench` | Check each supported engine and report median times |
| `make regenerate` | Rewrite the four JSONL files and `SHA256SUMS` |
| `make clean` | Remove the two local executables |

[Polynomial checks](scripts/identities.py) compare all coefficients in 27 identities after clearing denominators. The [rational verifier](scripts/verify.py) and [rounding verifier](scripts/verify_drift.py) import no generator code. Each field in every record is mutated and must fail verification independently of its checksum.

| Data | Coverage |
| --- | --- |
| [DDPM](data/ddpm.jsonl) | 94 steps in five schedules, 89 finite posterior KL terms |
| [DDIM](data/ddim.jsonl) | 107 states, 2,234 step pairs in both directions, 972 round trips |
| [Terminal](data/terminal.jsonl) | 14 leakage, amplification and singularity cases |
| [Drift](data/drift.jsonl) | 16 checkpoints over two independent 1,000-step replays |

## Forward process and posterior

Let $\alpha_t=1-\beta_t$ with $0<\beta_t<1$, $\bar\alpha_0=1$ and $\bar\alpha_t=\alpha_t\bar\alpha_{t-1}$. For the amplitude tables, take increasing rational $u_t$ in $(0,1)$ and set

$$
a_t=\frac{1-u_t^2}{1+u_t^2},\qquad b_t=\frac{2u_t}{1+u_t^2},\qquad
\bar\alpha_t=a_t^2,\quad 1-\bar\alpha_t=b_t^2.
$$

Every amplitude in these tables is rational. General rational variances need not have rational square roots. Variance-only tests work with squares throughout.

Write $p=a_{t-1}$, $r=a_t/p$, $U=1-p^2$, $B=\beta_t$ and $V=1-a_t^2$. Then $r^2=\alpha_t$ and $V=r^2U+B$. Completing the square in the [DDPM](https://arxiv.org/abs/2006.11239) transition gives

$$
q(x_{t-1}\mid x_t,x_0)=\mathcal N(m,hI),\qquad
m=\frac{pB x_0+rU x_t}{V},\qquad h=\frac{UB}{V}.
$$

The independent check uses the covariance $rU$ and conditional variance $U-(rU)^2/V$. Substituting $x_t=a_t x_0$ gives $m=p x_0$. Step one is a point mass at $x_0$. For $t\ge2$,

$$
h^{-1}=U^{-1}+r^2/B,\qquad B-h=\frac{p^2 B^2}{V}>0,\qquad
\mathrm{SNR}_{t-1}-\mathrm{SNR}_t=\frac{p^2 B}{UV}>0.
$$

Here $h>0$ and $\mathrm{SNR}_t=\bar\alpha_t/V$. The clean state has infinite SNR.

For a reverse Gaussian of variance $sI$ and mean error induced by noise error $\delta$, the per-coordinate ELBO divergence is

$$
D_{\rm KL}(q\Vert p_{\rm rev})=\frac{h/s-1+\log(s/h)}{2}
+\frac{B^2\delta^2}{2sr^2V}.
$$

The table stores the rational constant, variance ratio, log argument and error coefficient for $s=B$. For $s=h$ the log vanishes and `matched_eps` gives the remaining coefficient. Logarithms stay symbolic. Undefined first-step terms are `null`.

## Deterministic oracle transport

Fix $x_0$ and a single $\epsilon$ throughout the path. With $x_t=a_t x_0+b_t\epsilon$, the [DDIM](https://arxiv.org/abs/2010.02502) update at zero stochastic variance is

$$
x_s=a_s\frac{x_t-b_t\epsilon}{a_t}+b_s\epsilon
   =a_s x_0+b_s\epsilon .
$$

This holds for every stride with $a_t>0$. An $x_0$ oracle recovers $\epsilon=(x_t-a_t x_0)/b_t$ for $b_t>0$. The forward leg supplies the noise at the clean state. The verifier replays every subsequence on paths of at most ten steps and every constant stride on the 64-step path, always including both endpoints.

For a smooth interpolation on $0<a<1$, the conditional Gaussian score is $-(x-a x_0)/b^2$. The variance-preserving probability-flow equation in the coordinate $a$ is $a b^2\,dx/da=b^2x-(x-a x_0)$. The path above solves it since $dx/da=x_0-a\epsilon/b$. Exact inversion here assumes oracle information. Learned scores and unconditional probability flows fall outside the claim.

The [velocity parameterization](https://arxiv.org/abs/2202.00512) uses $v_t=a_t\epsilon-b_t x_0$. The rotation has determinant $a_t^2+b_t^2=1$, so its transpose recovers

$$
x_0=a_t x_t-b_t v_t,\qquad \epsilon=b_t x_t+a_t v_t.
$$

At $(a_T,b_T)=(0,1)$, $x_T=\epsilon$ and $x_0=-v_T$. Noise inversion yields $0/0$ even with perfect noise. The terminal observation alone cannot identify $x_0$. For positive $a$, an additive noise error gives $\delta x_0=-(b/a)\delta\epsilon$. Choosing $u=(n-1)/n$ gives $b/a=2n(n-1)/(2n-1)>n-1$ for $n>1$. Velocity error gives $\delta x_0=-b\delta v$ with gain at most one, including the endpoint.

## Terminal signal and rescaling

Write $a=a_T$, $b=b_T$. For fixed $x_0$ and **any coupling** of standard Gaussian vectors $\epsilon,Z$ in $d$ dimensions,

$$
\mathbb E\|a x_0+b\epsilon-Z\|^2
=a^2\|x_0\|^2+d(1-b)^2+b\,\mathbb E\|\epsilon-Z\|^2.
$$

Setting $Z=\epsilon$ attains the minimum. The signal term is strictly positive for $a>0$ and $x_0\ne0$. For $x_0=(1,-2,3)$ it is $7/128$ at $\bar\alpha_T=1/256$ and $7/50$ at $1/100$. Both examples have irrational $b$, so the table records only quantities determined rationally and leaves amplitude-dependent fields `null`.

The population mean shift is $a\mu_0$ and can vanish. For example, independent standard Gaussian data and noise yield a standard Gaussian marginal for every $a$. The conditional bound concerns terminal distributions. It gives no universal lower bound on final sample error.

Both affine rescalings use $t=1,\ldots,T$ and keep the clean index $0$ separate. The normalized version $c_t=(a_t-a_T)/(a_1-a_T)$ repeats the clean state at step one. [Lin et al., WACV 2024, Algorithm 1](https://arxiv.org/pdf/2305.08891) use $a_1c_t$ to preserve the first amplitude. Both set the final $\beta$ to one, outside the strict interior schedule, and eliminate the terminal distribution gap. Rescaling enforces this endpoint. Velocity prediction keeps its inverse finite.

Affine rescaling need not preserve rational noise amplitudes. The `bridge` schedule uses $u=(8/49,8/31,8/9)$ so both variants admit exact rotations at every step. The other rescaled schedules certify signal and noise variance directly.

## Floating-point witnesses

With $\beta=1/10000$, the exact product is $(9999/10000)^t$. The [generator](scripts/generate_drift.py) rounds each operation to nearest with ties to even. The verifier independently searches adjacent encodings using integer subnormal units. Hex strings encode bits, and `_ppb` fields give the floor of $10^9$ times relative error.

* In binary16, $1-\beta$ rounds to one. The cumulative noise variance is zero and the direct posterior is undefined. Supplying correctly rounded variance complements separately isolates multiplication underflow at steps 2 and 3. The computed posterior is zero there, while the exact step-2 value is $1/19999$.
* In binary32, the final product is `3f67a22a` and the posterior is `38d1840d`. Their errors are $-16265$ and $176$ parts per billion respectively. Both differ from rounding the exact results once.

## Native verification

The [C11 engine](native/verify.c) tests all 276 ordered skips between 24 circle points on 16 signed input pairs. Runtime CPU checks select the available implementations. Each engine checks 15 columns against a direct integer oracle, 32 guarded spans and 84 mutations. A reserved `INT64_MIN` marks the 368 undefined reverse noise steps.

For points $(A,B)/D$ and $(P,Q)/R$, the closure numerator is $P^2B^2+(R^2A^2-P^2D^2)-A^2Q^2$. The leakage numerator is $(R x_t-Q\epsilon)^2$, compared with $P^2x_0^2$. Inverse rotations carry scales $D^2$ and $R^2$. Forward and reverse velocity transport carry scales $D^2R$ and $R^2D$.

[Vector kernels](native/simd.inc) use signed widening multiplication into 64-bit lanes. With denominators at most 65 and inputs bounded by 100,000, every multiplicand fits within $4\cdot65^2\cdot100000=1690000000$. Final products and sums fit in signed 64 bits. The benchmark disables automatic vectorization, rotates engine order and reports the median of 11 rounds of 256 batches. Times depend on the host.

Licensed under [Apache-2.0](LICENSE).
