# Gradient accumulation across microbatches

For a token-mean objective, accumulate **sums of active-token gradients**, then divide once by the active-token count over the entire update. Averaging local means gives each microbatch equal influence. A single short completion can reverse the update.

| Active tokens | Mean gradient | Naive weight per token | Correct weight per token |
|---:|---:|---:|---:|
| 1 | 3 | 1/2 | 1/10 |
| 9 | −1 | 1/18 | 1/10 |

The naive gradient is `1`. The global gradient is `−3/5`. A step of size $\eta>0$ along the negative naive gradient increases the corresponding linear loss by $3\eta/5$. For a differentiable loss the negative dot product gives a positive directional derivative, so sufficiently small steps in that direction ascend.

## Reproduce

Run `make check` on Linux with Python 3.10+, Make, `sha256sum` and a C11 compiler supporting the flags in the [Makefile](Makefile), ASan and UBSan. The Python programs use only the standard library. The check runs serially with `OMP_NUM_THREADS=1`.

| Command | Work |
|---|---|
| `make integrity` | Check the complete JSONL file list and digests against [SHA256SUMS](SHA256SUMS) |
| `make python` | Regenerate into `build/`, compare bytes and verify in `-I -B`, `-I -O -B` and `-I -B -W error` |
| `make mutants` | Inject 7 Python and 10 C arithmetic defects into disposable source copies and require specific failures |
| `make sanitize` | Run the native tests with address and undefined-behavior sanitizers |
| `make bench` | Verify all available paths, then time the fused integer kernels |
| `make regenerate` | Explicitly replace the committed fixtures and manifest |

`make check` runs the first five targets. Each producer and its verifier have separate implementations with no shared project imports. The native reference and kernels use their own deterministic inputs. All reported residuals use exact arithmetic except the explicitly rounded binary32 traces.

## Why accumulation works

Keep the parameters and each token's gradient fixed across partitions. Use the same token contexts, masks and randomness. Apply clipping and the optimizer step once per complete update. Let $S_m$ be the sum over the $n_m$ supervised tokens in part $m$, let $N=\sum_m n_m>0$, and write $\bar g_m=S_m/n_m$ for nonempty parts.

$$
g=\frac{1}{N}\sum_m S_m
 =\sum_{m:\,n_m>0}\frac{n_m}{N}\bar g_m .
$$

Every active token has coefficient $(n_m/N)/n_m=1/N$. Disjoint coverage therefore proves invariance under any cuts or permutations. Equal counts give $n_m/N=1/M$. If a collective **averages** unnormalized sums across $R$ ranks, multiply that result by $R/N$ with the globally summed count. A sum collective needs only $1/N$.

For masked SFT, count supervised targets after any shift and ignore labels equal to `-100`. A prompt-only part adds the zero vector. Its local mean is undefined. Rational division raises `ZeroDivisionError` and nontrapping IEEE arithmetic produces NaN for `0/0`. If the whole update has zero active tokens, skip it. For DPO or RL, first identify the objective's averaging unit. A mean over pairs or trajectories needs pair or trajectory counts and intact loss terms.

### Bias of local means

For positive counts, the naive per-token weight relative to the correct one is $N/(Mn_m)$. It exceeds one below the mean count and falls below one above it. The exact error is

$$
\Delta=\frac{1}{M}\sum_m\bar g_m-g
=\frac{1}{MN}\sum_{a<b}(n_b-n_a)(\bar g_a-\bar g_b).
$$

In the pair sum the coefficient of $\bar g_a$ is $\sum_{b\ne a}(n_b-n_a)=N-Mn_a$. Dividing by $MN$ gives $1/M-n_a/N$, proving the identity in every coordinate. Unequal counts permit bias. Equal means or cancellation between terms can still give zero.

[Gradient records](data/gradients.jsonl) encode each token as `[label, denominator, numerator_0, ...]`. Parts list zero-based indices, including masked positions. Undefined fields use `null`. The integer producer clears denominators. The [rational verifier](verify_gradients.py) computes the baseline in original token order, checks exact coverage and reconstructs the pair sum.

- 384 partitions of 27 batches cover $M\in\{1,2,4,8,16\}$, including all 44 allowed contiguous splits of eight tokens.
- 80 equal-count and 5 unequal-count controls have zero bias. 290 partitions have nonzero bias, including 21 negative dot products. Nine partitions contain 21 empty active sets.
- A separate coefficient test covers 660 more count tuples, including counts above $10^{80}$.

### Clipping order

For Euclidean clipping to radius $C>0$, take $a u$ and $-b u$ with $\|u\|=1$ and $a>b>C$. Clipping first gives mean zero. Clipping the mean gives $\min(C,(a-b)/2)u\ne0$. With $C=1$ and scalar gradients `(3, −2)` the results are `0` and `1/2`.

Partial cancellation alone does not force inequality for larger sets. With `(2, 2, 2, −4)` and $C=1$, every norm exceeds the limit and both orders yield `1/2`. The [edge cases](data/edges.jsonl) include 50 strict differences and 39 equality controls.

## Normalization domains

[Six rational tensors](data/norms.jsonl) of shape $16\times4$ each have a fixed upstream derivative $U$ and affine map $Y=\gamma\hat X+\beta$. The fixtures use population moments, zero epsilon and positive rational normalization scales. The verifier squares each candidate root to check exactness. The affine derivatives are

$$
\partial_{\gamma_j}L=\sum_i U_{ij}\hat X_{ij},\qquad
\partial_{\beta_j}L=\sum_i U_{ij}.
$$

The producer uses closed-form moments and unit differences of the linear probe $\sum U_{ij}Y_{ij}$. Those differences are exact because the probe is affine in each parameter. The [verifier](verify_norms.py) reconstructs moments from the entries and sums the analytic gradients over parts.

| Normalization | Reduction domain | Comparisons against one batch at 2, 4 and 8 parts |
|---|---|---|
| LayerNorm | Each row, centered | 18 exact matches |
| RMSNorm | Each row, uncentered | 18 exact matches |
| GroupNorm | Adjacent feature pairs within each row | 18 exact matches |
| Training BatchNorm | Each column across local rows | 18 changed outputs and scale gradients |

Row-local statistics depend only on that row, so splitting preserves both the output and every derivative summand. The shift gradient stays fixed in all four tests. In the first BatchNorm example at two parts the absolute residuals sum to `896/25` for the output and `582593/7500` for the scale gradient.

BatchNorm can agree when local moments coincide. In general, pool the full effective batch before normalizing. For local population variances $v_m$ and means $\mu_m$, the pooled variance is $\sum_m (n_m/N)(v_m+(\mu_m-\mu)^2)$. This restores all 18 comparisons. Synchronizing only simultaneous ranks can still omit other accumulation steps.

## Binary32 drift

At `10000000` the spacing is one, so adding `0.1` rounds back to the buffer value. The 64- and 128-term cancellation traces lose totals of 6 and 12 in forward order. Reordering the large opposite terms changes the result. Integer tenths recover the exact decimal sums. Kahan summation also recovers them in these examples, but loses the unit in `(100000000, 1, −100000000)`.

The producer rounds each operation through binary32 packing. The [independent replay](verify_edges.py) uses rational arithmetic and ties-to-even rounding for normal numbers and zero. Trace pairs hold hexadecimal words for ordinary and compensated sums. A [C probe](tests/ieee.c) checks absorption and invalid zero division on systems advertising IEC 60559 arithmetic.

## Native verification and timing

Each lane holds a four-coordinate experiment. The [reference](native/reference.c) validates membership and bounds, then visits tokens in original order. The [kernels](native/kernel.inc) traverse partitions. Scalar, AVX2 and AVX-512F use one, four and eight signed 64-bit lanes. Runtime CPU checks select supported functions, with scalar tails. The SIMD paths use signed 32-by-32 products widened to 64 bits.

For $L=\operatorname{lcm}(1,\ldots,16)=720720$, set $W=L\sum_m\bar g_m$ and $S=\sum_m S_m$. The engines compare weighted sums to $LS$, the pair formula to $NW-MLS=LMN\Delta$, and the sign of $W\cdot S$ to the sign of the gradient dot product. They also check row variances, second moments, group variances and $n_m^2N^2(v_m-v)$ for each batch column.

Inputs satisfy $M\le16$, $1\le n_m\le16$, $N\le256$ and $|x|\le32$. Each coordinate of $W$ is bounded by $16L\cdot32$. A scaled column variance is at most $256^2\cdot32^2$. Both fit signed 32 bits. Even the dot product is bounded by $4(16L\cdot32)(256\cdot32)<2^{45}$.

There are 200 partition plans and 8,505 lane trials. Each available path must match the reference bit for bit. The in-process checks reject 610 Python corruptions per mode and 10 invalid native inputs plus 24 corruptions per native path. Source mutation tests run separately.

The benchmark rotates path order over nine rounds of 256 calls on the same 64-lane input with 16 parts and 151 tokens. It reports median time per call and speedup over scalar with automatic vectorization disabled. Timing excludes generation and reference computation. These measurements apply to this integer kernel only.

[Apache-2.0](LICENSE)
