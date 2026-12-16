# Calibration curvature and residual injection

[The profiler](fisher.py) opens the checkpoint, six fixed streams and one calibration token array. It pins the array contents and records each payload digest in [the profile](results/fisher.json). No validation or test loss enters these scores. Recompute with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 -I -B -W error fisher.py` in the offline environment after building the streams.

## Three estimates per projection

Let $T=4096$ be the number of positions and $N=4064$ the number of next-token labels. For each dense projection let $z_t$ be its output, $x_t$ its input in the signed orthogonal basis, and $g_t$ the derivative of the **sum** of calibration negative log likelihoods with respect to $z_t$. Last positions have zero loss. Earlier keys and values can receive gradients from subsequent losses in the same window. With $D$ the candidate minus reference weights in this basis, define $d_t = D x_t$, $G_o = \sum_t g_{to}^2/N$ and $H = \sum_t x_t x_t^\top/T$. For each of the three tiers, the arrays store

* `diagonal` as $\frac12 \sum_{oi} G_o D_{oi}^2 H_{ii}$.
* `fisher` as $\frac12 \sum_o G_o (D H D^\top)_{oo}$, retaining the full input Gram. The implementation computes the diagonal directly from the mean squared $d_t$.
* `coupled` as $\frac1{2N} \sum_{to} g_{to}^2 d_{to}^2$, retaining the association between the output gradient and the error at the **same** position. An extreme input with weak downstream leverage need not receive the same allocation as one with a large gradient.

Each row follows wire tier order. The `scalar_` prefix denotes the byte-matched scalar payloads. The unweighted mean of $d_{to}^2$ appears as `mse`. The forward pass writes block inputs to temporary scratch files. During the reverse pass each block and its attention probabilities are recomputed once. Only a single window of logits is needed at the output head. Centered directional differences check derivatives of full-width blocks at three depths, using seven synthetic positions in double precision.

These are empirical Fisher **proxies**. Squared gradients of an aggregate loss contain cross-label terms. The estimates drop correlations between output coordinates, between positions and between projections. They ignore the first-order loss shift and higher derivatives. Optimizing their additive sum does not guarantee the lowest joint loss. The calibration-only procedure avoids fitting decisions to validation labels but cannot establish generalization to other corpora.

## Testing the mechanism

The gated feed-forward branch forms $p=\operatorname{SiLU}(a)\odot b$ and produces $r'=r+Wp$. The derivative of $r'$ with respect to the down projection's output is exactly the identity. An additive perturbation $D p$ reaches the residual before further normalization. Gate and up errors instead enter through $W\operatorname{diag}(b\odot\operatorname{SiLU}'(a))$ and $W\operatorname{diag}(\operatorname{SiLU}(a))$. The attention output also has a direct residual path, so injection by itself cannot explain a difference between these two branches. Downstream residual blocks and normalization are represented in $g$.

A large fourth moment indicates concentration. For fixed weights, unweighted expected squared output error depends only on the input **second** moment through $\operatorname{tr}(D H D^\top)$. The fourth moment alone cannot establish causality. The profile records centered Pearson kurtosis and the share of squared activation energy in the largest absolute 0.1% of entries before rotation, pooled within each matrix across all positions. It records both factors of the product separately. As a local intervention, clamp the attention output and down inputs at their own absolute 99.9th percentiles using the smallest entry among the top $\lceil0.001Tk\rceil$ magnitudes for width $k$. Recompute the lowest-tier error on each clamped input with the same weight difference and original gradients. This controls for payload changes but does not predict the perplexity of a network with clipped activations.

## What the calibration data show

The first two columns are medians over 30 blocks. Tail share measures the largest 0.1% of entries. Score columns are sums over the same blocks for the lattice streams in tier order 0, 1, 2. They are local quadratic estimates, so comparison with a measured change in loss requires a separate experiment.

| Projection | Kurtosis | Tail share | Diagonal 0 | Full Gram 0 | Coupled 0 | Coupled 1 | Coupled 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| q | 145.27 | 31.18% | 0.20065 | 0.01947 | 0.02069 | 0.01999 | 0.00636 |
| k | 145.27 | 31.18% | 0.38829 | 0.03878 | 0.03015 | 0.02775 | 0.00784 |
| v | 145.27 | 31.18% | 2.62969 | 0.26946 | 0.07594 | 0.06886 | 0.02348 |
| o | 22.03 | 9.28% | 0.26494 | 0.03195 | 0.03345 | 0.02877 | 0.00901 |
| gate | 29.15 | 11.97% | 0.47139 | 0.09252 | 0.12212 | 0.11107 | 0.03435 |
| up | 29.15 | 11.97% | 1.23831 | 0.19613 | 0.19671 | 0.19025 | 0.05153 |
| down | 180.64 | 21.85% | 21.78592 | 0.13994 | 0.14502 | 0.12999 | 0.04040 |

The product has higher kurtosis than either factor in all 30 layers. Median kurtosis is 15.90 for the activated gate and 4.47 for the up output. The median ratio of tier-0 output error power to incoming residual power is 0.00018354 for down and 0.00002373 for attention output. The shared direct path therefore transmits errors of very different relative sizes.

Dropping off-diagonal input correlations inflates the tier-0 down estimate by about 156 times. The coupled proxy ranks **up** above **down** in this palette. Its two largest individual gains from upgrading tier 0 to 2 are up in layers 29 and 27. The k, q and v inputs are identical within each block but yield different sensitivities. These contrasts explain why a rule based on a single family's kurtosis can misallocate bits.

Clipping reduces local coupled error in 21 of 30 down matrices yet increases its sum from 0.14502 to 0.29086. Layers 11, 28 and 29 contribute increases of 0.07628, 0.04255 and 0.02563. Layer 11 concentrates 99.943% of its input energy in the largest 0.1% of entries. Coordinate clipping can disrupt cancellation between columns of the fitted error matrix. For attention output the corresponding sum barely changes, from 0.03345 to 0.03333. The result supports heterogeneous error exposure and argues against a universal clipping rule.
