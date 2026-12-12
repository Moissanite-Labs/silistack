# Which weights should get the next byte?

The experiment holds a tied 49,152 by 576 table and 61 normalization vectors fixed in FP32. The 30 decoder blocks contain 106,168,320 projection weights. Query and output are 576 by 576, key and value are 192 by 576, gate and up are 1,536 by 576 and down is 576 by 1,536. A value upgrade can buy a substantial change in loss for one eighth the weight count of a down upgrade.

## Storage

A mixed file starts with 210 bytes, one tag per projection in increasing layer order and then query, key, value, output, gate, up, down. No alignment gaps, end markers, offsets or other per-file parameters are required. The loader API chooses lattice or scalar. Let a matrix have shape $m\times k$.

| Tag | Code bytes | Binary16 scale bytes | Matrix rate excluding tag |
|---|---:|---:|---:|
| 0 | $mk/4$ | $4m$ | $2+32/k$ |
| 1 | $mk/4$ | $mk/32$ | 2.25 |
| 2 | $3mk/8$ | $mk/32$ | 3.25 |

The first tag gives two groups per row, hence 2.05556 at width 576 and 2.02083 at width 1,536. Using it everywhere averages 2.046875 before tags. The fixed tag vector costs 0.00001582 bpw. Rates include packed signs and cosets. Total model bytes add 113,386,752 for the tied table counted once and the gains. This excludes program text, deterministic transforms, transient loader buffers, calibration artifacts, activations and KV cache.

Input rotation uses a signed, normalized Sylvester transform in 128-wide blocks with a final 64-wide block for width 576. The signs use the fixed PCG64 stream seeded by 20261211 plus 16 times depth plus input-source index. Query, key and value share index 0, output uses 3, gate and up use 4, and down uses 6. Both input and weights receive the same orthogonal transform. No learned sign vector is stored.

## Finite lattice codes

For tags 0 and 1 each octet selects one of 256 permutations of magnitude patterns and one byte of signs. Magnitudes are 2, 6 and 10. The allowed counts of tens and sixes are (0,0 through 4), (0,8), (1,0 or 1) and (2,0). Enumerate vectors lexicographically and flip the last sign if needed to make their sum a multiple of eight. Let $s$ be the parity of the sign byte. XOR its top bit with $s$, apply the resulting signs from the lowest bit up and add $2s-1$ in every coordinate. The even number of sign flips preserves the sum condition. Eight ranks followed by eight sign bytes store 64 weights in row order. The runtime [recodes these ranks bijectively](native/README.md) for table-free arithmetic.

Tag 2 uses a [punctured parity bit](high/README.md). It buys one extra bit per weight over tag 1. All tiers write matrix codes first, then little-endian half scales times 32, in row order. The scalar controls replace octets by independent little-endian two-bit levels $2n-3$ or three-bit levels $2n-7$ and pay identical scale overhead at each tag.

## Calibration fitting

The [lower](low/README.md) and [higher](high/README.md) fitters both factor the rotated empirical input second moment plus a ridge of 0.0001. For Cholesky factor $C$ let $B$ collect its diagonal eight-column blocks. Strictly lower triangular $F=CB^{-1}-I$ propagates the unencoded residual of the already fitted suffix. The reverse octet sweep targets $W_j+\sum_{i>j}(W_i-Q_i)F_{ij}$. Each row then fits its disjoint scale directions jointly by a regularized least-squares solve. Conditional octet proposals with other coordinates fixed must decrease the quadratic. Both lower tiers use one conditional revisit and the upper uses two.

The [profiler](FISHER.md) differentiates calibration label loss, rematerializing each block. For all three lattice candidates the validation alternative instead replaces one matrix, starts at the exact saved FP32 prefix, and propagates through all remaining layers. It scores every label against all 49,152 logits. The signed sensitivity is the change in average natural-log loss from the same evaluator's unmodified model. This is a full intervention, subject to floating-point error. The parallel implementation uses FP32 block arithmetic with fused operations, a fixed transformed weight and vectorized exponentials. [Cross-checks](results/crosscheck.json) compare it with the NumPy likelihood path at three depths.

## Discrete constrained optimization

Write $d_{jt}$ for the chosen individual sensitivity and $c_{jt}$ for matrix bytes. For an integer byte cap $L=\lfloor bW/8\rfloor$ the relaxed price rule selects the smallest $d_{jt}+\lambda c_{jt}$ independently for each $j$. The function

$$g(\lambda)=210\lambda-\lambda L+\sum_j\min_t(d_{jt}+\lambda c_{jt})$$

is a lower bound for nonnegative prices. Bisection locates a price crossing. Indivisible matrices can leave a gap. The [solver](solver.py) subtracts all tag-0 costs and the header and divides the remaining byte increments by their GCD, 384. It computes

$$V_j(u)=\min_t(V_{j-1}(u-a_{jt})+\mathrm{round}(10^{15}d_{jt})),$$

where $a_{jt}=(c_{jt}-c_{j0})/384$. Only state zero is initially reachable. Backtracking from the least-cost objective across feasible terminal states is exact for these integerized scores. Ties favor fewer bytes then the lower tag at the latest differing matrix. Scalar controls backtrack from the exact byte count spent by the corresponding calibration lattice allocation. The sum of rounding errors is bounded by $210/(2\cdot10^{15})$ nats per allocation. The verifier independently recomputes the optimal costs. This argument applies only to the additive surrogate. Interactions and subsequent scale fitting change the joint model.

## After allocation

Each original mixed arm then uses one identical pass through 32 calibration windows in seed-37 permutation order. The optimizer minimizes forward KL from the full unquantized teacher over all 128 logits per window. It changes only relative scale offsets. Adam uses moments 0.9 and 0.98, epsilon $10^{-8}$ and cosine decay from a multiplier of one toward 0.1. Initial rates for tags 0, 1, 2 are 0.007, 0.0045 and 0.003. The exploratory R225 repeat halves each rate. Updates are bounded at ±12%. The fitting pass stores integer codes and rematerializes individual projections during reverse differentiation. Registration checks every code byte against the starting stream and charges the rounded final scales.

## Scope

The labels cover 32 windows from a single held-out split. Existing aggregate baseline scores on this same split were known in advance. Paired resampling treats windows as exchangeable, so dependence across windows can weaken its interpretation. The validation allocation can exploit random negative changes in loss. Allocation without validation labels tests one transfer to held-out data. It cannot prove generalization across corpora or models. Native parity concerns a separate A8 decode path. All perplexities use FP32 activations.
