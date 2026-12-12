# Token merging, proportional attention and pruning

Two identical tokens can be merged with zero reconstruction error and still change the attention output. Give three tokens equal logits and values $(1,1,0)$. The first two account for $2/3$ of the probability. Replace them by one token of size two and the output stays at $2/3$. Forget its size and the output falls to $1/2$.

[The certificates](certificates) trace what changes when bipartite soft matching chooses the pairs, when a later layer sees a different partition, and when rounding changes the choice itself. All inputs are constructed here. `WEIGHTS=0`.

## What survives a merge

With $N$ unit tokens, the even and odd sets have sizes $\lceil N/2\rceil$ and $\lfloor N/2\rfloor$. For a non-empty odd side, each even token nominates its closest odd token by cosine. Selecting the best $r$ nominations leaves $N-r$ tokens even if several choose the same destination. Taking size-weighted means preserves total size $N$ and the sum of the original vectors.

The quadratic part of attention retains $(N-r)^2/N^2$ of its work. When the merges happen matters too. Two schedules on the same five inputs both finish with two tokens, but one spends $13/50$ of the original two-layer budget and the other spends $2/5$. The final groups differ, and their squared reconstruction errors are $11/6$ and $3$. The weighted mean of a fixed group is associative.

| Question | Exact witness |
| --- | --- |
| Can the split hide the best pair? | Both copies of $(1,0)$ land on the even side. Every available merge costs 1 when $(0,1)$ is the sole odd token. |
| Does the highest cosine minimise squared error? | The winning edge costs $81/2$. Another legal edge costs $1/2$. |
| When does pruning cost more? | Reconstructing a discarded token by its neighbour costs strictly more than using their centroid whenever the vectors differ. |
| Can rounding change the selected edge? | [Three vectors](certificates/rounding.json) give a strict reversal in both binary16 and binary32. Rounding just the completed scores gives a tie in each format. |

[Proofs and worked examples](PROOFS.md) give the tie rules, the variance identity and the hypotheses for proportional attention. The attention equality is bit-exact in the cleared rational representation. Floating-point reductions can depend on evaluation order.

## Reproduction

The [default build target](Makefile) is `check`. It regenerates all three certificates and their [checksums](SHA256SUMS), replays the mathematics independently, tests damaged inputs and source mutations, then times the native verifier. [Build instructions and table layout](VERIFICATION.md) include the requirements and the scope of the timings.

One pass checks 65,551 matching and attention problems and 4,099 cosine calculations. Each engine compares 1,917,375 output words against the exact oracle. The scalar reader also reconstructs 256 cascades from their initial tokens and schedules.

| Engine | Median CPU time per pass | Speed relative to scalar |
| --- | ---: | ---: |
| Scalar C11 | 2.757 ms | 1.00× |
| AVX2 | 0.554 ms | 4.98× |
| AVX-512F | 0.337 ms | 8.19× |

These are measurements from one x86-64 run with one thread and seven trials of 64 passes each. The timings cover verification of the two resident tables. Data generation, file handling and cascade replay sit outside the timed region.

[Apache-2.0 licence](LICENSE)
