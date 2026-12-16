# FP8 delayed scaling and the amax history

A single large gradient can change which small gradients survive long after it has disappeared. A scale chosen from the last five maxima still sees a spike on the fifth quiet step. On the sixth, the same input can go from zero to an exactly representable normal number.

[The certificates](certificates/scaling.json) follow that change through the history buffer. They record whether a magnitude exceeded the largest finite value before rounding and whether it still exceeded it afterwards. The stored byte alone can hide the difference. For instance, 464 converts to 448 in E4M3 even with saturation disabled.

## What the margin buys

Let $A_t$ be the largest absolute entry at step $t$, $P_t$ the largest of the last $H$ such observations through $t$, and $M$ the FP8 maximum. For a non-zero history and an integer margin $m \geq 0$, the multiplier for the next step is

$$
s_{t+1}=\frac{M}{2^m P_t}.
$$

If $A_{t+1} \leq 2^m P_t$, every scaled magnitude is at most $M$. Equality is safe. The next observation enters the ring **after** conversion, so it cannot protect itself.

Take E4M3 with a previous maximum of 7 and a new magnitude of 10.

| Margin | Multiplier | Scaled magnitude | Saturating | Non-saturating |
| --- | ---: | ---: | ---: | ---: |
| 0 | 64 | 640 | 448 | NaN |
| 1 | 32 | 320 | 320 | 320 |

The extra bit of headroom doubles the spacing between subnormal values in the original units. A spike of $2^k$ times the usual maximum has the same effect as adding $k$ margin bits for the next $H$ steps, provided the maximum returns to its usual level. Normal values that stay normal retain their significand precision.

## Where small gradients disappear

With a history maximum of 4,096 from one outlier and no margin, the E4M3 multiplier is $7/64$. The first positive lattice point in the original units is $1/56$. The decision between zero and that point falls halfway between them, and zero wins the tie.

**The exact zero threshold is $1/112$.** The magnitude $3/224$ lies below $1/56$ and survives. The distinction matters when estimating how many gradients have been lost.

In the four blocks of 128 entries in the certificate, all 511 small entries round to signed zero with one scale for the tensor. Giving each block its own scale preserves all 384 entries in the three blocks without the outlier. Their scaled magnitudes are in the normal range and the largest relative error is exactly $1/17$. The 127 small entries that share the outlier's block still disappear.

## Checking the result

The [lattice tables](certificates/lattice.json) cover all 256 encodings of each format and the immediate neighbours of every rounding tie. The [verification notes](VERIFICATION.md) give the proofs, two binary32 reciprocal counterexamples, the input layouts and the commands for reproducing the checks.

The `check` target compares an independent rational oracle with scalar C11, AVX2 and AVX-512F, then times the three conversion kernels on the same inputs. It generates every input locally with `WEIGHTS=0`. The full run requires both vector instruction sets. The `oracle` target runs independently with the Python standard library.

[Apache-2.0 licence](LICENSE)
