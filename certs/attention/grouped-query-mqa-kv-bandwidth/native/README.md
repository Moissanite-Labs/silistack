# Integer kernels

The executable generates its own inputs with a fixed unsigned stream. It
resets the stream for each backend. The default run verifies scalar and
every SIMD path supported by the host. On x86, target attributes isolate
AVX2 and AVX-512F and CPU feature checks select the callable functions.
Define `SCALAR_ONLY` at compile time to exercise the portable fallback.

`kernels.h` specializes four loops for one, four or eight signed 64-bit
lanes. Each SIMD loop handles any remaining elements with the scalar
kernel. `reference()` in `engine.c` computes independent expected arrays.
Every output is compared byte for byte, including the sentinel values
outside the active region.

- **Shared and replicated dots.** For each of three batch items, a group
  of 1–8 queries uses one key matrix. A lane represents a context position.
  The shared kernel loads a key block once per feature and uses it across
  the group. The replicated kernel reads separate physical copies. The
  reference reads the original keys and sums in reverse feature order.
- **Roofline.** Each lane represents a separate shape and peak ratio
  `p/q`. The kernel returns FLOPs `F`, bytes `M`, the intensity pair
  `(2g,b)` and the signed ridge residual `Fq − Mp`. The reference obtains
  the numerator from `Fb/M`, checks exact divisibility by cross multiplication
  and compares the residual sign with that of `2gq − bp`.
- **Centroid.** Each lane contains a group of six-entry matrices. To avoid
  rounding fractional means, multiply the loss, minimum and gap by `g`.
  For each coordinate with values `xᵢ` and candidate `y`, the scaled minimum
  is `g Σxᵢ² − (Σxᵢ)²` and the scaled gap is `(Σxᵢ − gy)²`. The reference
  sums squared distances over unordered head pairs to obtain the scaled
  minimum and subtracts it from `g Σ(xᵢ − y)²` to obtain the scaled gap.

## Integer bounds

Storage, products and sums use 64 bits. Both SIMD instruction sets can
widen signed 32-bit factors to 64-bit products. These kernels use the low
32 bits of each lane for that operation. The generated domains guarantee
that all multiplicands fit, including intermediate factors.

| Kernel | Bounds |
| --- | --- |
| Dots | Features have magnitude at most 2²⁰. At most 97 terms give absolute partial sums below 2⁴⁷. |
| Roofline | `BSd ≤ 16·131072·512 = 2³⁰`, `H ≤ 256`, `G ≤ 32`, `b ≤ 4`, `p ≤ 1024`, `q ≤ 32`. The kernel forms `4Hq − 2Gbp` before multiplying by volume. Its magnitude is at most 2¹⁸, so the residual fits within ±2⁴⁸. |
| Centroid | Each entry has magnitude at most 8191. The largest error sum used as a factor is at most `8·16382² < 2³¹`. The absolute bias per coordinate is below 2¹⁷. Each scaled matrix loss, minimum or gap is below 2³⁷. |

The verifier includes exact ties, both ridge signs, extreme products,
distinct heads with a zero gap, and partial vectors. For each profile it
flips a low and a high bit separately in each of ten output fields. It
also changes one input to each of the four kernels after computing the
reference, checks for rejection, restores the input and verifies recovery.
It checks the exact perturbation of every dot. Changing the shared key
must affect the entire group. Changing one copy must affect that head alone.
That gives 24 injections per profile and 216 per backend.

## Timing

`--bench` runs verification first. The final profile has three groups
across the batch, eight queries per group, 64 features, 256 context
positions, and 2,048 independent roofline and matrix rows. Replication
and data generation finish before the timer starts.

The driver doubles repetitions until a sample consumes at least 4 ms
of process CPU time, then reports the median of seven samples in
nanoseconds per batch. It checks results between samples and divides
each scalar median by the corresponding backend median. These are
single-process kernel timings on reused arrays. They do not measure
end-to-end decode latency or sustained memory bandwidth.
