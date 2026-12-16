# Exact certificates for contrastive learning on the sphere

On the unit sphere a centred square and a regular tetrahedron have the
same sum of pairwise inner products. Only the tetrahedron minimises the
largest inner product.
That distinction matters when a single number is used to judge how evenly
a batch covers the sphere.

This repository gives **10 theorem certificates and 8 counterexamples** for
spherical embeddings, contrastive InfoNCE and small temperatures. The
[proofs](PROOFS.md) derive the general results. The [certificates](certificates)
supply finite witnesses that can be checked using integers and rational
numbers alone.

| Question | Exact result |
| --- | --- |
| What singles out the regular simplex? | Ten rational unit vectors in nine dimensions attain pairwise inner product $-1/9$. They minimise both the largest pairwise inner product and the Gaussian energy. |
| How much does collapse cost? | For eight vectors in four dimensions the minimum frame potential is 16. Restricting their span to a plane raises it to 32. |
| Can alignment and uniformity come apart? | A constant map gives zero alignment loss. Permuting the paired views of a regular tetrahedron preserves optimal uniformity and gives loss $8/3$. |
| Which gradient concentrates as the temperature falls? | Among two or more negatives, a unique hardest one takes a strictly increasing share of their gradient. A stronger positive can still reduce its absolute gradient. |
| What does a false negative repel? | Relabelling reverses the score derivative. For coincident unit vectors the projected derivative vanishes. |
| What does batch size limit? | With three candidates the InfoNCE estimate is below $\ln 3$. The example distribution has mutual information $\ln 8$. |
| What fails in binary32? | At inverse temperature 100 the unshifted partition overflows and the positive probability becomes indeterminate. Subtracting the largest logit gives a finite result. |

## Verification

The [reproduction guide](REPRODUCE.md) covers the full check, the
certificate-only check and the input format for a new batch. Verification
runs offline. The proof files contain the coordinates, intermediate
quantities and exact claims, with a [digest manifest](SHA256SUMS) for
byte-for-byte regeneration.

The C11 engine computes a scaled Gram matrix, frame potential, paired
alignment, off-diagonal sum and hard-negative margins. The full check
compares scalar, AVX2 and AVX-512F results against squared distances and
an independent integer calculation across **4,096 batches**. It also
replays the certificate embeddings, runs both sanitisers, rejects injected
faults and reports median process times over seven trials.

The full native check requires both vector instruction sets. Timing depends
on the processor and its operating conditions. The proof checks are
independent of the processor's floating-point behaviour.

`WEIGHTS=0` · [Apache-2.0 licence](LICENSE)
