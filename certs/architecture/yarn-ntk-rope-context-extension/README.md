# Exact YaRN and NTK-by-parts RoPE certificates

Extending a context from 4,096 to 131,072 positions puts two demands on rotary position embeddings. Fast pairs need to distinguish neighbouring tokens. Slow pairs need to stay within the angles covered during training.

Consider a head with 32 components and base 65,536. Its frequencies are $1,1/2,\ldots,1/32768$ radians per token. The three extension rules give the following results.

| Rule | Separation of offsets 1 and 2 on the fastest pair | Final angle on pair 12 |
| --- | ---: | ---: |
| Blind extrapolation | 1 | 32 |
| Linear position interpolation | 1/32 | 1 |
| YaRN with thresholds 1 and 32 | 1 | 1 |

Pair 12 reached just one radian in training. Blind extrapolation takes it into the second quadrant at position 6,434. The YaRN ramp preserves the original separation on all five fast pairs and the original angle range on all six slow pairs. The other five pairs interpolate strictly between the two rules.

[Read the seven theorems and two counterexamples](PROOFS.md) or [reproduce the checks and timings](VERIFICATION.md).

## What the certificates cover

* [Geometry](data/geometry.json) gives 64 pairs across four heads. Rational bounds on $\pi$ separate all three bands. Of 23 slow pairs, 17 enter an unseen quadrant under blind extrapolation, two complete a turn and four stay in their last training quadrant.
* [Rotations](verify_geometry.py) preserve squared norms and relative dot products exactly. Each rational step uses the half-angle parameter $f/2$ for a certified rate $f$. Its angle is $2\arctan(f/2)$. The verifier checks 7,744 ordered position pairs by multiplying matrices over the rationals.
* [Temperature and precision](data/bounds.json) gives logit multipliers and entropy bounds for 11 context lengths. The entropy restoration result concerns one distinguished score and equal alternatives. Six finite binary16 examples merge adjacent angles that binary32 distinguishes.
* [Native verification](native/verify.c) compares 15 integer fields per lane against independent algebra. The scalar, AVX2 and AVX-512F paths agree bit for bit over 2,097,415 lanes on a machine supporting both vector widths. A separate [8,192-dimensional head](tests/head.py) checks all 4,096 frequency pairs against bounds from the native grid.

## Reproduction

The [build file](Makefile) runs the full suite with its `check` target. It regenerates the certificates in memory, checks [SHA256SUMS](SHA256SUMS), runs the independent verifiers in three isolated modes and tests deliberate faults. It also runs the C11 address and undefined behaviour sanitisers and reports seven-trial medians of process CPU time. The [verification guide](VERIFICATION.md) lists prerequisites, commands, integer bounds and the precise benchmark workload.

All proof calculations use integers or rational numbers. The checks need no network connection, learned parameters or external datasets.

`WEIGHTS=0` · [Apache-2.0](LICENSE)
