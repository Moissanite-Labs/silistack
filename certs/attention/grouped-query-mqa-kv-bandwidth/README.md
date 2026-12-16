# KV bandwidth and head sharing in attention

Multi-head attention (MHA) stores one key and value per query head
and token. Grouped-query attention (GQA) shares each pair across `H/G`
heads. Multi-query attention (MQA) uses one pair for all `H` heads.
Sharing cuts the KV cache and its compulsory reads by exactly `H/G`.
The dot products still cost the same number of FLOPs, so the compute
limit caps the speedup.

For one layer with 32 query heads, one batch item, 4,096 cached tokens,
128 coordinates per head and two bytes per scalar, each decode step costs
67,108,864 attention FLOPs. At a ridge of 16 FLOPs/byte the predictions are

| Layout | KV heads | KV read | FLOPs/byte | Limiting resource | Speedup over MHA |
| --- | ---: | ---: | ---: | --- | ---: |
| MHA | 32 | 64 MiB | 1 | Memory | 1× |
| GQA | 4 | 8 MiB | 8 | Memory | 8× |
| MQA | 1 | 2 MiB | 32 | Compute | 16× |

## Reproduce

Run `make check` on Linux with Python 3.10+, Make and a C11 compiler with
target attributes and address and undefined-behavior sanitizers. The Python
programs use only the standard library. The native verifier always runs
scalar kernels and checks CPU support before calling AVX2 or AVX-512F.

```sh
make check                         # all tests and timings, OMP_NUM_THREADS=1
python3 -I -B verify.py            # independent certificate check
(cd data && sha256sum -c SHA256SUMS)
make bench                         # optimized native verifier and timings
make regenerate                    # rewrite the deterministic fixtures
make clean
```

The full check regenerates the data in memory, verifies it and injects
corruptions under `-I -B`, `-I -O -B` and `-I -B -W error`. It then runs
the sanitized and optimized native binaries. Timings are medians for local
integer kernels. The table above uses the analytical latency bound.

| File in `data/` | Records | What is checked |
| --- | ---: | --- |
| `roofline.jsonl` | 2,520 | Cache, work, all three ridge outcomes, prefill and projection reuse |
| `broadcast.jsonl` | 105 | Replication, logits, output vectors, squared norms and symbolic softmax |
| `centroid.jsonl` | 57 | Optimal loss, strict gaps and ties |
| `witnesses.jsonl` | 16 | Rank, reconstruction minima, antipodal pooling and binary32 drift |

`generate.py` and `witnesses.py` produce canonical JSON lines. Dimensions
and counts are integers. Rational fields are reduced strings and binary32
results are eight hexadecimal digits. `verify.py` imports neither producer.
It checks the SHA-256 manifest, schema, exact coverage and identities.
`mutate.py` changes every top-level field of every record in turn, including
a scalar inside each tensor. It also tests malformed files, recomputed
checksums and corrupted symbolic sums. The [C engine](native/README.md)
has its own input stream, scalar reference, fault tests and integer bounds.

## Decode roofline

Let `H` query heads share `G` key/value heads in contiguous groups of
`g = H/G` heads. All dimensions are positive integers, `G` divides `H`,
and `b` is 1, 2 or 4 bytes. Write `d` for head dimension, `B` for batch
size and `S` for cached length. Count one read of every K and V scalar,
two FLOPs per multiply-add and one query token per batch item. The
accounting excludes softmax, masking, cache writes, other activations,
projection weights, padding and metadata.

```math
M_G=2BSGdb, \qquad W=4BSHd, \qquad
\frac{M_H}{M_G}=g, \quad \frac{M_H}{M_1}=H, \quad
I_g=\frac{W}{M_G}=\frac{2g}{b}.
```

Each of the two products, query–key and probability–value, costs
`2BSHd` FLOPs. Cancelling `BSd` proves exact invariance to batch size,
context length and head dimension. Sharing multiplies intensity by `g`.

For peak throughput `F` and memory bandwidth `U`, both positive, define

```math
I^*=F/U,\qquad g^*=bI^*/2,\qquad
T_g=\max(W/F,M_G/U)=\frac{W}{F}\max(1,g^*/g).
```

Below the threshold, memory time dominates and scales with `G`. At equality
the times tie. Above it, compute time dominates. Only divisors of `H` are
attainable sharing factors. Relative to MHA (`g=1`), the modeled speedup is

```math
\frac{T_1}{T_g}=\frac{\max(1,g^*)}{\max(1,g^*/g)}=\min(g,\max(1,g^*)).
```

The read reduction remains `g` even when latency saturates. Reloads, tiling
and other work can change the measured speedup.

### Prefill

With a fresh length `L` context and one KV read, dense prefill has `L²`
query–key pairs per head and causal prefill has `L(L+1)/2`. Dividing the
work by `2BLGdb` gives `L I_g` and `(L+1) I_g / 2`, respectively.
Decode with `S=L` still gives `I_g`. The causal count assumes skipped
masked pairs.

The projection calculation has a separate denominator. For input width
`Hd`, the Q, K and V projections have `N = Hd(H+2G)d` parameters in
total. One read of `bN` bytes serves `2BLN` FLOPs, or `2BL/b` FLOPs per
weight byte. Both reuse calculations assume the indicated data can be
retained across all its consumers.

## Replication and centroid conversion

For zero-based head `h`, write `j = floor(h/g)`. Copying `K[j]` and `V[j]`
into slot `h` leaves every summand of the logit vector and every summand of
`p[h] V[j]` unchanged. This proves componentwise equality for any common
probability row. Summing squares over heads gives equal Frobenius norms.
The verifier stores squared norms to keep the arithmetic rational.

Softmax of rational logits can be irrational. For a raw score `x`, let
`E(x) = exp(x/√d)`. The checker collects rational coefficients of `E(x)`
in the denominator and in each output numerator. It compares the two
layouts symbolically, using `E(x)E(y) = E(x+y)` for the squared norm.
Identical logits also give identical probabilities. In 60 constant-logit
records, `p` is the exact uniform softmax. In the other 45, `p` is a
separate rational input to the value product. Equality of the true
softmax outputs follows from the symbolic check in both cases.

For head matrices `Xᵢ` (keys or values) let `C = ΣXᵢ/g`. Expanding around
`C` cancels the cross term because `Σ(Xᵢ − C) = 0`. For **any** candidate
matrix `A` of the same shape,

```math
\sum_i \|X_i-A\|_F^2 = \sum_i \|X_i-C\|_F^2 + g\|C-A\|_F^2
= \frac{1}{g}\sum_{i<j}\|X_i-X_j\|_F^2 + g\|C-A\|_F^2.
```

The pairwise term equals the loss at `C` by expansion. Thus the centroid
is the unique optimal matrix. The gap is positive exactly when `A ≠ C`.
Distinct heads can tie through different choices of weights. For heads
`1, 2, 3`, selecting `2` or mixing with weights `1/4, 1/2, 1/4` both give
the centroid. The guarantee concerns approximation of the matrices.
Attention quality after conversion depends on the queries and data.

## When a shared group cannot reproduce MHA

Fix the queries and mask. Stack each head's flattened output into a row
of `Y`, before any output projection. In both examples below, every
shared K,V pair forces a common row `w`. For row mean `z`, the centroid
identity gives a lower bound plus `g‖w−z‖²`. Each construction supplies
a shared pair attaining the bound. The fixtures use `g = 2, 3, 4, 8`.

**Identical queries with causal prefixes.** Set `d=1`, use `g` tokens,
queries all one, zero keys and orthogonal value sequences `Vᵢ=eᵢ`. At
one-based time `t`, the MHA target is `Yᵢₜ = 1/t` if `i ≤ t`, zero
otherwise. Its triangular matrix has rank `g > d`. All heads of a
shared group see the same query and prefix, so their joint rank is at
most one, even if the shared keys change. The mean is `zₜ=1/g`,
attained by zero keys and constant value `1/g`. Column `t` contributes
`1/t − 1/g` to the residual. Hence

```math
\min_{K,V}\|Y-Y_{\rm shared}(K,V)\|_F^2=\sum_{t=1}^{g}1/t-1>0.
```

For two heads the minimum is exactly `1/2`. The rank argument depends on
the query and mask constraint. General shared keys can give different
probabilities to different queries.

**Orthogonal queries with one token.** Take `d=g` and `Qᵢ=Vᵢ=eᵢ`. A
singleton softmax always gives probability one. MHA yields the identity
matrix. Sharing forces a common value, whose best choice is the vector
with every coordinate `1/g`. The exact minimum squared error is `g−1`.

**Antipodal keys.** The fixtures use `K, −K` with nonzero logits centered
over tokens. The two original distributions differ for the same query.
Mean pooling makes all scores zero, erases 100% of the centered logit
energy and yields uniform attention. For any fixed positive noise power,
the signal-to-noise ratio becomes zero. Aligning the second sign before
averaging recovers `K` and 100% of the first head's norm. A uniform
distribution may still produce a nonzero value output.

## Reduction order in binary32

A scalar left fold of `[2²⁴, 1, −2²⁴, 1]` gives 1 under round-to-nearest,
ties-to-even. A tiled kernel reads one shared key coordinate for all
heads, updates lane `j mod 2`, then adds the lanes to give 2. Both sums
are exactly 2 over the rationals. Four fixtures cover 12 drifting heads,
two and four lanes, and rounding of products as well as additions. Each
operation rounds separately. The producer packs binary32 values and
the checker reconstructs the bits by integer rounding. Bitwise agreement
in the bounded integer kernels does not guarantee floating-point agreement
across evaluation orders.

[Apache License 2.0](LICENSE)
