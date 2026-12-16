# Exact certificates for multi-head latent attention

A shared latent cache preserves the scores and outputs of the factorised attention layer exactly over the rationals. Rotating the expanded keys generally makes the absorbed query depend on the key position. Decoupling the positional channels restores a single content query per head.

## Reproduce

Use Python 3.10 or later, Make and a C11 compiler with target attributes, address and undefined-behaviour sanitizers on Linux. The Python checks use only the standard library.

```sh
make check
make bench
```

`make check` sets `OMP_NUM_THREADS=1`, replays all certificates under `-I -B`, `-I -O -B` and `-I -B -W error`, then runs the native checks in optimised and sanitised builds. Every available backend runs. The scalar path works without the vector extensions.

[`SHA256SUMS`](SHA256SUMS) covers all four JSONL files. Each run compares the bytes with deterministic regeneration and checks the equations. `make generate` explicitly rewrites the files and manifest. The 112 records include compact specifications of exhaustive grids.

| Certificate | Coverage |
|---|---|
| [Decode](certs/decode.py) | 2,392,064 two-head decodes and 224 dense head-token scores |
| [Rotations and rounding](certs/obstructions.py) | 5,000 block checks, three coupled scores, one rectangular map and two strict top-1 reversals |
| [Rank](certs/rank.py) | 16 stacked maps, including four attaining the lower bound |
| [Cache and arithmetic](certs/cache.py) | Eight geometries, three scalar sizes and three execution schedules |
| [Native](native/) | 6,475 lanes × 13 signed 64-bit results per backend |

## Absorption

Let $c_t=W_D h_t$ be shared by all heads. For each head write $q=W_Qh_q$. Reordering the two finite sums over key coordinate $i$ and latent coordinate $j$ gives

$$
q^\top W_{UK}c_t
=\sum_{i,j} q_i (W_{UK})_{ij} (c_t)_j
=\big((W_{UK}^{\top} W_Q)h_q\big)^\top c_t.
$$

Each head has its own output block $W_O$ and coefficients $a_t$. Distributing the two linear maps across the sum gives

$$
W_O\left(\sum_t a_t W_{UV}c_t\right)
=(W_O W_{UV})\left(\sum_t a_t c_t\right).
$$

Summing these blocks gives the output of the concatenated heads. The absorbed decoder forms neither expanded keys nor expanded values. The reference decoder constructs both. The coefficients are supplied rational numbers with sum one, including signed cases. The identity holds for arbitrary coefficients. Softmax evaluation is outside the certificate.

The exhaustive grid uses two heads, $d=d_c=d_v=1$, $d_h=2$ and lengths 1, 2 and 3. Hidden inputs, all projection entries and the first $L-1$ coefficients per head vary independently over $\{-1/2,2/3\}$. The last coefficient completes the sum. After checking exact divisibility, the verifier scales each rational result by $6^5$ and joins every ordered head pair. This covers 13,697,024 head-token scores. Seven wider fixtures exercise unequal key and value widths, up to eight heads and lengths through 16.

## Why the rotation matters

For $R=\begin{pmatrix}c&-s\\s&c\end{pmatrix}$ with $c^2+s^2=1$ and $W=\begin{pmatrix}a&b\\c_0&d\end{pmatrix}$,

$$
RW-WR=s\begin{pmatrix}-(b+c_0)&a-d\\a-d&b+c_0\end{pmatrix},
\qquad
\lVert RW-WR\rVert_F^2=2s^2\big((a-d)^2+(b+c_0)^2\big).
$$

For nonzero sine, the matrices commute if and only if $a=d$ and $b=-c_0$. These blocks are orientation-preserving similarities together with the zero map. The grid checks six rotations with nonzero sine on all blocks over $\{-1,-1/2,0,1/2,1\}$ and two zero-sine controls. Of 3,750 nonzero-sine cases, 150 commute.

With $R_t=R^t$ and $\Delta=t_k-t_q$, the coupled score is $q^\top R_\Delta Wc_t$. Its query map is $W^\top R_{-\Delta}W_Q$. A single position-free map would have to agree at offset zero and every other offset. Swapping $R_\Delta$ with $W$ and dropping $R_\Delta$ are different operations. Even when the matrices commute, the position still matters.

For $(c,s)=(3/5,4/5)$, $W=\operatorname{diag}(1,2)$, $q=(1,0)^\top$, $c_t=(1,1)^\top$ and $(t_q,t_k)=(2,1)$, the true score is $11/5$. Swapping gives $7/5$ and omitting the rotation gives $1$.

For rectangular maps the corresponding question is whether a shared latent action $S$ can satisfy $(R\oplus R)U=US$. The [two-head witness](data/obstructions.jsonl) maps $(x,y,z)$ to $(x,y,y,z)$. The row $u^\top=(0,1,-1,0)$ annihilates $U$ but $u^\top(R\oplus R)U=(4/5,0,4/5)$. Hence no such $S$ exists for this map.

### Decoupled channels

Cache $c_t$ and one shared rotated key $R_t k_t^R$, where $k_t^R=W_{KR}h_t$. The direct sum of content and positional coordinates gives

$$
s_{q,t}=(W_{UK}^\top q^C)^\top c_t+(q^R)^\top R_{t-t_q} k_t^R .
$$

Orthogonality gives $R_{t_q}^\top R_t=R_{t-t_q}$ on each plane. The reference applies rational rotations step by step. The absorbed path uses powers by squaring. The checks compare concatenated and split scores, translate both times by $-9$ and $+11$, and zero each query or key subspace independently to expose cross terms. The cache has exactly $d_c+d_R$ scalars per token per layer.

## Rank and rounding limits

Stack every head's content key and value maps as $B=UW_D$. Then $\operatorname{rank} B\le d_c$ because every column lies in the span of the $d_c$ columns of $U$. For a full-column-rank target $T$ with $T^\top T=I_r$ and $r>d_c$, let $P$ project orthogonally onto the columns of $B$. Since $TT^\top$ is an orthogonal projector,

$$
\lVert T-B\rVert_F^2
=\lVert (I-P)T\rVert_F^2+\lVert PT-B\rVert_F^2
\ge r-\operatorname{tr}(PTT^\top)
\ge r-\operatorname{rank}B
\ge r-d_c>0.
$$

The targets are columns of rational Householder reflectors. Keeping the first $d_c$ columns and zeroing the rest attains the bound. Row elimination and unnormalised Gram-Schmidt independently check rank and projection. The bound concerns the stacked content maps. The separate positional key adds its own channels.

Reassociation in binary32 can change the winning token. The verifier rounds every product and left-to-right addition separately to nearest, ties to even. Integer rounding is cross-checked against binary32 packing. The inputs are exactly representable. Both exact parenthesisations give the same scores.

| Exact pair | Absorbed binary32 | Materialised binary32 | First score gap in ULPs |
|---|---|---|---:|
| 4,194,305 and 4,194,308 | 4,194,305 and 4,194,308 | 4,194,312 and 4,194,308 | 14 |
| 12,295 and 12,294 | 12,293 and 12,294 | 12,296 and 12,294 | 3,072 |

## Cache cost and native verification

At 128 heads of width 128 with $d_c=512$ and $d_R=64$, the MHA-to-MLA storage ratio is $32768/576=512/9$. With eight KV heads the GQA-to-MLA ratio is $32/9$. [The cost derivation](COSTS.md) separates cache capacity, HBM transfers, FLOPs and arithmetic intensity. The first length saving both FLOPs and traffic depends on which intermediates and weights cross the memory boundary.

The C11 engine generates its own data and reference results independently of Python. It checks scalar, AVX2 and AVX-512F paths selected by runtime CPU and operating-system support. Five query positions × five heads × 259 tokens exercise overlapping in-bounds tails. The oracle expands the trilinear sum directly, looks up signed relative rotations and checks cache ratio bounds by Euclidean division at resolution $2^{-16}$.

Rotation numerators use a common denominator $5^5$ for scores, with squared denominators cleared before comparison. Commutators use separate Pythagorean triples. Widening signed multiplies take bounded 32-bit factors into 64-bit lanes. The [input bounds](native/cases.c) keep score magnitudes below $2^{43}$ and squared defects below $2^{40}$.

Each Python run rejects 595 mathematical mutations and 27 corpus corruptions, including edits with recomputed digests. Each native backend rejects 150 faults in inputs and output bits. `make bench` reports median time per lane and speedup over scalar across nine rounds of 647,500 lanes, rotating execution order. It times the complete verification kernels with automatic vectorisation disabled, excluding data generation and reference checks. These timings measure integer verification throughput.

[Apache-2.0](LICENSE)
