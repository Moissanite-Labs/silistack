# Cache capacity and decode cost

Let $H$ count query heads, $G$ count grouped KV heads, $D$ be the common key and value width, $C=d_c$, $R=d_R$, $E$ be the hidden width and $b$ be bytes per scalar. Storage per token per layer is $2bHD$ for MHA, $2bGD$ for GQA and $b(C+R)$ for MLA. The rotary key is shared. These counts exclude allocator padding, metadata and compression scales.

| $H$ | $G$ | $D$ | $C$ | $R$ | MHA bytes | GQA bytes | MLA bytes | MHA / MLA | GQA / MLA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 8 | 128 | 512 | 64 | 65,536 | 4,096 | 1,152 | 512/9 | 32/9 |
| 64 | 8 | 128 | 512 | 64 | 32,768 | 4,096 | 1,152 | 256/9 | 32/9 |
| 48 | 6 | 96 | 384 | 48 | 18,432 | 2,304 | 864 | 64/3 | 8/3 |
| 32 | 8 | 128 | 256 | 64 | 16,384 | 4,096 | 640 | 128/5 | 32/5 |
| 32 | 1 | 128 | 512 | 64 | 16,384 | 512 | 1,152 | 128/9 | 4/9 |

The table uses $b=2$. At $G=1$ in the last row, grouped storage is smaller. [All 72 records](data/cache.jsonl) specify the geometry, scalar size, schedule, ratios, thresholds and exact intensities at the joint threshold.

## Single-query content scoring

Compare re-expanding all $L$ cached latents on each query with scoring in latent space. Count a multiply-accumulate as two FLOPs. Count HBM transfers in scalars and multiply by $b$ for bytes. Both paths read each latent once across heads, read each required weight once, and write $HL$ scores. The materialising path writes and rereads $HDL$ expanded keys. Exclude positional terms, softmax, value aggregation and offline weight preparation. The comparison assumes cold weights and ideal reuse within this query.

### Online absorption

Start with projected queries $q$. Form $W_{UK}^\top q$ once per head. Let $p=0$ if this vector stays on chip (`local`) and $p=1$ if it is written to HBM and read back once (`spill`). With $X=HD(C+1)+L(C+H)$, the counts are

$$
\begin{aligned}
F_m &= 2HDL(C+1) & B_m &= b(X+2HDL),\\
F_a &= 2HC(D+L) & B_a &= b(X+2pHC).
\end{aligned}
$$

### Offline absorption

Start with the hidden query. The `folded` path reads the precomputed $W_{UK}^\top W_Q$ of shape $C\times E$ per head. The materialising path reads both $W_Q$ and $W_{UK}$. Keep projected queries on chip. With $Y=E+L(C+H)$,

$$
\begin{aligned}
F_m &= 2HD(E+L(C+1)) & B_m &= b(Y+HD(E+C+2L)),\\
F_a &= 2HC(E+L) & B_a &= b(Y+HCE).
\end{aligned}
$$

### Strict thresholds

Write $A=DC+D-C>0$. The absorbed path saves both resources exactly when $LA>u$ and $2LD>v$. Online, $(u,v)=(DC,2pC)$. Offline, $(u,v)=(E(C-D),E(C-D)-DC)$. Hence

$$
L^*=\max\left(1,1+\left\lfloor u/A\right\rfloor,1+\left\lfloor v/(2D)\right\rfloor\right).
$$

For $(H,G,D,C,R,E)=(128,8,128,512,64,7168)$, the larger folded matrix delays the traffic crossover.

| Schedule | First $F_a<F_m$ | First $B_a<B_m$ | First saving both | First $F_m/B_m>F_a/B_a$ |
|---|---:|---:|---:|---:|
| Local | 2 | 1 | 2 | 2 |
| Spill | 2 | 5 | 5 | 1 |
| Folded | 43 | 10,497 | 10,497 | 2 |

Arithmetic intensity is FLOPs per byte. The last column tests the sign of $F_m B_a-F_a B_m$. This quadratic has a negative constant and positive leading coefficient for each listed geometry and schedule, so it has one positive root. [The verifier](certs/cache.py) checks the signs, brackets the root with integer doubling and finds the first strictly positive value by bisection. A separate count by operation checks each threshold and its positive predecessor when one exists.

These thresholds depend on the specified transfers. Fusing key expansion with the dot product can remove the $2HDL$ traffic term. In the local online case that makes the two HBM counts equal at every length. A persistent cache of expanded keys changes the baseline again. Timing depends on tiling, bandwidth and compute throughput.
