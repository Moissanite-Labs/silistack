# PagedAttention block-table certificates

Permuting physical KV blocks preserves attention when each block-table entry follows its data. Forking a sequence lets several rows point to the same prefix. A write to a shared partial block must first isolate the writer.

## Reproduce

Run on Linux with Python 3.10 or later, Make, `sha256sum` and a C11 compiler with target attributes, address and undefined-behavior sanitizers. The Python verifier uses only the standard library.

```sh
make check
make bench
```

`make check` sets `OMP_NUM_THREADS=1`, checks every hash, replays the Python verifier under `-I -B`, `-I -O -B` and `-I -B -W error`, then runs optimized and sanitized native builds. Each replay reconstructs all six JSONL files and the manifest byte for byte before reading the stored inputs. `make data` regenerates them. `make clean` removes build products.

| Python check | Coverage per replay |
|---|---:|
| Disjoint layouts | 256 |
| Live addresses and ordered logits | 18,332 |
| Nonempty queries / output coordinates | 528 / 1,056 |
| Adversarial traces / paired beam cases | 2,048 / 960 |
| Audited events in those traces and beams | 147,605 |
| Atomic out-of-memory rejections / tail copies | 28,907 / 7,871 |
| Capacity / byte-cost cases | 264 / 288 |
| Successful forced placements | 18,432 |
| Saturated cohorts / completed requests | 120 / 1,128 |
| Detected Python faults | 45 |

## Address map and attention

Let $B\ge1$ be the block size, $M$ the physical block count and $L_s$ a sequence length. Each row $T_s$ has $\lceil L_s/B\rceil$ entries in $[0,M)$. For private storage the entries must be distinct across the entire batch. Define

$$
A(s,t)=(T_s[\lfloor t/B\rfloor],\,t\bmod B),\qquad 0\le t<L_s.
$$

Each occupied block $p$ has a unique inverse entry $(s,j)$. Its slot $(p,o)$ maps back to $(s,jB+o)$ whenever $jB+o<L_s$. Quotient and remainder recover the original token, so $A$ is a bijection onto the **live slots**. Padding and free blocks are outside the image. Permuting physical IDs preserves this inverse.

[attention.py](attention.py) scatters slices, gathers one token at a time and checks the inverse, coverage, keys, values and ordered logits $z_t=q\cdot k_t$. The dense calculation reduces columns. The gathered calculation streams two value coordinates. Both compute

$$
y=\frac{\sum_t (1+z_t^2)v_t}{\sum_t (1+z_t^2)}
$$

with exact rational arithmetic. The residual in every coordinate is zero. Empty sequences have an empty map and no normalized output.

**Softmax.** For each distinct rational $z$, subtract the two multiplicities and the two sums of values associated with that logit. All three coefficients vanish. Multiplication by $\exp(cz)$ and summation therefore give identical denominators and numerators for every common real scale $c$. The denominator is positive for a nonempty sequence. This also proves exact softmax equality without representing transcendental numbers as fractions.

## Allocation and sharing

[allocator.py](allocator.py) maintains one mutable table per sequence. A separate replay predicts allocations from logical token lists and table membership. After every event it checks all tokens, padding, physical buffers, table entries and the identities

$$
r_p=\sum_{s,j}\mathbf{1}\{T_s[j]=p\},\qquad
F=\{p:r_p=0\},\qquad |F|+|\{p:r_p>0\}|=M.
$$

A pool with no active sequences satisfies these identities. `alloc_prompt` reserves distinct free blocks. `fork_sequence` duplicates a row and increments each corresponding count. `free_sequence` decrements each count and returns exactly the blocks reaching zero. An aligned `append_token` takes a fresh block. On a partial tail it copies exactly when the count exceeds one, moving one reference to the copy before writing. Each transition changes both sides by the same amount. Capacity failures leave the state unchanged.

For $K$ branches including the original, prompt length $P$ and $G\ge1$ new tokens each, put $h=\lfloor P/B\rfloor$ and $n=\lceil(P+G)/B\rceil$. The $h$ full prompt blocks stay shared. The remaining $n-h$ blocks belong to each branch separately. Private storage uses $Kn$ blocks and sharing uses $h+K(n-h)$, saving $(K-1)h$. A partial prompt tail needs $K-1$ copies because the last owner keeps the original. For $G=0$ the partial tail stays shared as well.

With $B=4$, fork `[11,12]` and suppress copying. Appending `13` to one branch immediately dirties the other's padding. Appending `14` to the other overwrites the first branch's visible `13`. The shadow sequences detect both faults even though the counts still balance.

## Fragmentation and capacity

[memory.py](memory.py) counts private slack, or logical slack when rows share storage. For $S$ rows,

$$
W=\sum_s (B\lceil L_s/B\rceil-L_s)=\sum_s ((-L_s)\bmod B)\le S(B-1).
$$

Each summand lies in $[0,B-1]$. Lengths congruent to one modulo $B$ attain the bound together. Sharing can count the same physical slack more than once in this logical sum.

A new logical block needs one distinct physical ID. Every free ID is admissible, so a request for $k$ blocks succeeds exactly when $|F|\ge k$. This is zero external fragmentation for equal-size blocks. The verifier forces every free choice for a new row and every full resident row under all 256 occupancy masks of eight blocks, for each $B\in\{4,8,16,32\}$.

**Contiguous failure.** With $M=B=16$, release the odd blocks. All 15 adjacent pairs contain an occupied block. A two-block contiguous request fails without relocation despite 128 free slots out of 256. The paged request takes two holes, grows into the remaining six and fails only on the ninth block.

**Fixed reservations.** With per-request limit $L_{\max}$, the wasted fraction is $1-\sum_s L_s/(S L_{\max})$. For paging it is $W/(\sum_s L_s+W)$. The capacity fixtures also record $W/(S L_{\max}-\sum_s L_s)$, the ratio of wasted slots. A zero denominator gives `null`. If all padded sizes equal $\bar L_{\mathrm{padded}}$, division with remainder gives the exact batch-capacity multiplier

$$
\frac{S_{\mathrm{paged}}}{S_{\mathrm{contig}}}=
\frac{\lfloor MB/\bar L_{\mathrm{padded}}\rfloor}
     {\lfloor MB/L_{\max}\rfloor}.
$$

The ratio requires at least one fixed reservation to fit. It also holds for a periodic mix when the pool fits an integral number of periods. At $B=16$, $M=64$, $L_{\max}=128$, the repeating lengths `[1,17,64,1]` waste $45/128$ of padded slots and $429/512$ of reserved slots. The pool admits 32 versus 8 requests. This implies the same throughput ratio only with equal batch time and equal useful work per request.

For arbitrary FIFO arrivals the mean alone is insufficient. Five blocks admit three requests from repeating costs `[1,3]` although the mean predicts two. Eight blocks admit two from `[4,1]` although the mean predicts three.

**Block size.** Doubling $B$ changes $n=\lceil L/B\rceil$ entries to $\lceil n/2\rceil$. Worst-case slack grows to $B-1$ slots at size $B$. Uniform length residues give mean slack $(B-1)/2$. For entry bytes $e$ and slot bytes $v$, the verifier enumerates all four sizes and all ties for the cost $e\lceil L/B\rceil+v(B-1)/2$. This combines metadata at a reference length with an average slack charge. For $L=1024$, $e=4$, $v=32$, the costs are 1,072, 624, **496** and 624 bytes. The minimum occurs at $B=16$.

## Progress at saturation

Each of $S$ requests needs one final block. All first attempts fail. Assume each request plus its new block fits alone, there are no new arrivals, and backing storage or deterministic prompt replay is available. Park all but the first request. A single eviction may release no block because other owners remain. After parking, the first request fits. Append, finish and release it, then restore each remaining request in order and do the same.

The number of unfinished requests drops by one per completion. There are $S-1$ evictions, $S-1$ restores, $S$ successful appends and $S$ final releases. Swap saves the token stream. Recompute saves its prompt identifier. Both policies check every restored token. If one prompt already occupies all $M$ blocks, even evicting all its siblings cannot make it fit with an additional block. The guard rejects that case.

## Native verifier

[native/engine.c](native/engine.c) selects scalar, AVX2 and AVX-512F paths by runtime CPU support. [native/verify.c](native/verify.c) constructs its own deterministic batches and contiguous integer reference. It compares every score, weighted value numerator and denominator bit for bit. It also compares every reference count, free flag, row's slack and total slack. Vector paths validate page IDs before scalar histogram increments so repeated shared IDs retain their full multiplicity.

The verifier exercises 100 private batches and four shared batches across 270,324 rows and 522,505 table entries. Each available path must detect 780 injections, including page swaps that preserve counts but change attention.

Dimensions are at most 128, coordinate magnitudes at most 7 and lengths at most 2,048. Hence $|z|\le6272$, $1+z^2<2^{31}$ and each weighted sum has magnitude below $2^{40}$. At most 65,536 rows use at most 512 entries each, so counts fit `uint32_t`. Totals use `int64_t`.

`make bench` compares each available path against the scalar implementation with automatic vectorization disabled. Each speedup divides the scalar median by the path median over seven samples of process CPU time per batch. Execution order rotates between samples. The attention benchmark uses 128 rows of dimension 128. The audit uses 65,531 rows with shared prefixes. Both use 16-slot blocks.

## License

[Apache-2.0](LICENSE)
