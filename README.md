# flash-kv-certs

Exact certificates and small C11 kernels for attention from precomputed logits, rotary key positions and packed cache dot products. The Python path needs only the standard library. The C path uses the system math library and selects AVX-512F at runtime with a scalar fallback.

**Main result.** Across ten 8,192-token rows, the largest certified absolute error of a tiled binary32 attention coordinate was below $2^{-23}$. Across the same rows, the widest online rational interval was below $2^{-249}$. A shifted binary16 accumulator still missed the plateau answer by more than $3/5$. The algebraic invariance theorem holds for arbitrary partitions. The binary32 bound applies to the executions in [the native certificate](results/native.json).

## Reproduce

Use a little-endian Linux host with Python 3.10 or later, a C11 compiler supporting the provided intrinsics and sanitizer flags, Make and `sha256sum`. The recorded run used Python 3.14.8 and gcc 16.2.1. All inputs are constructed locally.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 WEIGHTS=0
python3 -I -B certify.py --check results/exact.json
make all
python3 -I -B certify.py --native build/native --check results/native.json
make check
sha256sum -c SHA256SUMS
```

Omit `--check FILE` to print canonical JSON. Checking recomputes the complete document and requires exact bytes, including the final newline. Empty, truncated, extended, differently encoded, symlink and nonregular inputs fail closed. Use only a trusted executable with `--native`.

`make check` builds in a temporary directory and runs the test suite, isolated replays, source mutations and checksum validation. Hundreds of small compilations can take several minutes. `make mutate` runs the source experiments separately. `make -s bench` prints a fresh CSV. Timings vary with system load and are excluded from the deterministic replay.

## What the numbers certify

| Experiment | Evidence |
| --- | --- |
| Online softmax | Ten rows × six partitions. Widths 1, 4, 16, 32, 64 and a repeating uneven partition. Exact formal coefficients agree in all 60 comparisons. The widest global interval is below $2^{-244}$. |
| Adversarial cases | A sink followed by spikes at gaps 40, 50, 60, 70, 80 and 90. Alternating high and low blocks, underflow plateaus, signed cancellation and rising logits. Raw binary16 fails on all six spike rows. Raw binary32 fails on the gap-90, alternating and plateau rows. |
| Native attention | Widths 32 and 64, dimensions 64 and 128. Largest long-row bound about $8.931\cdot10^{-8}$. A separate 99-token tail case with values in $[-11,11]$ brings the combined bound below $2^{-19}$. |
| Rotary positions | Three rational frequencies and 36 position pairs, with zero relative-score and rotated-bias drift. A shared bias adds zero cache bits. Quantizing before rotation wins on one key and loses on its inverse-rotated counterpart. |
| Spreading | A single spike attains the minimum possible peak, with squared peak ratios $1/64$ and $1/128$. A signed four-coordinate example has zero exact quantization error. For any fixed sign pattern, another input attains maximal coherence. |
| Native arithmetic | Each path answers 64 binary requests. Scalar and vector responses match bit for bit. Dyadic fixtures have exact transform, packed scale, field and dot-product equality. Further randomized tests compare the implementations, including rounding and subnormal boundaries. |

[WHY_ANALYSIS.md](WHY_ANALYSIS.md) derives the proofs, counterexamples and scope of the N0 and N1 labels. [The exact certificate](results/exact.json) gives rational endpoints and error budgets as reduced strings. [The native certificate](results/native.json) gives the per-case bounds. No trained parameters or external data enter the experiments.

### How the checks stay independent

* [softmax.py](flashkv/softmax.py) shifts formal exponents and uses alternating Taylor sums with outward squaring. [oracle.py](flashkv/oracle.py) independently encloses the real answer using a positive series and a geometric tail. The library exponential appears in the finite-precision experiments only.
* [geometry.py](flashkv/geometry.py) composes rational rotations and evaluates exact error budgets. Tests expand powers by the binomial theorem and search the entire scalar alphabet.
* [native.py](flashkv/native.py) calls separate C executables through pipes. It compares the in-place transform with a dense character table, and packed operations with exhaustive nearest-level selection, integer field assembly and rational dot products. No reference computation calls a kernel.
* The long rows have signed scalar values replicated across columns with signed powers of two. The tail case has independently varying columns. Native spreading uses the sign-adjusted entries $(35,7,35,-7)$ at indices $(0,1,32,33)$ so that scales are exactly representable. The separate rational witness uses 2 in place of 7.

### Verification coverage

Fresh directories run `python3 -I -B`, the same flags with `-O`, with `-W error`, and with both. Each run checks 23 tests, both documents and the Python mutations. The replay digest covers the test count line, both JSON documents, and the two Python mutation summaries in that order. The recorded digest is `7dea06e7bbb77d709b3ae32545124e2ca43b84b968439da27ff3da246f4fda3f`. Exact bytes may depend on the system's finite-precision math routines. An unexpected change fails the comparison.

| Source experiment | Python | C11 `-O3` | C11 ASan + UBSan |
| --- | ---: | ---: | ---: |
| [Paired numerical edits](results/mutations.json) | 140/140 | 140/140 | 140/140 |
| [Rational certificate edits](results/exact_mutations.json) | 30/30 | — | — |
| [Vector instruction edits](results/vector_mutations.json) | — | 12/12 | 12/12 |

The paired test edits [the portable Python calculations](flashkv/portable.py) and the corresponding scalar C expressions separately. It covers 55 attention, 32 butterfly, 24 packing and 29 dot-product faults. Each modified C source is compiled independently with the vector path disabled. Each mode must yield at least 120 distinct numerical response signatures. Distinct source edits can have identical effects. A compile failure, timeout, crash or sanitizer diagnostic aborts the run. Only a numerical mismatch after a passing unmodified control counts as a kill. Five draft edits that would have left unused C parameters were excluded during compilation screening. The vector suite activates one intrinsic change at a time and requires identical mutant outputs across builds. It explicitly skips on hosts without confirmed support.

## C interface and storage

[flash_kv.h](csrc/flash_kv.h) documents buffer sizes and preconditions. [flash_kv_avx512.c](csrc/flash_kv_avx512.c) contains both backends. Build flags include `-std=c11 -O3 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize`. The last two flags keep the reduction order comparable and suppress automatic vectorization in the scalar baseline. The sanitizer build uses `-O1`, address and undefined-behavior instrumentation, and no recovery.

* `kv_attention` takes one length-$n$ score row and an $n\times d$ value matrix. It returns $d$ normalized outputs. Exponentials are scalar `expf` calls on both paths. The vector path accumulates 64 channels per panel.
* `kv_fwht` transforms one row in place without normalization. Apply shared signs to both operands first and divide a transformed dot product by $d$. No irrational constants are stored.
* `kv_pack` uses one binary32 scale per 32 entries and signed levels from $-L$ to $L$, with $L=1$ or 7. Encode a level by adding $L$. The all-ones field is reserved. Channels occupy low fields first. The scale is peak divided by $L$, zero on zero groups, floored at the smallest positive subnormal for nonzero groups. Round the scaled value to nearest with half ties away from zero and clamp. Including scales, storage costs **3 or 5 bits per coordinate**. Only the two-bit payload stays below four bits after metadata.
* `kv_dot` multiplies a packed matrix by a binary32 query without expanding full rows. Each group uses a matched binary reduction and then applies its scale. Intermediate sums and products must stay finite. Exact rational grid bounds assume real scales. General binary32 packing adds scale and arithmetic rounding.

`build/native probe` reports the runtime choice. The driver accepts `auto` or `scalar` and a single little-endian request on standard input. The four unsigned 32-bit header words are operation, row count, dimension and parameter. Rows range from 1 to 8,192 and dimensions are 64 or 128. Float arrays are binary32 in row-major order.

| Operation | Parameter | Input after header | Output |
| --- | --- | --- | --- |
| 1 attention | 32 or 64 | $n$ scores then $nd$ values | $d$ floats |
| 2 transform | 0, one row | $d$ values | $d$ floats |
| 3 dot | 2 or 4 | $d$ query values then the packing output | $n$ floats |
| 4 pack | 2 or 4 | $nd$ keys | $nd/32$ scales then $ndb/8$ bytes for $b$ bits |

## Wall-clock results

The [full CSV](results/benchmark.csv) covers lengths 1,024, 2,048, 4,096 and 8,192 at both dimensions. The table shows 8,192 × 128. Each path gets one warm-up and 21 timed samples with alternating order. The timer uses `CLOCK_MONOTONIC`. Ratios divide the scalar median by the vector median.

| Kernel | Scalar ms | AVX-512 ms | AVX-512 GB/s | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Attention, tile 32 | 0.84657 | 0.18357 | 23.03 | 4.61× |
| Attention, tile 64 | 0.81711 | 0.18162 | 23.28 | 4.50× |
| In-place transform | 5.73414 | 2.35865 | 3.56 | 2.43× |
| Packed dot, 2 bits | 3.51647 | 0.21929 | 1.94 | 16.04× |
| Packed dot, 4 bits | 3.73705 | 0.30046 | 2.29 | 12.44× |

The process was pinned to one logical CPU on a shared host. Scheduling noise is visible, especially the 4,096 × 64 four-bit scalar time. Across the eight shapes the median ratios were 4.56×, 4.73×, 11.19×, 18.86× and 18.83× in table order. Treat these as single-host observations.

The byte count measures logical inputs plus outputs in decimal GB. It includes a single read and write for a transform and counts the query, scales, packed fields and outputs for a dot product. It does not measure physical memory traffic. Timing excludes setup, packing the dot inputs and resetting transform inputs. Attention starts from logits. No end-to-end inference speedup is implied.

## License

[Apache License 2.0](LICENSE).
