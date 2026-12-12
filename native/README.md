# Register arithmetic for three lattice tiers

[Measured throughput](RESULTS.md) · [Raw timing](../results/native_time.json) · [Parity](../results/native.json) · [Mutations](../results/native_mutants.json)

The C11 library runs batch-one autoregressive inference through all 30 layers, including rotary attention, a key/value cache, residual updates, gated feed-forward blocks, the tied FP32 vocabulary head and greedy selection. The Python driver loads offline assets, converts one matrix at a time to the CPU layout, and calls `generate`. Code and scale streams keep their original lengths. The mixed file also carries 210 format bytes. C validates shapes and binds a function per matrix before starting token timers. Row tiles call the bound kernel. There is no format branch in the VNNI inner loop. Function calls, scheduling and queue traffic still cost time.

## Reversible cyclic rank code

The two shifted tiers use the same 16-bit codewords with different scale groups. The base rank chooses one of 256 magnitude patterns with coordinates in {2, 6, 10}. Loading remaps ranks by a bijection verified exhaustively in [engine.py](engine.py). For inference [planes.h](planes.h) recovers all magnitudes with bit operations, population counts and GFNI rotations. Neither gathers nor register lookup tables are required. The temporary rank permutation belongs to the loader. The independent NumPy oracle decodes the original file order.

Let a and b be disjoint 8-bit masks marking sixes and tens. All other coordinates are twos. Decode a rank r as follows.

* With 0 through 4 set bits, or all 8, take a = r and b = 0. This covers 164 patterns.
* With 6 or 7 set bits, take a = 0 and b = complement(r). This covers 36 patterns.
* With 5 set bits, let S be the three positions in the complement, modulo eight. They identify an ordered pair (i,j) of distinct positions. Set a = 2^i and b = 2^j. There are 56 pairs.

First look for i in S with i+1 present and i−1 absent. If present, it is unique. Let j be the third position after removing i and i+1 from S. The possible offsets j−i are 2 through 6. Thus all 40 triples containing adjacent positions have a unique inverse. With no adjacent positions the three cyclic gaps are a permutation of (2,2,4) or (2,3,3). Choose i with i+2 present and i−2 absent. Take j = i+1 when i+4 belongs to S, and j = i−1 otherwise. The two gap patterns give the remaining 16 ordered pairs. This accounts for every rank.

The loader also replaces the high sign bit by parity of the original sign byte, the shift indicator s. The final true sign mask f is recovered by correcting the high bit so parity(f) = parity(a). For scalar bits of each mask the unsigned VNNI operand satisfies

```
16 + (2s − 1) + (−1)^f (2 + 4a + 8b)
= 1 + 2s + 4(a XOR f) + 8(b XOR f) + 16(1 − f).
```

## Three-bit parity coset

Each little-endian 24-bit word contains eight packed three-bit fields. The last field's low bit carries c. A parity repair restores that coordinate bit so the sum of the eight integers n is even. The decoded signed coordinate is 4n + 2c − 15. Biasing by 16 gives 1 + 2c + 4n. The loader inverts the high plane of n so both codecs share the same VNNI accumulation loop.

Each block covers 16 output rows and 32 input columns. Each 32-bit lane multiplies four unsigned weight bytes by four signed activation ticks spaced eight columns apart. We subtract 16 times the group tick sum, multiply by the stored half scale in binary64 and account for its factor of 32. The loose raw bound 768 × 31 × 128 fits in a signed dword. Scales apply after 64, 288 or 768 columns. The 288-column boundary splits a 64-column input packet, which is legal because the CPU layout uses 32-column blocks.

## Execution and checks

A persistent thread team handles 120 projection jobs and one vocabulary job per token. Queries, keys and values share one signed rotation and A8 conversion. The gate and up projections also share one. The distilled uniform control runs the same arithmetic group-64 kernel on its original fitted stream. INT2 WS and Q2_K consume unrotated A8 inputs. The leader may replay late tiles. Each worker uses private scratch and competes to publish ownership once with a release compare-and-exchange. The leader acquires the winners before reusing scratch. Per-job flags and inputs live until all workers join.

After preparing offline assets and packed streams, run from the repository root with a Python interpreter containing NumPy.

```sh
make -C native PYTHON=python3 parity sanitize mutants bench audit
```

The host must support AVX-512 VNNI, VBMI, BITALG and GFNI. Building uses C11, native instruction selection, warnings as errors and disabled implicit FP contraction. The standalone C harness under ASan and UBSan checks all 65,536 shifted words and 110,592 distinct direct words with signed endpoint ticks, zero ticks and both widths. Leak detection is enabled in that harness and disabled for the instrumented library in Python.

The first two calibration IDs form the prefix. NumPy and both native thread counts process those two steps and one greedy continuation, comparing raw dots, transformed inputs, A8 ticks, step sizes, logits and IDs bit-for-bit. This is an A8 decode equality test. Likelihood experiments elsewhere use FP32 activations. The mutation suite compiles one C fault at a time and requires rejection on the first two steps at both thread counts in each of three isolated interpreter modes. The asset-free audit checks timing arithmetic, shuffled order, tile ownership, trace identities and mutation inventory. Running `audit.py --assets` also hashes local packed streams.

## Timing

Every shuffled round contains all four models at 1, 4 and 8 threads. One warmup precedes seven measured rounds. Each trial times twelve generated tokens after the two-token prefix. All logits and IDs must replay a single-thread reference through the final step. Setup, loading, thread creation, teardown and Python are outside the timer. The five nanosecond sums per raw record are linear, full, activation conversion, queue plus kernels, and head, in that order. Linear includes all 210 projections with conversion and rescaling. Full starts at token lookup and ends after greedy selection. Trajectories differ across models. Reported rates are medians of trial rates on a shared host with uncontrolled scheduling and frequency.
