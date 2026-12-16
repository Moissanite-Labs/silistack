# Reproducing the checks

Use a little-endian x86-64 Linux system with AVX2 and AVX-512F enabled,
Python 3.10 or newer, GNU Make, `cmp`, `sha256sum` and a C11 compiler
supporting the intrinsics and flags in the [native build](../native/Makefile).
The compiler needs the address and undefined behaviour sanitisers. The
scripts use only the standard library.

From the repository root run

```sh
OMP_NUM_THREADS=1 make check
```

The full check requires both instruction sets. The runner tests processor
support before calling any vector kernel and fails if either is missing.
On other processors `make python-check` runs the exact checks independently.

| Target | Work performed |
| --- | --- |
| `make python-check` | Rebuild and verify both certificates and the packed stream in three isolated modes |
| `make mutations` | Inject faults in the generators, the JSON records and the packed stream |
| `make native-check` | Run the optimised and sanitised kernels, reject malformed streams, recompile native mutants and benchmark |
| `make bench` | Verify the stream and repeat the seven-trial timing run |
| `make regenerate` | Intentionally replace the checked-in records and the checksums |
| `make clean` | Remove the local build directory |

## Exact certificates

The generator and verifier in each pair are separate programs. Each pair
runs under `python3 -I -B`, `python3 -I -O -B` and `python3 -I -B -W error`.
All proof arithmetic uses integers or `fractions.Fraction`. Rational fields
are strings in lowest terms. Counts, indices and codes are integers. All
three verifiers accept a replacement input file as their sole argument.

* [Cache generation](../generate.py) uses a shifted floor and a clamp.
  [Verification](../verify.py) searches the four reconstructions, checks
  the separation and sharpness formulae and computes residual bounds one
  cell at a time. Each grid probe records the input, code, reconstruction
  and absolute error. In the separation records the three logit arrays
  are exact, per-channel and per-token. The Value output arrays follow the
  transposed grids in the same order, hence exact, per-token and per-channel.
  Winner indices start at zero.
* [Metadata generation](../metadata.py) rounds a scaled significand.
  [Verification](../verify_metadata.py) decodes the submitted bits and
  checks neighbouring representable numbers. See the [rounding analysis](metadata.md).
* [Block generation](../blocks.py) calculates the reference answers from
  unpacked matrices. [Verification](../verify_blocks.py) reads the packed
  stream, recovers the source samples, checks both extrema and the midpoint
  inequalities for every group, and computes both answers again.

The [manifest](../SHA256SUMS) covers the two JSON files and the
[stream digest](../data/blocks.sha256). The check compares the regenerated
manifest, JSON and digest byte for byte. The 8,917,056-byte stream is
created locally. Its digest is checked again before native execution.

## Packed arithmetic

The first 32 blocks have 64 tokens, 128 channels and groups of 32.
Across 4,096 blocks the suite includes every token count and group size
from 1 to 128, widths up to 512, incomplete groups and odd row lengths.
In 4,094 blocks the source samples are signed octets derived deterministically
from the block index. Two further blocks use extreme metadata and queries
to exercise the accumulator limits directly.

The stream starts with a 32-bit block count. Each block starts with three
32-bit words $T,d,G$. All words are little-endian. The following arrays
use signed 32-bit integers except for the packed bytes. Within a matrix
the last index varies fastest.

| Fields in file order | Shape of each field |
| --- | --- |
| Query, then weight numerators | $d$, then $T$ |
| Key minimum, then Key step | $\lceil T/G\rceil$ by $d$ |
| Value minimum, then Value step | $T$ by $\lceil d/G\rceil$ |
| Packed Keys, then packed Values | $T$ by $\lceil d/4\rceil$ bytes |
| Reference logits, then reference outputs | $T$, then $d$ |

Each byte holds four codes, least significant pair first. Spare high bits
are set to one. The [scalar loop](../native/scalar.c) extracts a pair
at a time. The [vector loops](../native/simd.inc) broadcast two or four
packed bytes, apply lane-specific right shifts, mask with 3 and compute
$Z+Sc$. The Value loop handles an unaligned group start separately.
Short tails are scalar. The two vector translation units enable
[AVX2](../native/avx2.c) and [AVX-512F](../native/avx512f.c) separately.

For integral samples the harness stores $Z=3z$ and $S=3s=\max-\min$.
For weights $w_t\ge0$ with $\sum_t w_t=65536$, the attention coefficients
are $w_t/65536$. Divide a logit word by 3 and a Value output word by
196608 to recover the exact rational results. These integer metadata
arrays implement the ideal grid. The binary16 fields in the
[storage calculation](proofs.md) belong to a separate layout.

The [reader](../native/runner.c) checks $|Z|\le4096$, $0\le S\le4096$,
$|q_j|\le127$ and the weight constraints. Every reconstruction has
magnitude at most 16384. Even sums of absolute products are bounded by
$512\cdot127\cdot16384=1065353216$ for Keys and
$65536\cdot16384=1073741824$ for Values. All products, lane sums and
reductions therefore fit in signed 32-bit integers. The runner compares
each result to the reference by bitwise exclusive OR. Each path checks
6,567,264 bits.

## Faults and timing

The [Python suite](../tests/mutations.py) edits one expression at a time
in temporary generator copies. The unmodified verifiers must reject the
results. It also changes individual fields, types, record structure and
packed bytes. The [native suite](../native/mutate.py) recompiles six
faults per implementation. A kill requires the expected kernel to report
a numerical mismatch. A build failure or crash fails the suite. The
[sanitised reader tests](../native/invalid.py) separately require clean
rejection of 19 malformed streams.

The scalar unit uses `-fno-tree-vectorize`. Each timed sample uses 128
passes over the first 32 resident blocks. The order of the three
implementations rotates between trials. The runner uses process CPU time
from `clock()` and reports the fourth of seven sorted measurements.
Speedups divide the scalar median by the corresponding vector median.
The combined measurement times both calls in succession. Timings include
unpacking, arithmetic and stores. Allocation, input generation, file reads
and result checks occur outside the timer. Results depend on the processor
and build environment.
