# Quantization calibration certificates

Verify small post-training calibration problems with exact rational arithmetic,
then check packed ternary matrix–vector products against a dense integer oracle.
The [26 synthetic records](data/certificates.jsonl) include successful quantization,
rounding ties, singular inputs and cases where an apparently useful transformation
increases error. No trained weights or external datasets are needed.

## Run

Use Python 3.11 or later, a C11 compiler, Make and `sha256sum` on Linux.
The Python verifier uses only the standard library. The build sets
`OMP_NUM_THREADS=1` and compiles with `-O3 -std=c11 -Wall -Wextra -Werror`.

```sh
python3 -I -B src/corpus.py --python-only
make verify       # build the shared library and check the corpus with native replay
make check        # checksums, native tests and three isolated Python runs
make sanitize     # optional address and undefined-behavior checks
make bench        # single-threaded, prepacked GEMV
```

To check your own JSON Lines file, run `python3 -I -B src/corpus.py file.jsonl`
after building. Each family exposes a verifier that raises `ValueError` on a
failed claim. `make corpus` regenerates the bundled records. The tests compare
the result byte for byte. [Certificate equations](CERTIFICATES.md) covers
the schema, proofs, numerical examples and native bounds.

## What the checks establish

| Family | Records | Result |
|---|---:|---|
| Ordered OBQ / GPTQ | 6 | Block LDL, full inverse and active inverse columns agree. A four-column update has total loss 139/576. |
| Diagonal scaling | 6 | On a heavy-tailed example, expected squared error falls from 39599/3200 to 7/128 with improvement in every component. |
| D4 and E8 | 9 | All 24 or 240 root inequalities hold. A C parity solver independently confirms the nearest point. |
| Ternary GEMV | 5 | Packed bytes decode to the supplied signs. Every supported path reproduces the integer products. |

The Hessian verifier checks stationarity and final quadratic energy directly.
Exact undamped Grams can be singular. One binary64 Gram becomes indefinite,
another loses the damping, and a third changes a quantized output from 1 to 2
despite two positive pivots. The floating-point traces are diagnostics.

The diagonal examples include a tight **128/5** squared-error floor for two
coupled channels, a regression and a tradeoff in which total error falls while
one component worsens. The lattice certificates distinguish the nearest code
from its projection onto the input sphere. A zero code cannot supply a
direction for a nonzero input.

## Packed format

For an `m × n` matrix, let `B = ceil(n / 64)` and `a` be the number of
nonzeros. [The C interface](csrc/ternary.h) takes separate buffers.

| Buffer | Layout | Bytes |
|---|---|---:|
| Presence | One little-endian 64-bit word per row block, low column first | 8mB |
| Signs | One bit per present entry in row order, low bit first, 1 means −1 | ceil(a / 8) |
| Scales | Signed 16-bit integer per row block in native order | 2mB |

Only the last sign byte can have padding. Each row's last presence word may
have unused high bits. All padding must be zero. The decoder needs no lookup
table. For aligned rows the payload costs approximately one bit plus the
active fraction per weight. Scales add 0.25 bits. **1.58 bits is conditional
on density.** A test packs 528 active entries in a 25 × 64 matrix into
200 mask bytes, 66 sign bytes and 50 scale bytes, exactly 1.58 bits per
weight including scales. Dense aligned rows cost 2.25 bits including scales.
Short rows can cost substantially more.

The output is `y[i] = sum_j W[i,j] * x[j] * scale[i,j//64]`.
Inputs and scales span the full signed 16-bit range. Each unscaled block
sum has magnitude at most 2²¹. Fewer than 2³¹ columns keep the scaled row
magnitude below 2⁶¹. The kernel validates lengths and padding before writing
the signed 64-bit output.

The scalar loop visits set bits. AVX2 forms local sign ranks by prefix sums
and shuffles. AVX-512F uses BMI2 bit deposit and masked 32-bit arithmetic.
On x86-64 compilers supporting function targets, dispatch checks runtime ISA
support including POPCNT. Other builds use scalar C. Setting
`-DTERNARY_SCALAR_ONLY` exercises that fallback.

## Verification results

| Check | Outcome |
|---|---:|
| Unit tests per mode | 36/36 |
| Python oracle comparisons across scalar, AVX2, AVX-512F/BMI2, automatic and scalar-only builds | 24,185/24,185 row results |
| Direct C harness | 1,305 matrices and 66 malformed calls |
| Omitted Voronoi inequalities detected | 264/264 |
| Distinct corrupted records rejected | 3,190/3,190 |

The Python tests cover 663 matrices, including all 2,187 ternary rows of
length seven and tails around 64 and 512 columns. Every integer comparison
had zero differing bits. Each [mutant](tests/adversarial.py) removes one
directed lattice inequality. Its matching forgery must pass that mutant and
fail the complete verifier. The separate corruption bank changes fields,
witness values and individual stream bits across all four families.

`make parity` runs every Python file with `-I -B`, `-I -O -B` and
`-I -B -W error`, checking a small benchmark fixture without timing it. Use `make bench` to
request timings.

## Single-thread measurements

One x86-64 run used Python 3.14.8, C compiler version 16.2.1, one pinned
logical CPU and a warm 256 × 2,048 matrix. The table reports median wall time
over nine interleaved batches per path. The native times include the language
boundary, validation and output writes. Packing and allocation of native
buffers are outside the timer. The Python baseline evaluates the dense sum
with arbitrary-precision integers. Benchmark peak RSS was **22,960 KiB**.

| Active entries | Bits/weight with scales | Scalar GOPS | AVX2 GOPS | AVX-512F/BMI2 GOPS | GEMV/s¹ | vs scalar¹ | vs Python¹ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 52,461 | 1.3501 | 8.6480 | 11.4345 | 21.9258 | 20,910.05 | 2.5354× | 1492.94× |
| 173,114 | 1.5802 | 3.6344 | 12.5943 | 22.2257 | 21,196.05 | 6.1154× | 1539.01× |
| 303,923 | 1.8297 | 2.4205 | 11.5346 | 21.2845 | 20,298.51 | 8.7935× | 1614.16× |
| 524,288 | 2.2500 | 1.4812 | 12.4712 | 22.6474 | 21,598.21 | 15.2902× | 1569.07× |

¹ Rates and speedups in the final three columns use AVX-512F/BMI2.
GOPS counts two dense-equivalent operations per matrix entry, including
zeros. GEMV/s equals tokens/s only for a workload of one such product per
token. Full inference requires other operations. Cache state, processor
and system load affect timings. [Raw results](data/benchmark.txt) include
latencies and byte counts for all paths.

[Apache License 2.0](LICENSE)
