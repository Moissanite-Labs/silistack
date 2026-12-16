# ssm-scan-certs

This repository checks exact identities behind linear state-space models.
It covers affine prefix scans, Mamba-2 structured state-space duality (SSD),
LTI convolution, HiPPO-LegS discretization and a bounded integer scan.
Two standalone verifiers replay the same [107 records](data/certificates.txt).
Python uses integers and `fractions.Fraction`. C uses checked signed
`__int128` arithmetic and runtime dispatch for AVX-512F. Neither verifier
uses floating point or third-party libraries.

## Reproduce

Use Linux, Python 3.10 or newer, GCC with `__int128` support and the
ASan/UBSan runtimes, GNU Make and coreutils. No package installation,
model files, GPU or network connection is needed. From the repository root, run

```sh
make check
make benchmark
```

`make check` builds optimized and sanitized binaries, replays the corpus,
runs the adversarial audit and the separate rounding example, then checks
the file manifest. `make benchmark` writes a fresh report to
`build/benchmark.tsv`. The measured [reference timings](data/benchmark.tsv)
remain unchanged. Both targets set `OMP_NUM_THREADS=1` and
`CUDA_VISIBLE_DEVICES=""`.

For a single replay or to test the CPU fallback, run

```sh
make all
python3 -I -B python/verify.py data/certificates.txt
build/verify --features
build/verify data/certificates.txt
build/verify --scalar data/certificates.txt
build/sanitize data/certificates.txt
```

The feature query prints `avx512f` or `scalar`. Each successful replay
prints exactly one SHA-256 digest.

```text
9517d4d6e1e4d4b4a06246693353d8ea9d6c7f496c4f2691d7f5ac713bdbb263
```

`make corpus` regenerates the fixed transcript from Python. C independently
reconstructs each expected line. A record contains its inputs by deterministic
recipe, a compact witness and a zero residual. Each verifier checks the
underlying equalities element by element before accepting that line.
See the [format and audit protocol](docs/verification.md).

## What the certificates establish

| Family | Records | Checked cases |
| --- | ---: | --- |
| Affine scans | 40 | Scalar and dense noncommuting gates, lengths 8, 16, 32, 64 and block sizes 3, 4, 7, 8, 16. Each case checks fixed and mixed widths. |
| SSD | 22 | All power-of-two chunk widths through the full length. All 752 outputs agree for the causal matrix, recurrence and chunk decomposition. |
| LTI | 12 | Impulse, step and alternating inputs through length 64, including direct feedthrough. All 360 samples agree. |
| HiPPO-LegS | 4 | Orders 2, 4, 6, 8. The integer matrix has poles $-1,\ldots,-N$. The basis change is checked on 44 monomials in total. |
| Tustin | 20 | Each order at steps 1/4, 1/2, 1, 2 and 10. All 100 poles are strictly inside the unit disk. Exact LDLᵀ reconstruction gives 200 positive pivots across 40 matrices. |
| Euler | 1 | At order 6 and step 1/2, the last basis vector grows by a factor of $-2$ on each of 64 updates. |
| Integer kernels | 8 | Lengths 256, 1024, 4096, 16384 and 64 or 128 channels. All 4,177,920 state entries agree bit for bit, including SSD chunk widths 16 and 64. |

[Scan derivations](docs/scan.md) give the general composition and partition
argument. The rational fixtures use two channels. The Python functions
`check_affine` and `check_ssd` also accept user-supplied rational sequences
of arbitrary positive state dimension. Python uses Kogge–Stone and C uses
Blelloch for the rational tree prefixes.

The scalar decay mask in SSD is 1-semiseparable. After multiplication by
$C_i^\top B_j$, off-diagonal blocks can have rank as high as the state
dimension. A checked minor of $17/45$ witnesses rank two here. Both
implementations check the entire causal map in an orthogonal basis and a
nonorthogonal rational basis.

[Stability derivations](docs/stability.md) show why the same diagonal
$P_{ii}=1/(2i+1)$ works at every positive Tustin step. Each finite record
checks $P-T^\top P T=Q$ and strict positive definiteness of both $P$ and
$Q$. At order 8 and step 10 the last pivot of $Q$ is $1/1770$.

The [integer proof](docs/kernel.md) explains the dyadic gates, exact
division and overflow bounds. Inputs are constructed to admit bounded
integral states. The C replay compares sequential recurrence, a full
Blelloch tree, chunked SSD and a tiled prefix scan. AVX-512F accelerates
the tiled scan and the SSD dot products on supported machines. Forced
scalar mode skips both AVX-512F paths.

## Measured scan performance

Intel Core i9-11900H, GCC 16.2.1 at `-O3`, CPython 3.14.8, Linux, one
pinned logical CPU. Each implementation runs one warmup and five timed
scans into preallocated output. The table shows median wall time in
nanoseconds. Speedups divide the scalar C or Python median by the AVX-512F
median. Rates use the AVX-512F median. One token contains all $D$ channels.

| L | D | Python ns | Scalar ns | AVX-512F ns | Mtokens/s | Logical GB/s | vs scalar | vs Python |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 64 | 3794365 | 15319 | 2674 | 95.737 | 49.113 | 5.729× | 1418.985× |
| 256 | 128 | 8424420 | 31005 | 15573 | 16.439 | 16.850 | 1.991× | 540.963× |
| 1024 | 64 | 13999576 | 84934 | 10202 | 100.372 | 51.491 | 8.325× | 1372.238× |
| 1024 | 128 | 30684669 | 175176 | 29918 | 34.227 | 35.083 | 5.855× | 1025.626× |
| 4096 | 64 | 65006869 | 452443 | 78024 | 52.497 | 26.931 | 5.799× | 833.165× |
| 4096 | 128 | 120486241 | 777549 | 319067 | 12.837 | 13.158 | 2.437× | 377.621× |
| 16384 | 64 | 246606637 | 3636378 | 1809484 | 9.055 | 4.645 | 2.010× | 136.286× |
| 16384 | 128 | 435212127 | 5607397 | 2882031 | 5.685 | 5.827 | 1.946× | 151.009× |

These timings cover the balanced eight-token scan only. They exclude fixture
generation, certification, SSD, hashing and allocation of the outer arrays.
Logical traffic counts one byte per gate plus one int32 input and output
per channel. It does not measure DRAM traffic. Small cases show appreciable
timing variation in the [five raw samples](data/benchmark.tsv). Performance
depends on the host and does not predict end-to-end model throughput.

## Audit and rounding

`make verify` compares four isolated Python modes (with and without
`-O` and `-W error`) and both C builds in automatic and forced scalar
modes. All eight reported the digest above. The harness checks a per-process
peak RSS limit of 250 MiB.

`make audit` killed 49/49 distinct mutants on the measured host. This
includes 23 changed corpora, each rejected by three verifiers, and 12
Python plus 14 C source edits. The guard tests rejected 34 invalid inputs.
The audit also exercised all 64 partitions of seven events at three state
dimensions. No sanitizer errors were observed.

`make drift` runs the isolated floating-point example. With separate
rounded multiplication and addition, the first sequential and Kogge–Stone
difference occurs at zero-based index 3 in binary32 (`0xbe277964` versus
`0xbe277966`) and index 2 in bf16 (`0xbe8c` versus `0xbe8b`). This example
is excluded from the verification digest.

## Scope and license

`WEIGHTS=0`

Law-4 novelty tag — N0 mathematics/systems theory, N1 engineering candidate for exact SSM/SSD certification & verified AVX-512F integer scan kernel.

[Apache-2.0](LICENSE) © 2026 Moissanite-Labs Contributors.
