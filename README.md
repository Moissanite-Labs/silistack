# attention-exact-certs

Two independent verifiers check the same 68 attention certificates. One uses
Python integers and `fractions.Fraction`. The other uses C11 with checked
`__int128` arithmetic, a deterministic modular proof for large rotations,
and a runtime-dispatched AVX-512F kernel. Neither verifier needs model
weights, a GPU, a numerical library or a floating-point tolerance.

The central check is whether changing the partition of an attention row
changes its output. With rational weights, every tested merge produced the
same maximum, mass and weighted value sums as direct evaluation. With true
exponentials, the verifiers compare formal terms exactly and bound numerical
outputs with rational intervals.

## Run

Use Linux, Python 3.10 or later, GNU Make and GCC with ASan and UBSan.
The verifier has no third-party runtime packages. The C build uses GCC
extensions for 128-bit integers, overflow checks and target-specific
intrinsics. The test harness reads Linux process memory statistics.

```sh
make check
make audit
make demo
make bench
sha256sum -c SHA256SUMS
```

`make check` regenerates the corpus in memory, compares it byte for byte
with [the release file](data/certificates.txt), runs the boundary tests
and compares verification digests. `make audit` includes `check` and
adds the mutation suite. `make demo` runs the isolated rounding experiment.
`make bench` prints a fresh timing report. To run individual verifiers
after `make`, use the commands below.

```sh
python3 -I -B python/verify.py data/certificates.txt
build/verify --backend
build/verify data/certificates.txt
build/verify --scalar data/certificates.txt
build/verify-san data/certificates.txt
```

Each successful full verification prints this SHA-256 digest.

```text
8b0a82d6656566e093683556efeda24eb375b8ef4d8977d664bcae7b80de5825
```

The [wire format](docs/format.md) defines the verified transcript, field
limits and `--records` mode for custom inputs. The [mathematical notes](docs/mathematics.md)
derive the identities and give the arithmetic bounds.

## What the corpus checks

| Records | Count | Check |
|---|---:|---|
| A | 13 | Rational weights $2^k r$, exact online rescaling, shifts and causal prefixes |
| T | 13 | Signed output intervals from alternating Taylor bounds, exact endpoint reductions |
| X | 3 | Formal exponential sums through a score gap of 20,000 |
| R | 10 | Rotary blocks through position 8,192, bias, grouped-query attention and orthogonal gauges |
| E | 23 | Eviction, sharp witnesses, zero-valued sinks and a high-mass negative control |
| K | 6 | Full fixed-point states for six shapes across five tile sizes |

**Online attention.** The maximum chooses a scale. Each merge converts
both operands to the new scale before summing. These conversions telescope
for any partition. The suite exercises widths 1, 2, 3, 4, 7, 8, 16, 32 and
the full row, two irregular schedules and both fold directions. It also
changes the masked suffix. The exact residual is zero.

The A weights are supplied rational data. The T certificates separately
enclose $e^{s_i-m}$ using degree 7 and 8 polynomials. Reusing the same
endpoints across partitions makes their rational reductions comparable.
The formal checks track each exponential gap through the merges. For scores
$-10000$ and $10000$ the smaller shifted weight lies between $2^{-40000}$
and $2^{-20000}$. It stays positive in the certificate even though binary64
can round it to zero.

**RoPE.** Rational circle points and Chebyshev multiples give exact
orthogonality, determinant one, relative rotations and relative dot products.
At position 8,192 C uses 3,279 verified primes and a residual bound to prove
integer equality. Python uses full integers. The bias test checks that
$R_t(Wh+b)=R_tWh+R_tb$ and that the squared norm of a bias error survives
rotation. Storing an exact shared bias separately can cost zero additional
bits per cached weight (0 bpw). It still costs shared storage. The head
tests compare shared and replicated KV data, simultaneous Q/K basis changes
and the matching value transformation.

**Eviction.** For evicted mass $\epsilon<1$, the error is exactly
$\sum_{j\in E}p_j(o-v_j)/(1-\epsilon)$. The two-cluster witness attains the
radius bound and the tighter diameter bound $\epsilon\,\mathrm{diam}(V)$
in both norms. Its infinity error is $8/11$ and its squared Euclidean error
is $100/121$. The looser diameter expression with factor
$\epsilon/(1-\epsilon)$ has slack whenever mass and diameter are positive.

**Sinks.** A zero-valued sink scales the semantic output by $1-p_0$.
A unit-weight sink supplies a denominator floor, while uniform semantic
weights still give a scaled mean. Repeated rows can remain rank one. In
the $p_0=19/20$ control, eviction changes the output by exactly 19 times
the original output, and the new output is 20 times the original.

### Try a different partition

Run this example from `python/`. The first call uses a rational weight
table. The second returns weight and output intervals for the natural
exponential with the same logits and values.

```python
from fractions import Fraction as F
from online import online, certify_exp

s = [-2, F(-1, 2), 0]
v = [[-1, 2], [3, 1], [0, -1]]
print(online(s, [1, 2, 4], v, [1, 2]))  # (Fraction(5, 7), Fraction(0, 1))
weights, output = certify_exp(s, v, [2, 1], shift=F(7, 3))
print(output)
```

`bounds.certify` accepts an exact probability row, value rows and kept
indices. `rotary.multiple` returns a rational rotation for a signed position.
`rotary.certify_gauge` checks an arbitrary square rational orthogonal gauge.

## Integer kernel and rounding control

The [C kernel](c/kernel.c) takes base-two integer scores $0\le k_i\le16$
and signed byte values. Each weight at running maximum $m$ is
$2^{16+k_i-m}$. A rise of $h$ in the maximum divides every old weight
exactly by $2^h$. A tile of at most 256 tokens fits signed 32-bit partial
sums, down to $-2^{31}$. Merged numerators have magnitude at most $2^{35}$.
The state stores a common denominator and all numerators as integers.

For $N\in\{256,1024,4096\}$, $d\in\{64,128\}$ and
$B\in\{16,32,64,128,256\}$, scalar and AVX-512F matched every bit of
the reference state. This is **0-bit difference** across all 30 cases
per backend. No conversion to floating point is needed. The default C
verifier checks the scalar path and also runs the vector path when CPUID
and OS state support allow it. `--scalar` suppresses the vector path.

The [rounding demo](demo/drift.py) uses the same 256 × 64 input. It
rounds every product, addition, rescale and final division to the selected
format. This models a particular low-precision reduction order. Production
kernels may use wider accumulators or different trees.

| Format | Different lanes, 16 vs 64 | 16 vs 256 | 64 vs 256 |
|---|---:|---:|---:|
| bfloat16 | 47/64 | 60/64 | 59/64 |
| binary16 | 55/64 | 55/64 | 56/64 |
| binary32 | 13/64 | 8/64 | 17/64 |
| Fixed-point state | 0/64 | 0/64 | 0/64 |

### Timing scope

On an Intel Core i9-11900H, the median of five sweep speedup ratios
after warmup was **3.49× over scalar C** and **1,315.68× over Python**.
The [timing report](bench/results.md) includes integer nanosecond timings,
batch sizes and logical GB/s for all 24 timed cases ($B=16,32,64,128$).
GCC used `-O3` with ordinary compiler auto-vectorization allowed on the
portable path. The runs used one logical CPU, `OMP_NUM_THREADS=1` and
`CUDA_VISIBLE_DEVICES=""`.

These are repeated-input timings for one attention row with supplied
integer scores. They exclude QK multiplication, general exponentiation,
data generation, serialization and proof checking. Logical throughput
counts the packed input bytes. Cache reuse and host load affect the ratios.
These measurements do not predict end-to-end model or GPU performance.

## Verification run

All four isolated Python modes (with and without `-O` and `-W error`)
matched both the optimized and ASan/UBSan C builds in auto and scalar modes.
The run produced zero sanitizer diagnostics.

| Additional tests | Count |
|---|---:|
| Directed partitions, all compositions at lengths 1 through 8 | 510 |
| Python API checks | 7 valid, 13 rejected |
| Additional cross-language boundary records | 6 |
| C checked arithmetic and SHA-256 vectors | 8 and 3 |
| Kernel boundary cases per C build | 300 valid, 17 rejected |
| Mutants killed on the AVX-512F host | 78/78 |

The [mutation suite](tests/mutate.py) checks 52 invalid streams against
all three verifiers without the pinned digest, plus one same-tag duplicate
in full mode. It runs 12 Python and 13 C source edits, including a causal
leak, a sign error in a rotation, bad rescaling, a weakened guard and a
broken eviction bound. C variants run under ASan and UBSan. A crash,
compiler error or sanitizer report fails the audit. The AVX-specific
edit runs only where that backend is available.

Peak per-process RSS was 33,352 KiB during verification, 37,964 KiB
during the benchmark and 141,104 KiB including the clean build and audit.
The test harness uses Linux high-water marks. These figures describe the
recorded run and can vary by compiler and host.

## Classification and license

`WEIGHTS=0`. Law-4 novelty tag **N0 mathematics, N1 engineering candidate
for exact tiling-invariant fixed-point certification and the AVX-512F kernel**.
The algebraic identities are established mathematics.

[Apache-2.0](LICENSE) · Copyright 2026 Moissanite-Labs Contributors.
