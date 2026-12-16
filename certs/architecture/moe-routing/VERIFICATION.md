# Verification and measurement record

The [predictions](PROTOCOL.md) separate exact identities, finite
counterexamples and machine measurements. The solver and checker
operate on explicit scores. There is no training run or hidden corpus.

## Reproduce

```sh
make check
make replay
python3 -I -B -W error summarize.py | cmp - evidence/medians.tsv
sha256sum -c SHA256SUMS
```

Each verification run copies the implementation, test sources and
Makefile into an empty temporary directory. It generates the proof,
the demonstration and the test vectors from source, compiles the native
programs and compares the resulting evidence with the stored files.
`verify.py --record` explicitly replaces the deterministic reference set.
The default command never updates those files.

Four isolated Python modes run the commands, unit tests and Python
mutants. All include `-I -B`. The additional arguments are none, `-O`,
`-W error` and `-O -W error`. The harness compares CLI statuses, proof
bytes, JSON, native input vectors, verdicts and mutation fingerprints.
An unexpected diagnostic fails verification. C11 builds use
`-Wall -Wextra -Werror` and either `-O3` or `-O1 -g1` with ASan, UBSan,
frame pointers and no sanitizer recovery. A separate optimized binary
excludes the vector implementation.

### Exact checks

* All 512 eligibility graphs on three tokens and three experts are
  checked at two capacities and three values of $k$. Subset enumeration
  gives the cut maximum independently in 3,072 cases.
* All 512 binary score matrices of that size are checked at $k=C=1$
  and $k=C=2$. Enumeration of feasible edge sets gives 1,024 independent
  objective comparisons. A cyclic family also tests larger dimensions.
* The 158-field proof has three positive controls. They use the generated
  witness, a different tight Hall set, and a simultaneous shift down
  of all token maxima and expert biases. The latter preserves the dual
  because the total capacity equals the demand.
* The 1,110 negative controls include one deletion and six numeric
  changes at each of 158 positions, plus an empty vector, an extra
  field, an invalid positive shift and an unreduced loss fraction.
  Text encoding and JSON failures are tested separately in Python.
* Every finite exponent bin has rounding tests on both signs, including
  half-way cases. For 128 cross-language rows the independent rational
  oracle predicts every ordered native ID. The sufficient margin test
  protects 83 rows. Rounding changes the chosen set on 22 rows. The
  other 23 survive without that guarantee.

### Source mutation experiment

[The generator](tests/mutations.py) edits private copies of production
functions and requires every edit to match a unique source fragment.
Each mutant deletes one contribution at a specified index in a sum.
This tests failures of arithmetic completeness. The unchanged valid
proof is the test input throughout.

| IDs | Omitted contribution | Python kills | Optimized C kills | Sanitized C kills |
|---|---|---:|---:|---:|
| 0–127 | One token's probability for one expert | 128 | 128 | 128 |
| 128–143 | One selected score in the primal | 16 | 16 | 16 |
| 144–159 | One adjusted maximum in the dual | 16 | 16 | 16 |
| 160–175 | One expert and rank in coverage | 16 | 16 | 16 |
| **Total** | | **176/176** | **176/176** | **176/176** |

Python compiles each edited module and executes its checker. C compiles
each edited function with its own verifier entry point in groups of 16
to bound compiler memory. The production library contains no mutation
switches. A kill requires normal rejection after baseline acceptance.
The program checks the whole ordered verdict stream against Python.
A crash, compile failure or sanitizer diagnostic fails the experiment.
[Fingerprints](evidence/mutations.tsv) identify the Python module and the
C function before symbol renaming. Distinct source edits can induce the
same numeric error on repeated rows. The kill rate refers only to these
indexed omissions. It makes no claim of exhaustive fault coverage.

[The verdict stream](evidence/verdicts.txt) starts with the baseline,
then the 176 mutant verdicts, then the remaining controls in the order
of `tests/probe.py`. One means acceptance and zero means rejection.

### Native parity

The automatic path checks `avx512f` in `/proc/cpuinfo` and runtime CPU
support. The vector kernel adds biases in tiles of 16, reduces the
maximum, scans equal lanes in increasing ID order and masks out one
winner per rank. The scalar kernel uses ordered insertion. A third
implementation rescans unclaimed IDs for each rank and verifies stable
admission and the inverse scatter relation. All four output arrays are
compared byte for byte, including dropped slots and padding.

The [check record](evidence/checks.json) covers 320 batches of 17 tokens
and 20 large batches. Small cases combine four expert counts, four
values of $k$, four capacities and five input patterns. They exercise
zero capacity, exact cancellation, signed zeros, half-ulp additions,
extreme finite values and subnormals. Error tests include nonfinite
results and unsupported dimensions. All 340 batches produced the same
index digest across all builds. There were zero mismatches.

## Wall-clock experiment

The recorded host was a shared x86-64 Linux machine with eight physical
cores and sixteen logical CPUs. One thread was pinned to logical CPU 2.
The build used compiler version 16.2.1 and Python 3.14.8. The native
binary used the AVX-512F path. The input generator is xorshift32 seeded
with $1+17T+29E+k$. Scores are signed dyadics in $[-1,1)$ and biases
use the same generator scaled by $1/32$. Capacity is $kT/E$.

For each shape, both kernels run a checked warm-up. Eleven paired
rounds alternate execution order. Each backend processes $16384/T$
batches per round. The monotonic clock covers selection, capacity
admission, prefix construction and scatter. Setup, reference checks,
expert computation and file I/O are outside the timed interval.
Each trial reports the median latency per backend in microseconds per
batch, $T/\text{latency}$ in millions of tokens per second and the
ratio of scalar to vector median latency.

The [first](evidence/benchmark-1.tsv), [second](evidence/benchmark-2.tsv)
and [third](evidence/benchmark-3.tsv) trials are retained. The summary
uses the entire trial row with the median speedup for each shape.
`summarize.py` checks the grid, counts, backend, ratios and throughputs
against their printed precision. Scheduling and memory contention affect
these measurements. The reported ratios compare these two implementations
on this host. Timing is excluded from deterministic replay.

## Replay boundaries

Three isolated clean builds agreed byte for byte on `certificate.txt`,
`report.json`, `example.json`, `checks.json`, `mutations.tsv` and
`verdicts.txt`. The [run log](evidence/replays.log) records their
aggregate SHA-256, computed over sorted filenames, each followed by a
zero byte and the raw SHA-256 digest of its contents. The Linux peak RSS
is the maximum of the runner's post-exec `VmHWM` and waited descendants'
`ru_maxrss` in KiB. It includes the compiler and measures the largest
individual process. The diagnostic peak is cumulative across replays.
Each run enforces a limit strictly below 250 MiB. Build binaries, memory
measurements and timing samples are outside the byte-equality comparison.
The repository manifest covers every versioned file except itself.
