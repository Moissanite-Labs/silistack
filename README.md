# KV-cache eviction certificates

How much can renormalizing a truncated attention row change its output?
For evicted probability mass $\delta$ and either the infinity or Euclidean norm,

$$
\lVert O_S-O_{\rm full}\rVert
\le \delta\,\operatorname{diam}(V)
\le 2\delta\max_j\lVert V_j\rVert.
$$

Both inequalities can be equalities. The [proofs and constructions](PROOFS.md)
give the exact hypotheses, the zero-mass cases and the limits of online eviction.
The inputs are synthetic rational attention rows. All token indices start at zero.

| Certificates | Rows | Verified result |
| --- | ---: | --- |
| [Envelope](data/envelope.jsonl) | 144 | All positive-mass subsets of seven instances, four nonzero simultaneous equalities |
| [Attention sink](data/sink.jsonl) | 32 | At budgets 2, 4, 8 and 16, keeping token 0 reduces window error from 3/2 to 1/682, a factor of 1,023 |
| [Stationary H2O](data/stationary.jsonl) | 30 | Top cumulative scores have zero gap over 1,834 fixed subsets |
| [Moving window](data/moving.jsonl) | 3 | Greedy H2O matches the per-query optimum in 18 steps covering 1,529 subsets |
| [Delayed retrieval](data/needle.jsonl) | 9 | Greedy eviction loses token 1. Pinning it restores the full output |
| [Score rounding](data/rounding.jsonl) | 4 | Binary16 and bfloat16 each change the victim from 1 to 0 under both tail loss and saturation |

## Reproduce

Run `make check` on Linux with Python 3.10+, Make, a C11 compiler supporting
the target attributes and sanitizers, `sha256sum`, `diff` and `mktemp`.
The Python scripts use only the standard library. No downloads are needed.

The check sets `OMP_NUM_THREADS=1`. It checks [SHA256SUMS](SHA256SUMS),
regenerates the data in temporary storage and compares every byte. Both
generators, the [mathematical verifier](verify.py) and the [native cross-check](crosscheck.py)
run with `-I -B`, `-I -O -B` and `-I -B -W error`. The verifier imports
neither producer. JSONL encodes exact rationals as reduced strings and
integer inputs as numbers.

Each run changes every top-level field of every row individually and requires
semantic rejection before checking the manifest. This gives 3,171 Python
mutations. The C tests flip one bit in each active result element, covering
106,191 faults when all three engines run. Another 42 malformed or false
input streams must fail with their expected diagnostics. AddressSanitizer
and UndefinedBehaviorSanitizer repeat the native checks.

| Target | Effect |
| --- | --- |
| `make reproduce` | Check the hashes and deterministic regeneration |
| `make regenerate` | Rewrite the tracked data and manifest |
| `make sanitize` | Build and run the instrumented verifier |
| `make bench` | Report median nanoseconds per trace and speedups over scalar |
| `make clean` | Remove local builds |

## Native verification

The [engine](native/engine.c) accumulates all rows into signed 64-bit scores.
Among unpinned slots it evicts the smallest pair (score, index). On the last
row it computes kept and evicted masses and the signed residual in each
coordinate. Victim eligibility and the subset for the residual are separate inputs.

Scalar code always runs. On x86 the program checks CPU and OS support at
runtime, tests every available implementation and dispatches to AVX-512F,
then AVX2, then scalar in order of preference. SIMD functions use local target
attributes. Automatic vectorization is disabled in the timed build.

An independent [C oracle](native/check.c) uses pairwise differences across the
partition. The tests cover 260 built-in batches, including all lengths from
1 through 257, and 345 batches from Python. The bridge rescales fractions to
integers, combines equal-valued sink groups if needed, checks the first
needle eviction and retrieval separately, and maps rounding runs to their
exact average for ranking. Python verifies complete online and rounding traces.

The [benchmark](native/bench.c) cycles eight traces with 256 tokens, 16 steps
and eight coordinates, rotating engine order over seven samples of 16,384
calls per kernel. It checks timed outputs against scalar. Speedups depend on
the host and measure the two kernels only.

See [native input format and bounds](PROOFS.md#integer-kernels) to run
`build/verifier --verify FILE` on other batches.

[Apache-2.0](LICENSE)
