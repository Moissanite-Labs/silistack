# Exact certificates for speculative decoding

A speculative decoder can reuse a single draft token with probability at
most $1-\mathrm{TV}(p,q)$. This repository constructs a sampler that reaches
that bound, checks the complete output law with rational arithmetic, and
computes the length and cost of multi-draft trees. A C11 library implements
the corresponding integer scan, rejection decision and inverse-CDF draw.

For $p=(1/2,1/3,1/6)$ and $q=(1/4,3/4,0)$ the verifier accepts **7/12**
of proposals. A transport dual certifies the same upper bound.
The recovered output has **exactly zero TV error**, including the token
the draft never proposes.

[Proofs and limits](WHY_ANALYSIS.md) · [Verification plan](PROTOCOL.md) ·
[Exact results](results/certificate.json) · [Timings](results/benchmark.csv)

## Run offline

The Python package needs only the standard library on Python 3.10 or newer.
Native checks use Linux, Make, GCC with 128-bit integers, the address and
undefined behavior sanitizer runtimes, and standard command-line utilities.
The recorded run used Python 3.14.8 and GCC 16.2.1 on x86-64. No installation,
download or learned parameters are needed.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 WEIGHTS=0
python3 -I -B certify.py
python3 -I -O -B certify.py --check results/certificate.json
python3 -I -B -W error certify.py 1/2,1/3,1/6 1/4,3/4,0 1/5,1/5,3/5 1/4,1/4,1/2
make check
make replay
make -s bench
```

With no laws, the CLI emits the worked certificates. Otherwise, give a
target followed by one or more proposal laws. Each argument is a normalized
vector of reduced fractions or integers with no spaces. Use the same laws
with `--check FILE` to require byte equality to a fresh computation, including
the final newline. This rejects omissions, extra fields and alternate
encodings. For very large integers beyond the interpreter's decimal string
limit, construct `Fraction` values directly.

| Command | What it runs |
|---|---|
| `make` | Static library, native tests, forced scalar build and sanitized tests |
| `make test` | Isolated Python suite, CLI round trip and all three C test binaries |
| `make check` | Tests, stored certificate comparison and `sha256sum -c SHA256SUMS` |
| `make mutate` | Rebuilds the source mutants and writes three reports in `build/` |
| `make replay` | Three fresh builds, tests, mutation campaigns and byte comparisons |
| `make -s bench` | Fresh timing CSV on standard output |

## Reading the certificates

[The rational implementation](speculative_certs/coupling.py) represents
a joint distribution by its diagonal and two excess vectors. It checks
the conditional acceptance probabilities, residual total, diagonal,
dual feasibility, objective and output law. All probabilities use
`fractions.Fraction`. An unreachable fallback is represented by `None`.

```python
from fractions import Fraction as F
from speculative_certs.coupling import couple, multi_draft
from speculative_certs.tree import iid_expected, optimal_iid

p = (F(1, 2), F(1, 3), F(1, 6))
q = (F(1, 4), F(3, 4), 0)
proof = couple(p, q)
print(proof.alpha, proof.dual_value, proof.joint(2, 1))  # 7/12 7/12 1/6
print(multi_draft(p, [q, q]).output == p)              # True
print(iid_expected(F(3, 4), 4))                        # 781/256
a = (F(1, 4), F(3, 4))
print(optimal_iid(a, a[::-1], F(1, 64)).best.score)   # 2289/1216
```

The following errors are exact for the specified decisions. The first
two rows use the opening example. The last two use separate inputs in
[the counterexamples](WHY_ANALYSIS.md#three-ways-to-lose-mass-or-move-it).

| Fault | Consequence |
|---|---|
| Redraw from the full target on rejection | TV $5/36$ |
| Interpret unnormalized residuals as a unit CDF | Missing mass $35/144$, TV $35/144$ with a failure token or $7/48$ if assigned to the last token |
| Flush a representable binary16 subnormal denominator and reject on zero | TV $1/65536$ |
| Round a denominator below half the smallest subnormal to zero and reject | TV $1/201326584$ |

The two denominator experiments isolate one faulty decision and hold the
proposal law and residual arithmetic exact. Binary16 supports subnormals.
A positive probability below the minimum normal need not round to zero.

### From proposals to trees

The three proposals in the CLI example accept unconditional masses
$7/12$, $1/4$ and $1/24$. The residual draw has mass $1/8$, giving total
acceptance $7/8$ and output TV zero. At each attempt the supplied proposal
law must hold conditional on reaching that attempt. Independently drawn
parallel proposals meet this requirement.

[The tree routines](speculative_certs/tree.py) distinguish **emitted
tokens** $L$ from **accepted drafts** $L-1$. A cycle always includes
one recovery or bonus token and ignores external stopping rules.
For independent acceptance $\alpha$ and depth $\gamma$,

$$
\mathbb E[L] = \sum_{i=0}^{\gamma}\alpha^i
= \frac{1-\alpha^{\gamma+1}}{1-\alpha}
$$

with the continuous value $\gamma+1$ at $\alpha=1$.
For time-varying transitions, the code propagates path probability by
accepted branch and token. A custom transition can distinguish different
children that emit the same token. The worked three-level Markov chain
emits $163/64$ tokens on average. Two independent drafts per node raise
the expectation to $3099/1024$.

One target verification costs 1. Each proposed edge costs $c=1/64$,
including edges on unused paths. The score is expected emitted tokens
divided by total cost, with a no-draft baseline of 1.

| Laws and search space | Best width | Best depth | Edges | Expected length | Score |
|---|---:|---:|---:|---:|---:|
| Time-varying example, widths 1–4 and depths 1–3 | 2 | 3 | 14 | 3099/1024 | 1033/416 |
| Repeated independent $p=(1/4,3/4)$, $q=(3/4,1/4)$, all finite regular trees | 3 | 2 | 12 | 2289/1024 | 2289/1216 |

For the second row, even perfect acceptance at width 6 bounds all wider
trees by $64/35$. The decreasing marginal gain per added level also
bounds the depth search. These optima depend on the proposal policy and
the assumed costs. The scores are mathematical predictions in those units.

## Native interface

Link `build/libspeculative.a` with the headers in [csrc](csrc/).
Use nonempty `uint32_t` count arrays of equal total
$1\le D\le 2^{32}-1$. The fast routines take valid buffers and counts
as preconditions. This representation is exact for laws on that grid.
Converting a different law to the grid can introduce a separate error.

1. `sc_scalar` or `sc_avx512` returns the overlap count and writes the
   positive differences and their inclusive prefix sums. Both outputs
   must be disjoint from each other and from the inputs. The vector loop
   processes 16 lanes with four prefix shifts and an inter-block carry.
   Only that function targets AVX-512F. Runtime dispatch checks CPU support.
2. `sc_verify` checks the totals, residuals, CDF, overlap and per-token
   output identity. Clearing denominators needs products of up to three
   32-bit factors. The verifier uses unsigned `__int128`.
3. `sc_draw` returns the first prefix strictly above a zero-based ticket,
   or the length when none exists. On rejection use a uniform ticket below
   $R=D-\text{overlap}$. When $R=0$ the fallback is unreachable.
4. `sc_emit` combines the draft CDF, target counts and residual CDF.
   A uniform rank below $D H$ with $H=\max(1,R)$ splits by quotient and
   remainder into independent tickets. The proposal ticket's offset in
   its interval determines whether to keep the proposal. `sc_cell` counts
   the ranks giving each output and draft pair. The caller provides
   unbiased ranks. The library uses no random generator.

The native tests compare every residual and prefix and both ends of
each nonempty inverse-CDF interval. They check dispatch against
`/proc/cpuinfo` and compile a separate `-DSC_FORCE_SCALAR` binary.
The recorded run had exact integer parity on 5,006 input pairs per build,
including unaligned buffers, partial vectors, maximum denominators and
the four vocabulary sizes below.

## Measured kernel performance

One measured step scans both count arrays, writes the residual and its
CDF, sums the overlap and performs one inverse lookup. It excludes random
generation, proof checking, draft generation and target inference.

| Vocabulary | Scalar µs | AVX-512F µs | Scalar GB/s | AVX-512F GB/s | Speedup |
|---:|---:|---:|---:|---:|---:|
| 32,000 | 51.304 | 19.437 | 9.980 | 26.342 | 2.640× |
| 49,152 | 77.768 | 28.034 | 10.113 | 28.053 | 2.774× |
| 128,256 | 166.709 | 70.886 | 12.309 | 28.949 | 2.352× |
| 151,936 | 195.446 | 82.223 | 12.438 | 29.566 | 2.377× |

The recorded command was `taskset -c 4 ./build/bench` on a shared CPU
with a 24 MiB last-level cache. Both paths used the same warm buffers
and evenly spaced tickets. The input generator starts at 17 and reverses
the target counts to form the draft. After a warm-up, the harness alternates
order and takes the median of 11 wall-clock batches per path, each with
$\lfloor 8388608/V\rfloor$ calls. Speedup is the ratio of median times.
Logical bandwidth counts $16V$ bytes per step, excluding lookup probes,
cache effects and write allocation. Timings vary with host load and stay
outside the deterministic replay.

## Evidence and limits

The tests include 495 four-unit transportation tables grouped into 225
pairs of marginals, 216 three-proposal settings, tails down to $2^{-16384}$,
token permutations, count scaling and independent tree enumeration.
For small count vectors the tests exhaust all proposal and recovery ranks.
The algebra in [WHY_ANALYSIS.md](WHY_ANALYSIS.md) covers arbitrary finite
rational laws. Executable enumeration certifies the listed fixtures.

| Source changes | Python | C11 `-O3` | C11 ASan + UBSan |
|---|---:|---:|---:|
| [Paired scan, search, verifier, emission and joint cells](results/paired.json) | 172/172 | 172/172 | 172/172 |
| [Additional rational coupling and tree edits](results/rational.json) | 64/64 | — | — |
| [Additional vector and tail edits](results/vector.json) | — | 20/20 | 20/20 |

Each paired edit changes actual function source. The harness checks
31,485 queries on pristine implementations and requires the **same first
failing query** for each edit in all three variants. It rejects duplicate
sources, compilation errors, crashes, sanitizer diagnostics and survivors.
Counts refer to distinct source edits. The additional vector tests also
require pairwise different output streams and report a skip without
AVX-512F. The rational campaign permits failed comparisons and explicit
invariant violations.

One exploratory edit changed the out-of-range rank test from `>=` to `>`.
It is equivalent on valid inputs because the downstream search still
returns the sentinel at equality. It is excluded from the count. An
early query ordering also exposed a difference between modular and
unbounded arithmetic for a faulty subtraction at the high bit. The shared
suite puts small exact witnesses first and retains the full-width cases.

[Three isolated rebuilds](results/replay.txt) produced byte-identical
certificates, test summaries, mutation records and console logs under
`-I -B`, `-I -O -B` and `-I -B -W error`. The replay digest frames each
sorted filename with a zero byte and an eight-byte big-endian payload
length before the file contents. Peak process RSS was 141,820 KiB.
The process tree sampled every 20 ms reached 187,720 KiB, with shared
pages counted per process. These memory observations are host-specific.

**N0** covers the established probability and algorithmic results.
**N1** covers the local counterexamples, worked certificates and measured
implementation evidence. No literature priority or end-to-end inference
speedup is claimed. Licensed under [Apache-2.0](LICENSE).
