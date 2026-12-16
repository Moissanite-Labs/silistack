# Online softmax certificates

Changing tile boundaries or the reduction tree leaves exact attention unchanged. This repository checks that claim for the online softmax used in FlashAttention and gives a 32-key example where bf16 arithmetic crosses a 1% error threshold when the tile width changes.

The input is one query's scores, value vectors, mask and upstream gradient. The Python implementation uses integers and reduced fractions. The C11 kernel covers a bounded base-2 subset. Both start from supplied scores. Projection, score formation, dropout and accelerator execution are outside the scope of these certificates.

## Run

Use Python 3.10 or later, a C11 compiler, Make and `sha256sum` with `--strict`. The sanitizer target also needs address and undefined behavior sanitizer runtimes. The build sets `OMP_NUM_THREADS=1` and `WEIGHTS=0`. No downloads or third-party Python packages are required.

```sh
make test       # Exact replay, unit tests, adversarial suites and native parity
make check      # Checksums, all three Python modes, regeneration checks and sanitizers
make bench      # Single-thread release benchmark
make clean
```

For a Python-only replay, run `python3 -I -B src/certify.py`. To see the five counterexamples, run `python3 -I -B src/obstructions.py`.

## Checked results

| Check | Cases in one run | Result |
|---|---:|---|
| Exact records | 63 | 54 nonempty, 9 all-masked |
| Forward states at two score origins | 2,268 | Zero residual in maximum, mass and every moment |
| Normalized output and coordinate bounds | 1,944 | Exact agreement on every nonempty row |
| Recomputed probabilities, $D$ and Jacobian product | 1,944 | Zero residual and $\sum_j dS_j=0$ |
| Empty reductions | 324 | Identity returned, normalization rejected |
| All ordered interval partitions and binary trees of seven keys | 2,924 | 731 per mask, four masks |
| Native results on a host with all three paths | 3,072 | Zero differing bits |
| Unit tests | 26 | All passed |
| Single-site source mutations | 128 | 128 killed |
| Corrupt certificates | 726 | 726 rejected |
| Malformed native inputs | 24 | 24 rejected |

The 63 rows cover nine lengths and seven mask families. Each runs with fixed widths 1, 2, 3, 4, 5, 8 and 16, plus the repeating schedules `(1,2,3,5,8,16)` and `(16,1,5,2,8,3)`. Each schedule runs as a left fold and a pairwise split-K tree, before and after a rational shift. The enumeration in [test_exact.py](tests/test_exact.py) also visits every ordered binary grouping for each partition on four small rows.

## Why merging is exact

Fix a rational base $r>1$, a value dimension and a score lattice $t+\mathbb Z$ with $t\in\mathbb Q$. Score **differences** are integers. This permits an arbitrary common rational offset while keeping every power rational. General fractional powers can be irrational. A rational approximation to the exponential can supply a single step factor, such as the $[2/2]$ Padé value $19/7$ at one. We raise that same factor to each gap. Evaluating a separate approximation at each gap can break the exponent law.

For visible keys $A$, set $m_A=\max_{j\in A}s_j$ and combine the mass and unnormalized moment into one vector

$$
u_A=(\ell_A,o_A)=\sum_{j\in A} r^{s_j-m_A}(1,V_j).
$$

The empty summary has no maximum and a zero vector. It acts as a two-sided identity, so merging never requires a power with an infinite exponent. For two nonempty tiles use

$$
M=\max(m_A,m_B),\qquad
u_{AB}=r^{m_A-M}u_A+r^{m_B-M}u_B.
$$

Each key in $A$ now contributes $r^{s_j-m_A}r^{m_A-M}(1,V_j)=r^{s_j-M}(1,V_j)$, and the same holds in $B$. Thus a merge represents multiset union. Induction over any reduction tree gives the global maximum and the same flat sum at the root. This proves the commutative monoid law for valid summaries, including empty leaves. Each key must occur exactly once to reproduce a specified row.

Adding $c\in\mathbb Q$ shifts the maximum by $c$ and cancels out of every gap. For nonempty support, $\ell>0$ and $O=o/\ell=\sum_j P_j V_j$ with $P_j\ge0$ and $\sum_jP_j=1$. These coefficients witness convex-hull membership. Replay also checks each output coordinate against the visible minimum and maximum.

### Masks and backward recomputation

Key indices start at zero. A causal query at $q$ keeps $j\le q$. A window of width $w$ further requires $j>q-w$ or $j$ in the first `sinks` keys. The optional block set keeps keys whose integer block index is listed. Sinks bypass only the window. Empty tiles are legal, while an empty row has no probability distribution, output or gradient.

[online.py](src/online.py) recomputes $P$ from the saved maximum and mass. For upstream gradient $g$, let $dP_j=\langle g,V_j\rangle$. Then

$$
D=\langle g,O\rangle=\sum_j P_j dP_j,\qquad
dS_j=P_j(dP_j-D),\qquad
\sum_jdS_j=D-D=0.
$$

Here $dS$ is the softmax Jacobian product in natural-log coordinates $S_j=s_j\log r$. Differentiating the continuous extension with respect to $s_j$ would introduce a factor of $\log r$. Masked keys have zero probability and zero $dS$.

The [flat oracle](src/reference.py) constructs visible indices independently. For $r=a/b$, minimum $L$ and maximum $H$, it uses integer weights $a^{s_j-L}b^{H-s_j}$ with common denominator $a^{H-L}$. It multiplies the full Jacobian $\operatorname{diag}(P)-PP^\top$ by $dP$ without using the saved output or $D$. This quadratic check targets short rows. Exact integer sizes grow with the score span.

## Where floating point fails

[The witnesses](data/obstructions.json) include inputs and results. The rounding simulator uses rational arithmetic, nearest-even ties and gradual underflow. It uses the decimal context's invalid-operation flag to observe the two exceptional quotients. These are arithmetic examples. Hardware with wider accumulators or different rounding rules can give different results.

| Input | Failure | Exact control |
|---|---|---|
| Natural logits $(100,100)$, values $(1,3)$ | $e^{100}>(5/2)^{100}>2^{128}$, so unshifted binary32 and bf16 both give $\infty/\infty$ and NaN | Subtracting 100 gives weights $(1,1)$ and output 2 |
| Base-2 scores $(0,-151)$, values $(0,1)$ | The positive tail rounds to zero in both formats | Output $1/(2^{151}+1)$ |
| Query 0 before keys 1 and 2 | Unguarded $0/0$ gives NaN | The guard rejects normalization |
| Base-2 scores $(0,1,2)$ | Adding $1/49$ to one derivative leaves a sum of $1/49$ | $D=26/7$ and $dS=(2,-94,92)/49$ |

For the tile-size witness, the first 16 scores are zero and the next 16 are one. The first value is one and the remaining 31 are $1/512$. Rounding each product, sum, rescaling and final division to bf16 changes how many small terms survive a left fold. The exact output is $559/24576$.

| Width | bf16 output | Relative error | Compared with 1% |
|---:|---:|---:|---|
| 4 | 185/8192 | 4/559 | Below |
| 16 | 181/8192 | 16/559 | Above |

## Native kernel

[merge.h](csrc/merge.h) exposes `sm_reduce`. Pass row-major signed integer values, one score and one visibility bit per key. The caller supplies the mask bits. Runtime dispatch selects scalar C, AVX2 or AVX-512F. On targets without the x86 intrinsics and feature detection, only scalar C is available. Unsupported explicit paths fail before writing the result.

| Parameter | Accepted domain |
|---|---|
| Keys and value dimension | 1–4096 keys, 1–256 lanes |
| Scores | Integers in $[-10^9,10^9]$, visible span at most 24 |
| Value entries | Integers of magnitude at most $2^{20}$ |
| Output | Signed 64-bit mass and moments scaled by $2^{24}$, plus an integer maximum |

For a subtree with maximum $m$, each summand has scale $2^{24+s_j-m}$. Since the global maximum $M$ satisfies $M-s_j\le24$, every summand is divisible by $2^{M-m}$. Every intermediate right shift is therefore exact, including for negative moments. Mass is at most $2^{36}$ and each absolute moment at most $2^{56}$. The scalar and AVX2 merge paths use a divisible $2^{57}$ bias for logical shifts. Empty rows have maximum `-1000000001` and zero sums. Divide a nonempty moment by its mass to recover the exact output ratio.

```sh
make
build/verify --isas
printf '2 1 0 1 3 1 1 6\n' | build/verify --verify
```

Each input line starts with `n d` followed by `n` groups of `score active v0 ... v(d-1)`. Use canonical decimal integers, one space between fields and a final LF. Each output line contains `row_index isa width tree maximum mass moments...`. Width zero selects the first mixed schedule above. The example produces maximum 1, mass 25165824 and moment 125829120, hence output 5.

The verifier compares every path with an independent untiled C sum. [The Python driver](tests/native.py) checks the complete output stream with fractions across 64 rows, eight schedules, two trees and every available path. Inputs include every shift distance from 0 to 24, signed extrema, vector tails and masked outliers.

### Single-thread benchmark

One x86-64 run with `-std=c11 -O3 -Wall -Wextra -Werror` gave the following medians. Each path warmed up once, then ran seven batches of 256 validated reductions on the same dense 2,048-key row with 128 lanes, width 8 and a linear fold. Timing uses process CPU time and excludes input parsing and the flat reference. The compiler may auto-vectorize scalar C.

| Path | ms per batch | Million keys/s | Relative to scalar |
|---|---:|---:|---:|
| Scalar | 44.034 | 11.906 | 1.000× |
| AVX2 | 21.689 | 24.173 | 2.030× |
| AVX-512F | 14.168 | 37.005 | 3.108× |

All three checksums were `ae9a4edc856ecd42`. Timing depends on the machine, compiler and workload. These measurements cover the fixed-point reduction only.

## Reproduction and integrity

- [certificates.jsonl](data/certificates.jsonl) stores one canonical JSON object per input. Rational numbers use reduced strings. Empty records use `null` for the maximum, output, $D$ and $dS$, with a zero placeholder for $P$. Replay binds each row to its expected inputs and recomputes every claim.
- `make r4` compares stdout from every Python file under `-I -B`, `-I -O -B` and `-I -B -W error`. It also regenerates the records in each mode and compares bytes.
- [Source mutations](tests/mutations.py) must produce distinct incorrect observations. Compilation errors and unexpected crashes fail the suite. [Record corruptions](tests/corrupt.py) include zero-sum gradient forgeries, altered inputs, unchanged output ratios and malformed encodings.
- `make regenerate` rewrites the two data files. After staging intentional edits, `make manifest` hashes all tracked files except `SHA256SUMS` itself. `make integrity` checks the hashes and, in a checkout, the tracked file list.

Licensed under [Apache-2.0](LICENSE).
