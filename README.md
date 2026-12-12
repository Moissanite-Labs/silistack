# Speculative tree certificates

Check the output law of speculative rejection sampling, optimize a draft tree
under a budget, and verify attention and cache rollback along its branches.
Python computes exact rational certificates. Independent C11 kernels operate
on integer masses, proposal tickets and packed ancestor masks.

The examples use finite distributions and a two-layer rational decoder.
Everything runs locally on one CPU thread with `WEIGHTS=0`. No trained
parameters, tensor libraries or network access are needed.

## Run

Use Python 3.10 or later, a C11 compiler with address and undefined-behavior
sanitizers, Make and `sha256sum` on Linux. The vector paths require x86
intrinsics and function target attributes. Other supported builds use scalar C.

```sh
make verify      # checksums, sanitizers, three isolated Python modes
make replay      # verify and regenerate the corpus in memory
make test        # one pass, including native parity and adversarial suites
make bench       # throughput with preallocated buffers
```

`make r4` runs every Python file under `-I -B`, `-I -O -B` and
`-I -B -W error`, checks exit status and compares stdout byte for byte.
`make verify` builds with `-std=c11 -O3 -Wall -Wextra -Werror -Wpedantic`.
The sanitizer executable exercises every available dispatch path.

## Exact results

[The corpus](data/certificates.jsonl) contains 300 unique records. Each
record carries an input and explicit claims that the verifier recomputes.

| Certificate | Records | Result |
| --- | ---: | --- |
| Target marginal | 228 | Exact equality in every coordinate, including 16 identical and 24 disjoint pairs |
| Homogeneous chain | 35 | Closed form equals the recurrence at all tested depths |
| Branching yield | 16 | 16 feasible optima, 10 meet the fractional upper bound |
| Attention and rollback | 16 | 71 leaf paths, 245 path positions, 151 distinct prefix rollbacks and continuations, zero differences |
| Failure witnesses | 5 | Missing normalization, sibling leakage, greedy mismatch and two rounded sums |

The 25 unit tests include exhaustive prefix selection on all 154
topologically numbered trees through six nodes, covering 2,895 budget
cases. Cache tests enumerate 852 nonempty subsets across all 34 trees
through five nodes. All 273 ancestor-closed subsets reproduce the reduced
tree's slots. The remaining 579 are rejected.

| Adversarial check | Outcome |
| --- | ---: |
| Distinct source mutants killed | 112 / 112 |
| Unique corrupt records rejected | 2,690 / 2,690 |
| Native mask bit flips rejected | 302 / 302 |
| Malformed native calls rejected | 31 / 31 |

[Mutation tests](tests/mutations.py) compile one edit at a time in memory
and exercise valid inputs. They change 32 probability, 32 allocation, 32
attention and 16 rounding computations. A changed result or a failed
mathematical check kills a mutant. Compilation errors fail the suite.
[Corruption tests](tests/corruptions.py) include 1,597 false proof fields,
437 mask changes, swapped laws, invalid trees and malformed encodings.
These counts describe the supplied cases.

## What the certificates establish

### Rejection sampling

For normalized rational vectors $p,q$ on the same nonempty vocabulary,
accept a proposal $x$ with probability $\min(1,p_x/q_x)$ when $q_x>0$.
The conditional threshold is set to zero on impossible proposals. Write
$m_x=\min(p_x,q_x)$ and $d_x=(p_x-q_x)_+$. Since both inputs sum to one,

$$
\beta=\sum_x m_x=1-\tfrac12\sum_x |p_x-q_x|,
\qquad Z=\sum_x d_x=1-\beta.
$$

When $Z>0$, the rejection law is $r_x=d_x/Z$. Thus

$$
P_{\mathrm{spec}}(x)=m_x+(1-\beta)r_x=m_x+d_x=p_x.
$$

At $Z=0$ the rejection branch is unreachable. Its stored residual vector
is zero and $m=p$. [The oracle](src/probability.py) checks both identities
using integers and fractions, including zero support and unequal denominators.

### Yield and budget

Yield counts all traversed draft edges **plus one** final token. That
token can be a correction, an accepted but unexpanded token, or a bonus at
a leaf. For constant conditional acceptance $\alpha$ and depth $K$,

$$
E[L]=\sum_{i=0}^K\alpha^i=\frac{1-\alpha^{K+1}}{1-\alpha}
$$

with $E[L]=K+1$ at $\alpha=1$. Subtract one to count traversed edges alone.

For a tree, root 0 is a free context. Sibling continuation events must
be disjoint with conditional masses summing to at most one.
`branch_masses` uses a single proposal at each visited context and assigns
each distinct child token its accepted mass $m_x$. The general
[allocator](src/yield_dp.py) also accepts these event masses directly.
Removing a branch stops that part of the walk without redistributing mass.
Overlapping proposals require a separate derivation of disjoint events.

For child $j$ of $i$ with mass $a_j$, let $w_0=1$ and $w_j=w_i a_j$.
The recurrence $E_i=1+\sum_j a_j E_j$ gives $E_0=\sum_i w_i$.
For a budget $B$, each subtree table starts with its root cost and reach
weight. Merge each child by either omitting it or adding one of its
exact-cost entries. Retain the best weight for each spend up to $B$.
Every feasible prefix has exactly such a decomposition, so induction
gives the optimum. Ties favor lower spend, then the smaller membership
bitset. The worst-case merge cost is $O(|T|B^2)$ rational operations.

Dropping ancestry and allowing fractional purchases in decreasing
weight-to-cost order gives an upper bound. For unit costs a parent always
has at least its child's weight, so a topological tie break makes this
bound attainable. For instance, the eight-slot unit-cost example spends
four on slots 1, 2, 3 and 5 and attains $569/390$ tokens. In a weighted
test a cost-three parent blocks its cost-one child at budget two. The
optimum is $7/5$ and the relaxed bound is $9/5$.

### Attention and cache rollback

Parents precede children and the root has parent $-1$. Each packed row is
the parent's row with the node's own bit set. The root row is 1. This
inductively gives exactly the inclusive path, with depth equal to the
population count minus one. A deterministic layer with path-relative
positions sees the same inputs as a sequential decode. Induction over
layers gives identical outputs and keys and values.

[The executable example](src/attention.py) starts at $h=t+1$ for token
$t$, uses $q=v=h$ and $k=h+\mathrm{depth}$, and applies two layers of

$$
h' = h + \frac{\sum_{j\in M}(1+q k_j)v_j}{\sum_{j\in M}(1+q k_j)}.
$$

The batched path gathers rows. The sequential path independently sums
keys, values and key-value products. Every leaf path is checked. Rollback
compacts an ancestor-closed set in tree order and remaps its parents.
Each retained node keeps all inputs that produced its slot, so discarded
siblings cannot affect the retained state. For each distinct path prefix
the verifier also checks a fresh decode and the next token-0 step.

The concrete kernel has positive rational weights. The path argument
requires identical per-path operations and positions. It gives no guarantee
of identical floating-point reduction order or exact exponential softmax.

## Counterexamples

| Fault | Exact consequence |
| --- | --- |
| Omit residual normalization | For $p=(3/4,1/4)$ and $q=(1/4,3/4)$, the output masses become $(1/2,1/4)$ and sum to $3/4$. |
| Admit a rejected sibling | At fixed depth the masked score 4 becomes $2714837/506610$. Leaving the sibling in the cache changes the next score from 4 to $1977121/399035$. |
| Change the sampling policy | With target $(3/5,2/5)$ and draft $(49/100,51/100)$, depth two gives $26821/10000$. Greedy projection at depth three gives only $203/125$. |
| Sum ten rounded tenths in binary32 | $\hat\beta=8388609/8388608$, leaving $-1/8388608$. |
| Sum ten rounded tenths in bf16 | $\hat\beta=129/128$, leaving $-1/128$. |

For fixed conditional laws, adding depth cannot decrease expected yield.
The greedy witness changes the law. It also compares two drafts whose
soft overlaps rise from $7/10$ to $89/100$ while greedy overlaps fall
from $3/5$ to $2/5$. [The rounding simulator](src/rounding.py) applies
nearest-even rounding to each input and each addition in the same format.

## Native interface and performance

[The C header](csrc/kernel.h) specifies array layouts and error codes.
Supply contiguous buffers and disjoint outputs. Discard outputs on error.

- `st_mass` takes two rows of unsigned 32-bit weights per batch item.
  Each pair must have the same positive total $S$. It returns overlap
  and residual numerators, plus two 64-bit row totals. The residual
  denominator is the rejected total. All sums fit because both the
  width and each weight are at most $2^{32}-1$.
- `st_accept` compares a batch of proposal offsets with overlap masses.
  `st_draw` is the scalar full sampler. A uniform ticket in $[0,S)$ picks
  a draft interval and an offset within it. Supply a second independent
  uniform ticket in the residual range, or zero for an unreachable branch.
  Randomness is the caller's responsibility.
- `st_masks` checks the parent indices, all ancestor words and zero padding.
  Bit zero of the first 64-bit word denotes the root. Runtime dispatch
  selects the widest available implementation or a requested path.

[Native parity tests](tests/native.py) use a standalone Python oracle with
no imports from the certificate code. Scalar, AVX2, AVX-512F and automatic
dispatch gave **zero differing bits** on 459 mass rows, 5,231 decisions
and 162 trees. The tests span 18 vocabulary widths through 4,097, 18 tree
sizes through 1,025 and multiple batch counts. They enumerate 1,908 draw
pairs across all 225 pairs of three-token distributions at scale four
and check four more draws crossing 32-bit boundaries.

One single-thread x86-64 run with Python 3.14.8 and optimized C11 gave
the following rates in millions of units per second. Ratios use unrounded
times. The fastest path depends on the workload and machine.

| Unit | Python int | Scalar C | AVX2 | AVX-512F | Best SIMD / scalar | Best SIMD / Python |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mass cell | 5.93 | 1,116.13 | 2,214.81 | 1,665.93 | 1.984× | 373.58× |
| Proposal decision | 8.74 | 1,554.27 | 3,001.16 | 2,973.24 | 1.931× | 343.47× |
| Mask word | 6.41 | 1,354.30 | 3,032.18 | 3,984.20 | 2.942× | 621.44× |

Each rate is the median of seven timed blocks after warmup. The workloads
use 16 rows of 8,192 masses, 131,072 preselected proposals, and four trees
of 1,024 nodes with 16 words per node. Timing includes the native call
boundary and excludes allocation, ticket generation and fraction checks.
These are kernel rates only.

## Replay and integrity

```sh
python3 -I -B src/records.py data/certificates.jsonl
python3 -I -B tests/corpus.py --write
make checksums
```

Records are sorted-key, compact ASCII JSON with one newline per object.
Rationals use reduced strings such as `"2/3"` and `"1"`. Replay checks
the complete canonical bytes against recomputed claims. A different valid
input and proof can pass replay. The corpus test separately checks the
exact fixture set and order.

The file format caps lines at 262,144 bytes, input vectors at 64 entries,
integer indices at 64 bits, fraction components at 30 digits, chain depth
at 128 and budget at 256. Large exact results can exceed the serialization
limits. The mathematical APIs accept arbitrary-precision rational inputs.

`SHA256SUMS` covers every tracked file except the manifest itself. To
refresh it after an intentional change, stage new files and run
`make manifest`. See [LICENSE](LICENSE) for Apache-2.0 terms.
