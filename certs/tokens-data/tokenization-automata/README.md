# Tokenization and automata certificates

Check byte-level BPE, constrained token decoding and binary prefix codes with
integer arithmetic. The Python reference uses the standard library. A separate
C11 implementation computes token IDs, DFA transitions, live states and packed
masks from raw inputs. No training, downloads or model weights are needed.

## Run

Use Linux, Python 3.10 or newer, Make, a C11 compiler with shared-library
support, and `sha256sum`. The build uses per-function ISA targets on supported
x86 compilers. Other architectures use scalar code.

```sh
make check        # compile both builds, verify records, test all modes, check hashes
make verify       # verify the supplied records with Python alone
make test         # verbose unit tests in one mode
make adversarial  # executable mutations and serialized corruptions
make bench        # check outputs, then measure throughput and peak RSS
```

`make check` sets `OMP_NUM_THREADS=1` and `WEIGHTS=0`. It runs the checks under
`python3 -I -B`, `python3 -I -O -B` and `python3 -I -B -W error`. All checks
remain active with optimization. Timings require the separate `--time` switch
used by `make bench`.

## What the certificates establish

### Ranked byte merges

IDs 0 through 255 denote individual bytes. Rule `r` maps one ordered pair to
`256 + r`. Both operands must be smaller than the result and the pair must be
unique. These constraints exclude cycles and make expansion unambiguous.
At every step the lowest applicable rank wins, with ties resolved left to right.

Each merge shortens the stream by one and preserves its byte expansion.
Induction gives `decode(encode(x)) == x` for every finite byte string. The
bijection is between byte strings and **canonical** token streams. Arbitrary
ID lists can represent the same bytes. The checker expands a proposed stream
within the input length and compares it to repeated minimum-rank rewriting.

The Python encoder uses a heap of ranks and original offsets over linked
positions. Each successful merge creates at most two new edges. Checking both
operands discards stale entries. This costs O(n log n) in the worst case,
compared with O(n²) for the simple reference at fixed table size.

The C encoder uses a FIFO queue per rank. A new edge always needs a later
rule because it contains the new ID. Candidates for a particular pair arise
when its later-ranked operand is created, in left-to-right order by induction.
For identical operands the right one is created last. Thus draining buckets in
rank order implements the same tie break. With expected constant-time table
lookups the cost is O(n + R) for n bytes and R rules, plus a fixed 65,536-entry
byte-pair table. Hash collisions can increase the lookup cost.

Three small examples use the first rules in [the fixture](src/bpe.py).

* **Split boundary.** Rank 0 merges `bc` into 256. Rank 1 merges `ab` into
  257. Encoding `abc` gives `[97, 256]`, whereas encoding `ab` and `c`
  separately gives `[257, 99]`. Concatenation followed by reduction of
  existing IDs is nonassociative. Grouping `a,b,c` to the left produces
  `[258]`, while grouping to the right produces `[97, 256]`.
* **Dead rule.** Rule 2 needs `(257, 99)`. Every original `bc` is consumed
  before `ab` can form. The two bytes of `bc` differ, so occurrences cannot
  overlap. Merges never split an ID. Consequently 258 is unreachable from
  bytes even though it decodes to `abc`.
* **Healing.** For prompt `!a`, freezing both IDs permits 254 of the 256
  one-byte suffixes under canonical encoding. Retracting the final ID while
  preserving the prompt bytes also permits `a` and `b` through replacements
  259 and 257. This is a finite suffix comparison. A separate test shows a
  cascade where retracting one ID is insufficient.

### Constrained decoding

[The automata](src/dfa.py) use total rows of 256 transitions. For each state
and token the lift follows **all** bytes of that token. Reverse BFS from final
states gives the shortest distance to acceptance, with −1 for dead states.
The checker verifies the distance equations without running BFS. Each positive
label descends to a final state. Every successor of a dead state is dead.

Bit i is set exactly when the destination of token i is live. An enabled edge
therefore has an accepting suffix. Every edge on an accepting run must be
enabled since the rest of the run provides such a suffix. The token
transducer emits the token bytes on each allowed transition and requires a
final state at end of input. A live prefix alone cannot terminate decoding.

The fixture contains 256 singleton bytes and 23 longer tokens. For a restricted
vocabulary, a byte suffix may have no tokenization. Use `DFA.token_live` for
reachability by whole tokens. With only `1e+` and `.`, the prefix `1e+`
could finish with byte `0` but neither available token can finish it.

| Language | States | Live | State/token pairs | Enabled |
| --- | ---: | ---: | ---: | ---: |
| Strict JSON number | 10 | 9 | 2,790 | 123 |
| ASCII identifier in 0–3 matched parentheses | 12 | 11 | 3,348 | 500 |
| Unsigned decimal integers joined by `+`, `-`, `*` | 4 | 3 | 1,116 | 37 |
| Total | 26 | 23 | 7,254 | 660 |

For JSON numbers, token 262 (`1e+-`) visits states `0, 3, 6, 7, 9`.
Every proper prefix is live. State 9 is an absorbing sink. The verifier
rejects a forged start mask with bit 262 set.

### Prefix codes and empirical entropy

[The producer](src/prefix.py) builds a binary Huffman tree with a heap. The
checker recounts bytes and contracts the two lightest ordered siblings using
two sorted queues. In an optimal full tree the two lowest weights can be
placed on deepest sibling leaves by exchange. Contracting them adds their
combined weight to the smaller problem's cost. Repeating this argument proves
optimality. Deterministic ties put leaves first, then use byte or creation
order. The checker also checks the prefix property and exact Kraft sum.

For counts c summing to n, the identity
`2^(nH) = n^n / product(c^c)` gives exact floor and ceiling bounds on empirical
entropy by integer shifts. The powers require O(n log n) bits, which limits
this method to modest samples. Rates use reduced fractions and exclude headers,
codebook storage and padding. A singleton uses one bit. Empty samples have no rate.

| Sample | Bytes | Payload bits | Bounds on nH | Bits/byte | Raw bits / payload | Kraft |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeated structured text | 4,200 | 16,000 | (15,647, 15,648) | 80/21 | 21/10 | 1 |
| Deterministic pseudorandom bytes | 4,096 | 32,692 | (32,579, 32,580) | 8173/1024 | 8192/8173 | 1 |
| Dyadic frequencies | 4,096 | 7,168 | 7,168 exactly | 7/4 | 32/7 | 1 |

The words `0, 1, 00` violate Kraft with mass 5/4. A different codebook
`0, 01, 10` has mass 1 yet admits both `0|10` and `01|0` for `010`.
Kraft feasibility alone cannot establish unique decoding of a given assignment.

## Verification results

[The record file](data/certificates.jsonl) contains 398 canonical JSON lines.
One fixes the merge rules, 388 give byte inputs in hex and their canonical IDs,
three give DFA proofs, three give Huffman proofs and three give obstruction
witnesses. Record names bind to fixed generators in `src/`. The loader checks
order, schema, numeric types and framing. To regenerate, run `make data`.
For another copy, run `python3 -I -B src/records.py FILE`.

| Check | Result per mode |
| --- | ---: |
| Unit tests | 37 passed |
| BPE fixtures | 9,639 bytes, 7,658 IDs, 0 differences |
| Grammar comparisons with regular expressions | 66,311 matched |
| Exhaustive prefix-length optimization | 121 histograms matched |
| Executable mutations killed | 136/136 |
| Corrupt records rejected | 640/640 |

The mutation suite changes 68 pair lookups or heap choices, 44 DFA edges or
final-state flags and 24 Huffman choices. Each mutant must produce a distinct
result rejected for the expected reason. The corruption suite edits serialized
proofs, including 64 false allows and 64 false denials, after checking the
unmodified controls. These counts describe the tested cases. They do not
estimate a failure probability.

## Native kernels and performance

[The C interface](csrc/kernels.h) exposes scalar, AVX2 and AVX-512F paths.
Runtime checks reject unavailable paths. A second build defines
`TC_SCALAR_ONLY`. Compiler loop vectorization is disabled for the baseline.
Explicit intrinsics classify bytes, gather adjacent byte-pair ranks and
intersect packed candidate sets. The AVX-512F path widens byte lanes to avoid
requiring byte-width extensions. The DFA builder is shared across ISA paths.
Its mask uses least-significant bit first and zero padding in the final word.
The filter intersects allowed IDs with candidate IDs before logit selection.

All three paths produced identical classes, IDs and mask words on the test
machine. Tests cover every byte-pair key, overlaps, missing rules, arbitrary
binary inputs, embedded NUL, UTF-8, generated automata and unaligned tails.

One single-threaded x86-64 run used Python 3.14 and a C11 compiler at `-O3`.
Rates are decimal MB/s except for DFA lift in millions of state/token pairs
per second. Each entry is the median of five warmed batches.

| Operation | Python | Scalar C | AVX2 | AVX-512F |
| --- | ---: | ---: | ---: | ---: |
| BPE, merge-heavy | 0.43 | 122.67 | 104.81 | 107.53 |
| BPE, pseudorandom | 3.48 | 327.84 | 309.61 | 327.10 |
| Byte classes | 1,332.05 | 187.27 | 12,185.12 | 3,773.30 |
| DFA lift and masks | 3.67 | 310.43 | — | — |
| Bitset AND | 157.58 | 13,311.53 | 23,041.58 | 23,003.55 |

Scalar BPE ran 283.67× and 94.30× as fast as the Python heap on these
inputs. Scalar C won both BPE trials. AVX2 sped up scanning by 65.07× and
bitset AND by 1.73× over scalar C. Peak benchmark RSS was 45,204 KiB.

The benchmark uses 131,075-byte streams, 4,099 decimal tokens across ten
states and 16,387 mask words. AND counts bytes in one input. Python uses
`bytes.translate` for scanning and per-word integer AND. Native timings include
the foreign call and internal work, including rank-table construction, with
input preparation and output conversion outside the timed interval. Throughput
depends on hardware, compiler, cache residency and merge density.

## Integrity and license

`SHA256SUMS` covers every tracked file except itself. After intentional edits,
stage the files and run `make hashes` to refresh it. The license is
[Apache-2.0](LICENSE).
