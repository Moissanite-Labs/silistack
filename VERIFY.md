# Reproducing the result

Run the complete check from the repository root.

```sh
OMP_NUM_THREADS=1 make check
```

Use a little-endian x86-64 machine with AVX2 and AVX-512F enabled, a C11
compiler with the corresponding intrinsics, address and undefined behaviour
sanitisers, Make and Python 3.10 or later. The mathematical checks use only
the standard library and can run separately on machines without SIMD.

| Target | Work |
|---|---|
| `make reproduce` | Rebuild all three certificates and [SHA256SUMS](SHA256SUMS) in fresh directories and compare every byte |
| `make native` | Check the packed table with optimised and sanitised binaries |
| `make mutations` | Inject the faults in [the test suite](tests/mutate.py) and reject invalid fixtures |
| `make bench` | Verify the table, then time the three kernels on the same rows |
| `make regen` | Deliberately replace the committed certificates and manifest |
| `make clean` | Remove the generated table, objects and executables |

The reproduction and mutation tests run the reference programs with
`-I -B`, `-I -O -B` and `-I -B -W error`. The checks raise explicit errors,
so optimisation leaves them in force. Neither program imports project code.
The native implementations read numerical data and contain their own rules,
edge discovery and arithmetic.

## Two scales and a rounding witness

[The proof certificate](certs/proofs.json) records all words over
`a,b,c,d` of length zero to five through a digest of their results and
those of the medium cases. The short cases cost one unit per token. For
the runs of `a` of lengths 6 to 18 and `aaaabcbcdababcd`, one tick is
an eighth of a unit. Singletons cost 81 ticks and the six merges cost
137, 71, 112, 130, 260 and 142 ticks in rank order. The enumerator accepts
38,653 of the 297,221 masks. Of the 1,379 strings, 175 have tied minima.

The two-byte rounding witness has its own three-token vocabulary. A tick
is $2^{-23}$ there and throughout the batch. The batch repeats the witness
on `ab` in row 7. In general its prices are synthetic additive scores, with
no normalisation assumption. Every price is between 1 and $2^{25}-1$
ticks, so the exact sum for eight bytes is below $2^{28}$. At most 128
cut masks can tie. All comparisons therefore fit signed 32-bit lanes,
with $2^{29}$ available for a missing edge.

The reference rounds by dividing an integer into a 24-bit significand and
a remainder. The native paths convert each price to binary32 and round
each addition. Scaling by a power of two commutes with both operations
here because all non-zero operands and sums are normal and finite.

## Reading the batch

[The batch certificate](certs/batch.json) gives the first 17 rows, the
column names, counts and SHA-256 hashes of every column and the whole
table. [The generator](batch.py) writes `build/batch.bin` only after
checking its certificate. It includes all 256 singleton bytes, every
word over `a,b,c,d` through length seven, all eight-byte words over
`a,b` and deterministic samples from a counter and SHAKE-256.

Each column contains 65,549 little-endian unsigned 32-bit words. The
table has no header. The word for column $c$ and row $r$ starts at byte
$4(65549c+r)$. Positions, columns, ranks and rows start at zero.

| Columns | Meaning |
|---|---|
| 0–2 | Length from zero to eight, followed by the bytes packed low byte first in two words with zero padding |
| 3–9 | Singleton price followed by six prices in merge order |
| 10–11 | One octet per rank, low octet first. Bit $j$ marks the removal of the boundary after byte $j$ |
| 12 | Three octets of token ends for greedy, exact and rounded paths, then two four-bit token counts for greedy and exact |
| 13 | Three bits per prefix starting at length one, giving the width of its last token under exact costs |
| 14–21 | All eight exact prefix minima, zero beyond the last byte |
| 22–23 | Rounded final cost in ticks, then the packed rounded parent widths |
| 24–25 | Exact cost of the greedy path, then exact cost of the rounded path |
| 26 | Number of paths attaining the exact minimum, including the single empty path at length zero |

The scalar implementation scans a rolling window. Each SIMD lane handles
one string, packing matching start positions into masks. A later rule
can only combine tokens made by earlier rules or bytes, so the six ranks
can be processed in order. For overlapping occurrences of `aa`, for instance,
a match survives exactly when the preceding start did not survive. Resolving
that dependency from the left reproduces greedy priority. The lattice
retains every raw match, including those suppressed by a greedy merge.

The verifier compares all 1,114,333 output words per implementation.
Separate calls with 0 to 33 rows exercise every tail with guards between
columns and the last column ending at the allocation boundary. Enumeration
finds 317,383 valid paths in 5,899,384 masks. [The prefix decoder](native/codes.c)
reads [one length per token](certs/lengths.txt), assigns canonical codes
in order of length then token number, and checks all three paths against the
original bytes. In the equal-frequency Huffman construction the smallest leaf
number breaks a tie between subtrees.

## Mutation tests

Each isolated mode must detect 16 source edits and 33 certificate edits
across the proof, lengths, batch summary and 17 packed result columns.
Four further malformed proof files must fail. Each native build must reject
34 invalid fixtures. The 28 native source changes comprise seven scalar,
five coding, two enumeration and seven per SIMD width. Each mutant replaces
one object in a fresh executable. A compile failure, crash, timeout or
sanitiser report fails the test. Only an ordinary rejection with the
expected diagnostic counts as a kill.

## Timing

The benchmark warms the three kernels, then rotates their order over seven
trials. Each trial measures process CPU time for 64 passes over 65,549
rows, with a full output comparison after timing. All paths compute the
same 17 words, including the simulated rounding decision and its exact
cost. Table generation, file access, exhaustive enumeration and Huffman
decoding lie outside the timed region.

One single-thread run gave the following process CPU times in nanoseconds
per row. Relative speed is the scalar median divided by the kernel median.
These measurements apply to this fixed vocabulary and short-string batch.
They will vary with the machine and compiler.

| Kernel | 1 | 2 | 3 | 4 | 5 | 6 | 7 | Median | Relative speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scalar C11 | 94.11 | 107.01 | 115.47 | 107.92 | 112.05 | 98.68 | 95.59 | 107.01 | 1.00× |
| AVX2 | 18.82 | 24.22 | 23.74 | 29.24 | 22.85 | 21.88 | 23.21 | 23.21 | 4.61× |
| AVX-512F | 8.71 | 10.81 | 10.91 | 10.44 | 11.48 | 10.29 | 11.71 | 10.81 | 9.90× |
