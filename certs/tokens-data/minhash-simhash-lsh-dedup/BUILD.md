# Reproducing the results

The full suite runs locally on an x86-64 system with POPCNT, AVX2 and
AVX-512F enabled. It uses Python 3.10 or later with its standard library,
GNU Make, a GCC-compatible C11 compiler with the x86 intrinsics,
the address and undefined behaviour sanitiser runtimes and `sha256sum`.
The native harness checks processor support and fails if a required path
is unavailable. The exact certificates can be checked separately on other
processors.

Run the following from the repository root.

```sh
OMP_NUM_THREADS=1 make check
```

The default target exports the same thread count. No step fetches inputs.
The build leaves temporary native objects in `native/build`. Use `make clean`
to remove them.

| Target | Work performed |
| --- | --- |
| `make certificates` | Generate and verify in each isolated interpreter mode, compare every byte with the reference files and check `SHA256SUMS` |
| `make mutations` | Change nine generator expressions and 28 items of evidence, then require mathematical rejection of each |
| `make native` | Check all three backends before and after instrumentation, inject 16 compiled faults and run certificate fixtures through the shared library |
| `make bench` | Report seven-trial CPU-time medians and speed relative to scalar for each format |
| `make regenerate` | Intentionally replace the three certificates and their manifest, then verify the result |

Both `generate.py` and `verify.py` run under `python3 -I -B`,
`python3 -I -O -B` and `python3 -I -B -W error`. Regeneration normally
takes place in memory. Only `generate.py --write` changes the reference
files. The verifier checks the complete inventory, hashes and canonical
encoding before applying the mathematical tests. It rejects duplicate keys,
non-integral JSON numbers and unexpected scalar types. Each rational is a
reduced fraction or an integer written as a string.

## Reading a kernel result

The three tables declared in [kernels.h](native/kernels.h) have the same
interface. Each call compares a batch of corresponding signatures. For
MinHash supply 1 to 64 rows per signature. The count divided by the number
of rows is the Jaccard estimate. For SimHash supply one or four 64-bit
words and read the Hamming distance directly. Word zero contains the least
significant bits.

Choose a positive band width that divides the length. A matching band
sets the bit at its last row or bit position, counting from zero. For
instance, with eight rows and width four, a match only in the second band
gives `0x80`. Any set bit anywhere in the output mask makes the pair a
candidate. MinHash uses one mask word per pair. SimHash uses as many mask
words as input words. Keep both output arrays separate from the inputs
and from each other.

The scalar object has automatic vectorisation disabled. Separate objects
use explicit AVX2 or AVX-512F intrinsics. The latter counts bits with shifts,
masks and sums in 32-bit lanes, so it needs no vector population count
extension. Full-band matching uses addition within bit fields. A set
difference bit below a band's high bit produces a carry into that high bit
when added to a field of low ones. The addition cannot carry past the
field. Combining this carry with the original high bit detects every
mismatch. Wider SimHash bands combine adjacent whole-word results.

## What constitutes a pass

The reference loop inspects individual rows and bits. Each backend must
return the same counts, distances and masks for 4,096 corpora in each of
four formats, covering 261,928 signature pairs in all. Cases include
unaligned vector loads, tails, the top bit of a hash and bands spanning
words. The suite repeats the comparison with both sanitisers active.

The [certificate fixtures](tests/bridge.py) supply another 5,522 MinHash
and 77,824 SimHash comparisons per backend. They also run all 315,530
enumerated mask patterns through both MinHash widths. The polygon sweeps
and fixed permutation orders here are deterministic test inputs. The
probability proofs specify their own sampling assumptions.

A faulty generator must produce changed evidence which the original
verifier rejects without consulting its digest. Each native mutation must
compile and trigger a mismatch in the intended backend and output field.
A compiler error, crash or timeout fails the suite.

The benchmark compares batches of 1,024 pairs. MinHash uses 64 rows in
bands of four and SimHash uses bands of eight bits. Each backend warms up
and calibrates repetitions before the seven timed trials. Trial order
rotates and the output is checked against the scalar result outside the
timed interval. The reported nanoseconds per pair use process CPU time.
Ratios vary with processor, clock frequency, memory hierarchy and compiler.
